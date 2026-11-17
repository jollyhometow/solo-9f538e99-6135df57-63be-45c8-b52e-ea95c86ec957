"""Unit tests for device-to-version bindings in the shared registry.

Covers the binding rules themselves: bind only the version in service, bound
admission after a global swap, the drain gate (no bindings + no in-flight),
and the explicit BoundWorkerUnavailable error instead of a silent reroute.
"""

from __future__ import annotations

import multiprocessing

import pytest

from app.process_manager import (
    VERSION_ACTIVE,
    VERSION_FAILED,
    VERSION_RETIRED,
    BoundWorkerUnavailable,
    FeatureMismatch,
    NoActiveModel,
    NoCapacity,
    Registry,
    SwapConflict,
)


@pytest.fixture(scope="module")
def manager():
    ctx = multiprocessing.get_context("fork")
    mgr = ctx.Manager()
    yield mgr
    mgr.shutdown()


@pytest.fixture()
def registry(manager):
    reg = Registry(manager)
    yield reg
    for slot in list(reg._slots.keys()):
        reg._slots[slot] = {
            "slot_id": slot,
            "version": None,
            "process_state": "idle",
            "pid": None,
            "in_flight": 0,
            "accepted": 0,
            "completed": 0,
            "started_at": None,
            "idle_since": 0.0,
            "generation": reg._slots[slot]["generation"],
        }
    for version in list(reg._versions.keys()):
        del reg._versions[version]
    for key in list(reg._claims.keys()):
        del reg._claims[key]
    for key in list(reg._bindings.keys()):
        del reg._bindings[key]
    reg._state["active_version"] = None


def _load(reg: Registry, version: str) -> str:
    slot = reg.reserve_any_slot(version)
    reg.set_pid(version, 1000)
    return slot


def _activate(reg: Registry, version: str, old: str | None = None, token: str = "t") -> None:
    reg.begin_swap(old, token)
    reg.mark_candidate_tested(version)
    reg.commit_swap(version, old, token)


def test_bind_requires_an_active_model(registry):
    with pytest.raises(NoActiveModel):
        registry.bind_device("dev-1")


def test_bind_only_the_version_in_service(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    with pytest.raises(SwapConflict, match="in service"):
        registry.bind_device("dev-1", version="v0")
    result = registry.bind_device("dev-1", version="v1")
    assert result["binding"]["version"] == "v1"
    assert result["previous"] is None
    # Omitting the version binds whatever is active.
    result = registry.bind_device("dev-2")
    assert result["binding"]["version"] == "v1"


def test_rebind_moves_device_to_current_version(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.bind_device("dev-1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")
    result = registry.bind_device("dev-1")
    assert result["binding"]["version"] == "v2"
    assert result["previous"]["version"] == "v1"


def test_bound_device_stays_on_old_version_after_swap(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.bind_device("dev-1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")

    # Bound device is pinned to the retired version; unbound traffic uses v2.
    version, slot = registry.accept_work(device_id="dev-1")
    assert (version, slot) == ("v1", "slot-0")
    version, _ = registry.accept_work()
    assert version == "v2"
    version, _ = registry.accept_work(device_id="dev-unknown")
    assert version == "v2"
    assert registry.version_in_flight("v1") == 1
    registry.complete_work("v1")
    registry.complete_work("v2")
    registry.complete_work("v2")


def test_unbind_returns_device_to_current_version(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.bind_device("dev-1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")

    removed = registry.unbind_device("dev-1")
    assert removed["version"] == "v1"
    assert registry.unbind_device("dev-1") is None
    version, _ = registry.accept_work(device_id="dev-1")
    assert version == "v2"


def test_binding_blocks_the_drain_gate(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.bind_device("dev-1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")

    assert registry.try_begin_drain("v1") is False  # binding holds it
    registry.unbind_device("dev-1")
    assert registry.try_begin_drain("v1") is True
    assert registry.try_begin_drain("v1") is False  # already closed
    assert registry.release_slot("slot-0", "v1", process_exited=True) is True


def test_in_flight_also_blocks_the_drain_gate(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.bind_device("dev-1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")

    registry.accept_work(device_id="dev-1")  # in-flight on retired v1
    registry.unbind_device("dev-1")
    assert registry.try_begin_drain("v1") is False  # work still running
    registry.complete_work("v1")
    assert registry.try_begin_drain("v1") is True


def test_failed_bound_version_raises_not_reroutes(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.bind_device("dev-1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")

    assert registry.fail_retired("v1", "worker process exited unexpectedly")
    assert registry.version_info("v1")["state"] == VERSION_FAILED
    with pytest.raises(BoundWorkerUnavailable) as excinfo:
        registry.accept_work(device_id="dev-1")
    assert excinfo.value.version == "v1"
    assert excinfo.value.device_id == "dev-1"
    # The slot was freed for the machine, but the binding is kept.
    assert registry.has_capacity()
    assert registry.binding_for_device("dev-1")["version"] == "v1"
    # Unbound traffic is unaffected.
    version, _ = registry.accept_work()
    assert version == "v2"


def test_feature_width_checked_against_bound_version(registry):
    _load(registry, "v1")
    registry.set_model_shape("v1", 2, 2)
    _activate(registry, "v1")
    registry.bind_device("dev-1")
    _load(registry, "v2")
    registry.set_model_shape("v2", 3, 2)
    _activate(registry, "v2", old="v1")

    # The bound device is validated against v1's width, not v2's.
    version, _ = registry.accept_work(2, device_id="dev-1")
    assert version == "v1"
    with pytest.raises(FeatureMismatch) as excinfo:
        registry.accept_work(3, device_id="dev-1")
    assert excinfo.value.version == "v1"
    # Unbound traffic is validated against v2.
    with pytest.raises(FeatureMismatch):
        registry.accept_work(2)
    version, _ = registry.accept_work(3)
    assert version == "v2"


def test_capacity_message_names_bound_devices(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.bind_device("dev-7")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")
    with pytest.raises(NoCapacity, match="dev-7"):
        registry.reserve_any_slot("v3")


def test_snapshot_exposes_bindings_and_hold_reasons(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.bind_device("dev-1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")

    snap = registry.snapshot()
    assert [b["device_id"] for b in snap["bindings"]] == ["dev-1"]
    slots = {s["slot_id"]: s for s in snap["slots"]}
    assert slots["slot-0"]["bound_devices"] == ["dev-1"]
    assert any("dev-1" in r for r in slots["slot-0"]["hold_reasons"])
    assert slots["slot-1"]["hold_reasons"] == ["serves the active version"]


def test_restore_bindings_keeps_devices_pinned(registry):
    registry.restore_bindings({"dev-9": {"version": "v1", "bound_at": 1.0}})
    assert registry.binding_for_device("dev-9")["version"] == "v1"
    # The version does not exist here: explicit error, not a silent reroute.
    with pytest.raises(BoundWorkerUnavailable):
        registry.accept_work(device_id="dev-9")
    # Bad records are skipped.
    registry.restore_bindings({"dev-bad": {"no_version": True}, "dev-none": None})
    assert registry.binding_for_device("dev-bad") is None


def test_accept_closed_retired_version_rejects_bound_work(registry):
    """Once the drain gate closed a retired version, no bound work is admitted."""
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.bind_device("dev-1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")
    registry.unbind_device("dev-1")
    assert registry.try_begin_drain("v1") is True
    # A binding to a retired version cannot be recreated through the public
    # API, but simulate a stale/persisted one to prove the gate is airtight.
    registry._bindings["dev-stale"] = {
        "device_id": "dev-stale",
        "version": "v1",
        "bound_at": 0.0,
    }
    with pytest.raises(BoundWorkerUnavailable):
        registry.accept_work(device_id="dev-stale")


def test_version_states_after_swap(registry):
    _load(registry, "v1")
    _activate(registry, "v1")
    registry.bind_device("dev-1")
    _load(registry, "v2")
    _activate(registry, "v2", old="v1")
    assert registry.version_info("v1")["state"] == VERSION_RETIRED
    assert registry.version_info("v2")["state"] == VERSION_ACTIVE
    assert registry.version_bound_devices("v1") == ["dev-1"]
