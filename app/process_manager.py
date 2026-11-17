"""Cross-process model-version registry and worker process handles.

The machine may host **at most two model processes** at a time.  Every
published model version is served by its own OS process (a ``uvicorn`` server
started in a new process group).  This module owns the bookkeeping that
enforces the cap and the swap state machine.

Per version / slot::

    (vacant) --reserve--> loading --commit--> active --retire--> draining --exit--> idle
                               |
                               +--load/test failure--> failed (slot freed)

Rules encoded here:

* Two persistent slots (``slot-0``, ``slot-1``).  A slot is reusable only
  after its process has exited *and* every inference it accepted has actually
  finished.  Until then the slot is occupied, so a third load is refused.
* A slot holding a ``loading`` candidate and a slot holding the ``active``
  version are both occupied; only ``idle`` slots can be reserved.
* ``accept_work`` reads the active version and increments that slot's
  in-flight counter in one locked operation.  The returned version is the
  version the request must use, so an accepted request can never be moved to a
  different model by a swap that commits immediately afterwards.
* ``commit_swap`` atomically promotes the tested candidate and moves the old
  version to ``draining``.  The old process is stopped only by the drain
  coordinator after ``in_flight == 0``; only after the OS process exits is
  ``release_slot`` allowed.
* ``begin_swap`` claims a swap *keyed by the old active version*.  A second
  swap claiming the same old version while the first is still in progress is
  rejected before any process is started.  The API runs as a single process
  (enforced by a data-directory lock), so this one writer owns the budget.

Device bindings
---------------

A production-line device that has not been recalibrated for a new model may
be **bound** to the version that is active *at bind time* (and only to that
version -- binding to anything else is rejected).  ``accept_work`` with a
``device_id`` then pins the request to the bound version instead of the
globally active one, inside the same locked critical section, so binding,
admission and swap commits can interleave freely without ever routing a
request to the wrong version.

A retired version with bound devices keeps its process and its slot: the
drain gate (``try_begin_drain``) only opens when the in-flight count is zero
*and* no device is bound any more.  If a bound worker dies unexpectedly the
binding is kept and the device gets an explicit "bound worker unavailable"
error -- it is never silently rerouted to the current version.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

SLOT_COUNT = 2

STATE_LOADING = "loading"
STATE_ACTIVE = "active"
STATE_DRAINING = "draining"
STATE_IDLE = "idle"

VERSION_LOADING = "loading"
VERSION_ACTIVE = "active"
VERSION_RETIRED = "retired"
VERSION_FAILED = "failed"

CLAIM_NONE = "__none__"


class NoCapacity(RuntimeError):
    """Both process slots are occupied (loading/active/draining)."""


class SwapConflict(RuntimeError):
    """The swap's old version is no longer current, or a swap is in progress."""


class NoActiveModel(RuntimeError):
    """Inference was requested before any model became active."""


class BoundWorkerUnavailable(RuntimeError):
    """A device-bound version cannot serve: its worker exited or was drained.

    The device is *not* silently rerouted to the currently active version;
    it must be re-bound (or unbound) explicitly.
    """

    def __init__(self, device_id: str, version: str, reason: str) -> None:
        super().__init__(
            f"device {device_id!r} is bound to version {version!r}, "
            f"which cannot serve: {reason}"
        )
        self.device_id = device_id
        self.version = version
        self.reason = reason


class FeatureMismatch(ValueError):
    """The feature vector width does not match the active model."""

    def __init__(self, message: str, version: str, expected: int) -> None:
        super().__init__(message)
        self.version = version
        self.expected = expected


def _slot_hold_reasons(slot: Dict[str, Any], bound_devices: List[str]) -> List[str]:
    """Explain, in operator terms, why an occupied slot cannot be reused."""
    state = slot["process_state"]
    if state == STATE_IDLE:
        return []
    if state == STATE_LOADING:
        return ["candidate loading"]
    if state == STATE_ACTIVE:
        reasons = ["serves the active version"]
        if bound_devices:
            reasons.append("bound device(s): " + ", ".join(bound_devices))
        return reasons
    if state == STATE_DRAINING:
        reasons = []
        if slot["in_flight"]:
            reasons.append(
                f"{slot['in_flight']} accepted inference(s) still running in the process"
            )
        if bound_devices:
            reasons.append("bound device(s): " + ", ".join(bound_devices))
        if not reasons:
            reasons.append("drain in progress")
        return reasons
    return ["occupied"]


class Registry:
    """Manager-backed shared state; every operation is serialised by a lock."""

    def __init__(self, manager: Any) -> None:
        self._manager = manager
        self._lock = manager.RLock()
        self._versions = manager.dict()
        self._slots = manager.dict()
        self._claims = manager.dict()
        self._bindings = manager.dict()  # device_id -> {device_id, version, bound_at}
        self._state = manager.dict({"active_version": None})
        now = time.time()
        for i in range(SLOT_COUNT):
            slot_id = f"slot-{i}"
            self._slots[slot_id] = {
                "slot_id": slot_id,
                "version": None,
                "process_state": STATE_IDLE,
                "pid": None,
                "in_flight": 0,
                "accepted": 0,
                "completed": 0,
                "started_at": None,
                "idle_since": now,
                "generation": 0,
            }

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            versions = {k: dict(v) for k, v in self._versions.items()}
            slots = {k: dict(v) for k, v in self._slots.items()}
            bindings = [dict(b) for b in self._bindings.values()]
            slot_list = [slots[k] for k in sorted(slots)]
            for slot in slot_list:
                bound = sorted(
                    b["device_id"]
                    for b in bindings
                    if slot["version"] is not None
                    and b["version"] == slot["version"]
                )
                slot["bound_devices"] = bound
                slot["hold_reasons"] = _slot_hold_reasons(slot, bound)
            return {
                "active_version": self._state["active_version"],
                "capacity": SLOT_COUNT,
                "slots_in_use": sum(
                    1 for s in slots.values() if s["process_state"] != STATE_IDLE
                ),
                "slots": slot_list,
                "versions": versions,
                "claims": dict(self._claims),
                "bindings": bindings,
            }

    def active_version(self) -> Optional[str]:
        with self._lock:
            return self._state["active_version"]

    def version_info(self, version: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            info = self._versions.get(version)
            return dict(info) if info is not None else None

    def version_in_flight(self, version: str) -> int:
        with self._lock:
            info = self._versions.get(version)
            if info is None:
                return 0
            slot = self._slots.get(info["slot_id"])
            if slot is None or slot["version"] != version:
                return 0
            return int(slot["in_flight"])

    def has_capacity(self) -> bool:
        with self._lock:
            return any(
                s["process_state"] == STATE_IDLE for s in self._slots.values()
            )

    # ------------------------------------------------------------------
    # Device bindings
    # ------------------------------------------------------------------
    def bind_device(self, device_id: str, version: Optional[str] = None) -> Dict[str, Any]:
        """Bind a device to the version in service *right now*.

        ``version``, when supplied, must equal the currently active version;
        anything else is rejected so a binding can never point at a retired
        or not-yet-active model.  Re-binding an already bound device moves it
        to the current version (that is how a recalibrated device catches
        up).  Returns the new binding plus the previous one, if any.
        """
        with self._lock:
            active = self._state["active_version"]
            if active is None:
                raise NoActiveModel(
                    "no model is active; a device can only bind the version in service"
                )
            if version is not None and version != active:
                raise SwapConflict(
                    f"devices can only bind the version in service ({active!r}); "
                    f"{version!r} is not active"
                )
            previous = self._bindings.get(device_id)
            record = {
                "device_id": device_id,
                "version": active,
                "bound_at": time.time(),
            }
            self._bindings[device_id] = record
            return {
                "binding": dict(record),
                "previous": dict(previous) if previous is not None else None,
            }

    def unbind_device(self, device_id: str) -> Optional[Dict[str, Any]]:
        """Remove a device's binding; returns the removed binding or None."""
        with self._lock:
            previous = self._bindings.get(device_id)
            if previous is None:
                return None
            del self._bindings[device_id]
            return dict(previous)

    def binding_for_device(self, device_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            binding = self._bindings.get(device_id)
            return dict(binding) if binding is not None else None

    def bindings_snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(b) for b in self._bindings.values()]

    def restore_bindings(self, bindings: Dict[str, Any]) -> int:
        """Load persisted bindings at startup (best effort).

        Workers do not survive a restart, so restored bindings typically point
        at versions that cannot serve; bound devices then get an explicit
        "bound worker unavailable" error instead of a silent reroute.
        """
        restored = 0
        with self._lock:
            for device_id, record in bindings.items():
                if not isinstance(record, dict) or not record.get("version"):
                    continue
                self._bindings[device_id] = {
                    "device_id": device_id,
                    "version": str(record["version"]),
                    "bound_at": float(record.get("bound_at") or time.time()),
                }
                restored += 1
        return restored

    def version_bound_devices(self, version: str) -> List[str]:
        with self._lock:
            return sorted(
                b["device_id"]
                for b in self._bindings.values()
                if b["version"] == version
            )

    # ------------------------------------------------------------------
    # Admission / registration
    # ------------------------------------------------------------------
    def begin_swap(
        self,
        expected_version: Optional[str],
        token: str,
        enforce_expected: bool = True,
    ) -> Optional[str]:
        """Claim the right to replace the current active version.

        ``expected_version`` is the version the caller observed as active when
        it decided to swap.  If ``enforce_expected`` is set and the active
        version has changed since then, the caller is stale and gets
        ``SwapConflict``.  The claim is keyed by the current old version, so of
        several swaps that observed the *same* old version at most one can
        proceed.
        """
        with self._lock:
            active = self._state["active_version"]
            if enforce_expected and expected_version != active:
                raise SwapConflict(
                    f"swap precondition failed: caller observed active version "
                    f"{expected_version!r}, but the current active version is {active!r}"
                )
            key = active if active is not None else CLAIM_NONE
            if key in self._claims:
                raise SwapConflict(
                    f"a swap from version {active!r} is already in progress"
                )
            self._claims[key] = token
            return active

    def end_swap(self, old_version: Optional[str], token: str) -> None:
        key = old_version if old_version is not None else CLAIM_NONE
        with self._lock:
            if self._claims.get(key) == token:
                del self._claims[key]

    def reserve_any_slot(self, version: str) -> str:
        """Atomically pick an idle slot and register a loading candidate.

        A version id whose previous attempt *failed* may be retried; the new
        attempt keeps the earlier error for auditing.  Any other existing
        version id is rejected, so a live or historical version can never be
        overwritten.
        """
        with self._lock:
            previous = self._versions.get(version)
            attempt = 1
            previous_error = None
            if previous is not None:
                if previous["state"] != VERSION_FAILED:
                    raise SwapConflict(
                        f"version {version!r} already exists ({previous['state']})"
                    )
                attempt = int(previous.get("attempt", 1)) + 1
                previous_error = previous.get("error")
            free = sorted(
                sid
                for sid, s in self._slots.items()
                if s["process_state"] == STATE_IDLE
            )
            if not free:
                details = []
                for sid in sorted(self._slots):
                    slot = self._slots[sid]
                    bound = sorted(
                        b["device_id"]
                        for b in self._bindings.values()
                        if slot["version"] is not None
                        and b["version"] == slot["version"]
                    )
                    reasons = "; ".join(_slot_hold_reasons(slot, bound)) or "occupied"
                    details.append(f"{sid}={slot['version']} ({reasons})")
                raise NoCapacity(
                    "both model process slots are occupied ("
                    + ", ".join(details)
                    + "); wait for the draining version to finish or unbind its devices"
                )
            slot_id = free[0]
            now = time.time()
            slot = dict(self._slots[slot_id])
            slot.update(
                version=version,
                process_state=STATE_LOADING,
                pid=None,
                in_flight=0,
                accepted=0,
                completed=0,
                started_at=now,
                idle_since=None,
                generation=slot["generation"] + 1,
            )
            self._slots[slot_id] = slot
            self._versions[version] = {
                "version": version,
                "slot_id": slot_id,
                "pid": None,
                "state": VERSION_LOADING,
                "process_state": STATE_LOADING,
                "created_at": now,
                "tested_at": None,
                "activated_at": None,
                "retired_at": None,
                "error": None,
                "attempt": attempt,
                "previous_error": previous_error,
                "accept_closed": False,
            }
            return slot_id

    def set_pid(self, version: str, pid: int) -> None:
        with self._lock:
            info = self._versions.get(version)
            if info is None:
                return
            info = dict(info)
            info["pid"] = pid
            self._versions[version] = info
            slot = self._slots.get(info["slot_id"])
            if slot is not None and slot["version"] == version:
                slot = dict(slot)
                slot["pid"] = pid
                self._slots[info["slot_id"]] = slot

    def set_model_shape(self, version: str, n_features: int, n_classes: int) -> None:
        """Record the candidate's input/output dimensions for request validation."""
        with self._lock:
            info = self._versions.get(version)
            if info is None:
                return
            info = dict(info)
            info["n_features"] = int(n_features)
            info["n_classes"] = int(n_classes)
            self._versions[version] = info

    def mark_candidate_tested(self, version: str) -> None:
        with self._lock:
            info = self._versions.get(version)
            if info is None or info["state"] != VERSION_LOADING:
                raise SwapConflict(f"version {version!r} is not a loading candidate")
            info = dict(info)
            info["tested_at"] = time.time()
            self._versions[version] = info

    def fail_candidate(self, version: str, error: str) -> None:
        """Mark a loading candidate failed and free its slot (process exited)."""
        with self._lock:
            info = self._versions.get(version)
            if info is None or info["state"] != VERSION_LOADING:
                return
            info = dict(info)
            info.update(
                state=VERSION_FAILED,
                process_state=STATE_IDLE,
                error=error,
                retired_at=time.time(),
            )
            self._versions[version] = info
            slot = self._slots.get(info["slot_id"])
            if slot is not None and slot["version"] == version:
                slot = dict(slot)
                slot.update(
                    version=None,
                    process_state=STATE_IDLE,
                    pid=None,
                    in_flight=0,
                    idle_since=time.time(),
                )
                self._slots[info["slot_id"]] = slot

    # ------------------------------------------------------------------
    # Commit / inference / drain
    # ------------------------------------------------------------------
    def commit_swap(self, version: str, old_version: Optional[str], token: str) -> None:
        with self._lock:
            active = self._state["active_version"]
            if active != old_version:
                raise SwapConflict(
                    f"active version changed from {old_version!r} to {active!r}; "
                    "candidate was not promoted"
                )
            key = active if active is not None else CLAIM_NONE
            if self._claims.get(key) != token:
                raise SwapConflict("swap claim was lost")
            info = self._versions.get(version)
            if info is None or info["state"] != VERSION_LOADING:
                raise SwapConflict(f"version {version!r} is not a loading candidate")
            if not info.get("tested_at"):
                raise SwapConflict(f"version {version!r} has not passed its smoke test")

            if active is not None:
                old = dict(self._versions[active])
                old.update(
                    state=VERSION_RETIRED,
                    process_state=STATE_DRAINING,
                    retired_at=time.time(),
                )
                self._versions[active] = old
                old_slot = self._slots.get(old["slot_id"])
                if old_slot is not None and old_slot["version"] == active:
                    old_slot = dict(old_slot)
                    old_slot["process_state"] = STATE_DRAINING
                    self._slots[old["slot_id"]] = old_slot

            new = dict(info)
            new.update(
                state=VERSION_ACTIVE,
                process_state=STATE_ACTIVE,
                activated_at=time.time(),
            )
            self._versions[version] = new
            slot = self._slots.get(new["slot_id"])
            if slot is None or slot["version"] != version:
                raise SwapConflict("candidate slot ownership changed")
            slot = dict(slot)
            slot["process_state"] = STATE_ACTIVE
            self._slots[new["slot_id"]] = slot
            self._state["active_version"] = version
            del self._claims[key]

    def accept_work(
        self, n_features: Optional[int] = None, device_id: Optional[str] = None
    ) -> Tuple[str, str]:
        """Pin an inference to its version and count it in-flight.

        Without ``device_id`` (or for an unbound device) the request is pinned
        to the currently active version.  A *bound* device is pinned to its
        bound version instead -- active or retired-but-still-draining -- and
        if that version can no longer serve, ``BoundWorkerUnavailable`` is
        raised rather than silently rerouting to the current version.

        The version choice, the feature-width validation against *that*
        version, and the in-flight increment all happen in this one critical
        section, so binding, admission and swap commits can interleave without
        ever routing a request to the wrong version.
        """
        with self._lock:
            binding = (
                self._bindings.get(device_id) if device_id is not None else None
            )
            if binding is not None:
                return self._accept_bound(binding, n_features)
            version = self._state["active_version"]
            if version is None:
                raise NoActiveModel("no model is active")
            info = self._versions.get(version)
            if info is None or info["state"] != VERSION_ACTIVE:
                raise NoActiveModel(f"version {version!r} is not active")
            self._check_features(info, n_features)
            slot = self._slots.get(info["slot_id"])
            if (
                slot is None
                or slot["version"] != version
                or slot["process_state"] != STATE_ACTIVE
            ):
                raise NoActiveModel("active slot is inconsistent")
            slot = dict(slot)
            slot["in_flight"] += 1
            slot["accepted"] += 1
            self._slots[info["slot_id"]] = slot
            return version, info["slot_id"]

    def _accept_bound(
        self, binding: Dict[str, Any], n_features: Optional[int]
    ) -> Tuple[str, str]:
        """Admission for a bound device; called with the registry lock held."""
        device_id = binding["device_id"]
        version = binding["version"]
        info = self._versions.get(version)
        if info is None:
            raise BoundWorkerUnavailable(
                device_id, version, "bound version is not registered on this service"
            )
        if info["state"] == VERSION_FAILED:
            raise BoundWorkerUnavailable(
                device_id,
                version,
                f"bound version failed ({info.get('error') or 'unknown error'})",
            )
        if info["state"] == VERSION_RETIRED:
            # A retired version may keep serving its bound devices from the
            # draining process -- but only until the drain gate closes it.
            if info.get("accept_closed") or info["process_state"] != STATE_DRAINING:
                raise BoundWorkerUnavailable(
                    device_id,
                    version,
                    "bound version was retired and its worker process has exited",
                )
        elif info["state"] != VERSION_ACTIVE:
            raise BoundWorkerUnavailable(
                device_id, version, f"bound version is {info['state']}"
            )
        self._check_features(info, n_features)
        slot = self._slots.get(info["slot_id"])
        if (
            slot is None
            or slot["version"] != version
            or slot["process_state"] not in (STATE_ACTIVE, STATE_DRAINING)
        ):
            raise BoundWorkerUnavailable(
                device_id, version, "bound version's process slot is gone"
            )
        slot = dict(slot)
        slot["in_flight"] += 1
        slot["accepted"] += 1
        self._slots[info["slot_id"]] = slot
        return version, info["slot_id"]

    @staticmethod
    def _check_features(info: Dict[str, Any], n_features: Optional[int]) -> None:
        if (
            n_features is not None
            and info.get("n_features") is not None
            and int(info["n_features"]) != n_features
        ):
            raise FeatureMismatch(
                f"version {info['version']!r} expects {info['n_features']} features, "
                f"got {n_features}",
                version=info["version"],
                expected=int(info["n_features"]),
            )

    def complete_work(self, version: str) -> None:
        with self._lock:
            info = self._versions.get(version)
            if info is None:
                return
            slot = self._slots.get(info["slot_id"])
            if slot is None or slot["version"] != version:
                return
            slot = dict(slot)
            slot["in_flight"] = max(0, slot["in_flight"] - 1)
            slot["completed"] += 1
            self._slots[info["slot_id"]] = slot

    def release_slot(self, slot_id: str, version: str, process_exited: bool) -> bool:
        """Free a drained slot.

        ``process_exited`` must be True: slot reuse is gated on the OS process
        actually being gone, not on the API's intent to stop it.
        """
        if not process_exited:
            return False
        with self._lock:
            slot = self._slots.get(slot_id)
            if slot is None or slot["version"] != version:
                return False
            if slot["in_flight"] != 0:
                return False
            if slot["process_state"] not in (STATE_DRAINING, STATE_LOADING):
                return False
            slot = dict(slot)
            slot.update(
                version=None,
                process_state=STATE_IDLE,
                pid=None,
                idle_since=time.time(),
            )
            self._slots[slot_id] = slot
            info = self._versions.get(version)
            if info is not None:
                info = dict(info)
                info["process_state"] = STATE_IDLE
                self._versions[version] = info
            return True

    def try_begin_drain(self, version: str) -> bool:
        """Atomically open the drain gate for a retired version.

        Returns True only when the version is retired, its slot is draining,
        no accepted inference is still running inside it, *and* no device is
        bound to it any more.  On success the version's ``accept_closed``
        flag is set in the same critical section, so no new bound request can
        be admitted while the API stops the process (bindings can never be
        (re)created on a retired version, so the gate cannot be re-opened).
        """
        with self._lock:
            info = self._versions.get(version)
            if info is None or info["state"] != VERSION_RETIRED:
                return False
            if info.get("accept_closed"):
                return False
            slot = self._slots.get(info["slot_id"])
            if (
                slot is None
                or slot["version"] != version
                or slot["process_state"] != STATE_DRAINING
                or slot["in_flight"] != 0
            ):
                return False
            if any(b["version"] == version for b in self._bindings.values()):
                return False
            info = dict(info)
            info["accept_closed"] = True
            self._versions[version] = info
            return True

    def fail_retired(self, version: str, error: str) -> bool:
        """A retired (draining) worker died unexpectedly.

        Settles its in-flight count, frees the slot and marks the version
        failed.  Device bindings are deliberately kept: bound devices get an
        explicit "bound worker unavailable" error instead of a silent reroute
        to the current version.
        """
        with self._lock:
            info = self._versions.get(version)
            if info is None or info["state"] != VERSION_RETIRED:
                return False
            info = dict(info)
            slot = self._slots.get(info["slot_id"])
            if slot is not None and slot["version"] == version:
                slot = dict(slot)
                slot["completed"] += slot["in_flight"]
                slot.update(
                    version=None,
                    process_state=STATE_IDLE,
                    pid=None,
                    in_flight=0,
                    idle_since=time.time(),
                )
                self._slots[info["slot_id"]] = slot
            info.update(
                state=VERSION_FAILED,
                process_state=STATE_IDLE,
                error=error,
                accept_closed=True,
            )
            self._versions[version] = info
            return True

    def fail_active(self, version: str, error: str) -> bool:
        """Take a crashed active version out of service and free its slot.

        Used when the worker process dies unexpectedly.  Refuses while work is
        still counted in-flight (those requests will fail on their own and
        decrement the counter), and never touches a different active version.
        """
        with self._lock:
            info = self._versions.get(version)
            if info is None or info["state"] != VERSION_ACTIVE:
                return False
            slot = self._slots.get(info["slot_id"])
            if slot is None or slot["version"] != version or slot["in_flight"] != 0:
                return False
            info = dict(info)
            info.update(state=VERSION_FAILED, error=error, retired_at=time.time())
            self._versions[version] = info
            slot = dict(slot)
            slot.update(
                version=None,
                process_state=STATE_IDLE,
                pid=None,
                in_flight=0,
                idle_since=time.time(),
            )
            self._slots[info["slot_id"]] = slot
            if self._state["active_version"] == version:
                self._state["active_version"] = None
            return True

    def settle_dead_worker(self, version: str) -> bool:
        """If a worker died mid-request, stop counting its in-flight work.

        Called by the drain/reaper loop once the OS process is gone: the
        corresponding HTTP calls have failed or will fail, so keeping the
        counter raised would wedge the slot forever.
        """
        with self._lock:
            info = self._versions.get(version)
            if info is None:
                return False
            slot = self._slots.get(info["slot_id"])
            if slot is None or slot["version"] != version:
                return False
            if slot["in_flight"] == 0:
                return False
            slot = dict(slot)
            slot["completed"] += slot["in_flight"]
            slot["in_flight"] = 0
            self._slots[info["slot_id"]] = slot
            return True


# ---------------------------------------------------------------------------
# API-side worker process handle
# ---------------------------------------------------------------------------


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


class WorkerHandle:
    """One model worker OS process and its private control directory."""

    def __init__(
        self,
        slot_id: str,
        version: str,
        model_path: str,
        work_dir: str,
        host: str = "127.0.0.1",
    ) -> None:
        self.slot_id = slot_id
        self.version = version
        self.model_path = model_path
        self.host = host
        self.port: Optional[int] = None
        self.pid: Optional[int] = None
        self._proc: Optional[subprocess.Popen] = None
        self.control_dir = os.path.join(work_dir, f"{slot_id}-{uuid.uuid4().hex[:8]}")
        os.makedirs(self.control_dir, exist_ok=True)
        self.ready_file = os.path.join(self.control_dir, "ready.json")

    def inference_url(self) -> str:
        if self.port is None:
            raise RuntimeError(f"worker {self.version} is not listening yet")
        return f"http://{self.host}:{self.port}/infer"

    def status_url(self) -> str:
        if self.port is None:
            raise RuntimeError(f"worker {self.version} is not listening yet")
        return f"http://{self.host}:{self.port}/status"

    def spawn(
        self,
        slow_load_ms: int = 0,
        simulate_load_failure: bool = False,
        load_timeout: float = 30.0,
    ) -> None:
        """Start the worker process (does not wait for readiness)."""
        root = str(Path(__file__).resolve().parent.parent)
        cmd = [
            sys.executable,
            "-m",
            "app.worker_launcher",
            self.slot_id,
            self.version,
            self.model_path,
            self.control_dir,
            self.ready_file,
            self.host,
            str(slow_load_ms),
            "1" if simulate_load_failure else "0",
        ]
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        self._proc = subprocess.Popen(
            cmd,
            start_new_session=True,
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        self.pid = self._proc.pid

    def wait_ready(self, timeout: float = 30.0) -> Dict[str, Any]:
        """Block until the worker writes its ready handshake or exits."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            ready = _read_json(self.ready_file)
            if ready is not None:
                if ready.get("ok") and ready.get("port"):
                    self.port = int(ready["port"])
                return ready
            if self._proc is not None and self._proc.poll() is not None:
                raise RuntimeError(
                    f"worker exited during load (exit code {self._proc.returncode})"
                )
            time.sleep(0.02)
        raise TimeoutError(f"worker did not become ready within {timeout:.1f}s")

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def wait_exit(self, timeout: float) -> bool:
        if self._proc is None:
            return True
        try:
            self._proc.wait(timeout=timeout)
            return True
        except subprocess.TimeoutExpired:
            return False

    def stop(self, timeout: float = 10.0) -> None:
        """Terminate the process group and reap the child."""
        if self._proc is None:
            return
        if self._proc.poll() is not None:
            self._proc.wait()
            return
        self._signal_group(signal.SIGTERM)
        if not self.wait_exit(timeout):
            self._signal_group(signal.SIGKILL)
            self.wait_exit(timeout)

    def _signal_group(self, sig: int) -> None:
        try:
            os.killpg(os.getpgid(self.pid), sig)  # type: ignore[arg-type]
        except (ProcessLookupError, PermissionError, TypeError):
            pass
