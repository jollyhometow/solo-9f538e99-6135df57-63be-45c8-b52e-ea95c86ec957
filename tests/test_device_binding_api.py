"""Integration tests for device bindings against a real API and real workers.

Scenarios: bound devices keep the old version after a global swap, the old
process only exits once unbound *and* drained, a crashed bound worker yields an
explicit 503 (never a silent reroute), and the binding/admission/swap
interleavings never route a request to the wrong version.
"""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ApiServer:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.port = _free_port()
        self.proc: subprocess.Popen | None = None
        self.log = open(data_dir / "api.log", "w", encoding="utf-8")

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "ApiServer":
        env = {**os.environ, "DATA_DIR": str(self.data_dir), "LOG_LEVEL": "WARNING"}
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--log-level",
                "warning",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + 30
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("API exited during startup; log: " + self.log.name)
            try:
                if httpx.get(f"{self.base}/healthz", timeout=1.0).status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.05)
        raise TimeoutError("API did not start; log: " + self.log.name)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            os.killpg(os.getpgid(self.proc.pid), 15)
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(self.proc.pid), 9)
                self.proc.wait(10)
        self.proc = None

    def __enter__(self) -> "ApiServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
        subprocess.run(
            ["pkill", "-f", f"{self.data_dir}/workers"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.log.close()


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("qcbind")
    with ApiServer(data_dir) as server:
        yield server
    shutil.rmtree(data_dir, ignore_errors=True)


def artifact(version: str, weights, bias, labels, **extra):
    return {"version": version, "weights": weights, "bias": bias, "labels": labels, **extra}


W_A = [[1.0, 0.0], [0.0, 1.0]]
W_B = [[0.0, 1.0], [1.0, 0.0]]
LABELS = ["defect-A", "defect-B"]


def upload(api: ApiServer, payload, timeout=40.0):
    return httpx.post(f"{api.base}/admin/models", json=payload, timeout=timeout)


def infer(api: ApiServer, features, device_id=None, timeout_ms=None, slow_ms=0, timeout=40.0):
    body = {"features": features, "slow_ms": slow_ms}
    if device_id is not None:
        body["device_id"] = device_id
    if timeout_ms is not None:
        body["timeout_ms"] = timeout_ms
    return httpx.post(f"{api.base}/infer", json=body, timeout=timeout)


def bind(api: ApiServer, device_id: str, version=None):
    payload = {} if version is None else {"version": version}
    return httpx.put(f"{api.base}/admin/devices/{device_id}/binding", json=payload, timeout=5.0)


def unbind(api: ApiServer, device_id: str):
    return httpx.delete(f"{api.base}/admin/devices/{device_id}/binding", timeout=5.0)


def status(api: ApiServer):
    return httpx.get(f"{api.base}/admin/status", timeout=5.0).json()


def wait_for(predicate, timeout=10.0, interval=0.05):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not met in time")


def test_01_bind_and_infer_pinned_version(api):
    assert upload(api, artifact("b1", W_A, [0.0, 0.0], LABELS)).status_code == 201

    resp = bind(api, "press-07")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["version"] == "b1"
    assert body["serving"] is True
    assert body["previous_version"] is None

    result = infer(api, [0.9, 0.1], device_id="press-07")
    assert result.status_code == 200, result.text
    assert result.json()["version"] == "b1"
    assert result.json()["routing"] == "bound"
    assert result.json()["device_id"] == "press-07"

    # Unbound device id behaves like anonymous traffic.
    anon = infer(api, [0.9, 0.1], device_id="other-device")
    assert anon.json()["routing"] == "active"


def test_02_bound_device_keeps_old_version_after_swap(api):
    assert upload(api, artifact("b2", W_B, [0.0, 0.0], LABELS)).status_code == 201
    assert status(api)["active_version"] == "b2"

    # The bound device is still served by b1 (the version in service at bind time).
    resp = infer(api, [0.9, 0.1], device_id="press-07")
    assert resp.status_code == 200, resp.text
    assert resp.json()["version"] == "b1"
    assert resp.json()["label"] == "defect-A"  # b1 weights
    assert resp.json()["routing"] == "bound"

    # Anonymous and unbound-device traffic uses the new version.
    for kwargs in ({}, {"device_id": "fresh-device"}):
        resp = infer(api, [0.9, 0.1], **kwargs)
        assert resp.json()["version"] == "b2"
        assert resp.json()["label"] == "defect-B"  # b2 weights

    # Status shows the binding and why the old slot is still occupied.
    st = status(api)
    assert st["slots_in_use"] == 2
    assert [b["device_id"] for b in st["bindings"]] == ["press-07"]
    assert st["bindings"][0]["version"] == "b1"
    assert st["bindings"][0]["serving"] is True
    old_slot = next(s for s in st["slots"] if s["version"] == "b1")
    assert old_slot["process_state"] == "draining"
    assert old_slot["bound_devices"] == ["press-07"]
    assert any("press-07" in r for r in old_slot["hold_reasons"])

    # GET endpoints agree.
    listing = httpx.get(f"{api.base}/admin/bindings", timeout=5.0).json()
    assert [b["device_id"] for b in listing["bindings"]] == ["press-07"]
    single = httpx.get(f"{api.base}/admin/devices/press-07/binding", timeout=5.0)
    assert single.status_code == 200
    assert single.json()["version"] == "b1"


def test_03_bound_old_version_blocks_third_load(api):
    # b1 (bound, draining) + b2 (active) occupy both slots: a third version
    # must be refused, and the refusal must explain the binding.
    resp = upload(api, artifact("b3", W_A, [0.0, 0.0], LABELS))
    assert resp.status_code == 429, resp.text
    detail = resp.json()["detail"]
    assert detail["error"] == "capacity_exhausted"
    assert "press-07" in detail["message"]
    assert status(api)["active_version"] == "b2"  # current version untouched


def test_04_unbind_releases_slot_and_device_uses_current(api):
    resp = unbind(api, "press-07")
    assert resp.status_code == 200, resp.text
    assert resp.json()["released_version"] == "b1"
    assert unbind(api, "press-07").status_code == 404
    assert httpx.get(f"{api.base}/admin/devices/press-07/binding", timeout=5.0).status_code == 404

    # The old version drains and its slot is released.
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=10)
    st = status(api)
    assert st["bindings"] == []
    b1 = next(v for v in st["versions"] if v["version"] == "b1")
    assert b1["state"] == "retired"
    assert b1["process_state"] == "idle"

    # The device now uses the current version, and a third load fits again.
    assert infer(api, [0.9, 0.1], device_id="press-07").json()["version"] == "b2"
    assert upload(api, artifact("b3", W_A, [0.0, 0.0], LABELS)).status_code == 201
    assert status(api)["active_version"] == "b3"


def test_05_bind_only_version_in_service(api):
    # b2 is retired, b3 is active: binding to b2 must be rejected.
    resp = bind(api, "lathe-02", version="b2")
    assert resp.status_code == 409, resp.text
    detail = resp.json()["detail"]
    assert detail["error"] == "version_not_active"
    assert detail["active_version"] == "b3"
    assert httpx.get(f"{api.base}/admin/devices/lathe-02/binding", timeout=5.0).status_code == 404

    # Unknown device ids are validated.
    assert bind(api, "bad id!").status_code == 422
    assert infer(api, [0.9, 0.1], device_id="bad id!").status_code == 422


def test_06_crashed_bound_worker_gives_explicit_503(api):
    assert bind(api, "press-09").json()["version"] == "b3"
    assert upload(api, artifact("b4", W_B, [0.0, 0.0], LABELS)).status_code == 201
    assert infer(api, [0.9, 0.1], device_id="press-09").json()["version"] == "b3"

    # Kill the bound (retired) worker process directly.
    st = status(api)
    pid = next(s["pid"] for s in st["slots"] if s["version"] == "b3")
    os.kill(pid, signal.SIGKILL)
    wait_for(
        lambda: next(
            (v for v in status(api)["versions"] if v["version"] == "b3"),
            {},
        ).get("state")
        == "failed",
        timeout=10,
    )

    # The bound device gets an explicit 503 -- never a silent reroute to b4.
    resp = infer(api, [0.9, 0.1], device_id="press-09")
    assert resp.status_code == 503, resp.text
    detail = resp.json()["detail"]
    assert detail["error"] == "bound_worker_unavailable"
    assert detail["bound_version"] == "b3"
    assert detail["device_id"] == "press-09"

    # Anonymous traffic is unaffected; the binding is shown as not serving.
    assert infer(api, [0.9, 0.1]).json()["version"] == "b4"
    binding = httpx.get(f"{api.base}/admin/devices/press-09/binding", timeout=5.0).json()
    assert binding["version"] == "b3"
    assert binding["serving"] is False
    assert binding["version_state"] == "failed"

    # Explicitly moving the device to the current version restores service.
    moved = bind(api, "press-09")
    assert moved.status_code == 200
    assert moved.json()["version"] == "b4"
    assert moved.json()["previous_version"] == "b3"
    assert infer(api, [0.9, 0.1], device_id="press-09").json()["version"] == "b4"
    assert unbind(api, "press-09").status_code == 200


def test_07_feature_width_validated_against_bound_version(api):
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=10)
    assert upload(api, artifact("w1", W_A, [0.0, 0.0], LABELS)).status_code == 201
    assert bind(api, "wide-1").status_code == 200
    wide3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert upload(api, artifact("w2", wide3, [0.0, 0.0], LABELS)).status_code == 201

    # Bound device still speaks the old 2-feature protocol.
    assert infer(api, [0.9, 0.1], device_id="wide-1").json()["version"] == "w1"
    mismatch = infer(api, [0.9, 0.1, 0.0], device_id="wide-1")
    assert mismatch.status_code == 422
    assert mismatch.json()["detail"]["version"] == "w1"
    # Anonymous traffic must use the new 3-feature protocol.
    assert infer(api, [0.9, 0.1]).status_code == 422
    assert infer(api, [0.9, 0.1, 0.0]).json()["version"] == "w2"
    assert unbind(api, "wide-1").status_code == 200
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=10)


def test_08_interleavings_never_misroute(api):
    """Bind/admission/swap racing each other still route every request right."""
    active = status(api)["active_version"]
    assert active == "w2"

    # 1. A bind during a slow candidate load pins the *currently serving*
    #    version, not the loading candidate.
    upload_result = {}
    w3_weights = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]  # 2 classes x 3 features

    def do_upload():
        upload_result["r"] = upload(
            api, artifact("w3", w3_weights, [0.0, 0.0], LABELS, slow_load_ms=1200)
        )

    t = threading.Thread(target=do_upload)
    t.start()
    time.sleep(0.3)  # candidate is loading, w2 still active
    assert bind(api, "race-1").json()["version"] == "w2"
    t.join()
    assert upload_result["r"].status_code == 201, upload_result["r"].text
    assert status(api)["active_version"] == "w3"
    assert infer(api, [0.9, 0.1, 0.0], device_id="race-1").json()["version"] == "w2"
    assert infer(api, [0.9, 0.1, 0.0]).json()["version"] == "w3"

    # 2. An in-flight bound request finishes on its pinned version even when
    #    the device is unbound mid-flight; only *new* requests move over.
    in_flight = {}

    def slow_call():
        in_flight["r"] = infer(
            api, [0.9, 0.1, 0.0], device_id="race-1", slow_ms=1500, timeout_ms=8000
        )

    t = threading.Thread(target=slow_call)
    t.start()
    wait_for(
        lambda: any(
            s["version"] == "w2" and s["in_flight"] == 1 for s in status(api)["slots"]
        ),
        timeout=5,
    )
    assert unbind(api, "race-1").status_code == 200
    t.join()
    assert in_flight["r"].status_code == 200
    assert in_flight["r"].json()["version"] == "w2"  # pinned at admission
    assert infer(api, [0.9, 0.1, 0.0], device_id="race-1").json()["version"] == "w3"

    # 3. The old version exits only after the unbind AND the finished work.
    wait_for(lambda: status(api)["slots_in_use"] == 1, timeout=10)
    assert status(api)["active_version"] == "w3"


def test_09_docs_and_status_expose_bindings(api):
    assert httpx.get(f"{api.base}/docs", timeout=5.0).status_code == 200
    spec = httpx.get(f"{api.base}/openapi.json", timeout=5.0).json()
    assert "/admin/devices/{device_id}/binding" in spec["paths"]
    assert "/admin/bindings" in spec["paths"]
    st = status(api)
    assert "bindings" in st and "hold_reasons" in st["slots"][0]


def test_restart_restores_bindings_as_explicit_503(tmp_path):
    """Bindings survive a restart; since workers do not, the device gets a
    clear 503 instead of a silent reroute to whatever is loaded next."""
    data_dir = tmp_path / "restart-data"
    data_dir.mkdir()
    with ApiServer(data_dir) as server:
        assert upload(server, artifact("r1", W_A, [0.0, 0.0], LABELS)).status_code == 201
        assert bind(server, "press-11").status_code == 200
        assert (data_dir / "bindings.json").exists()

    with ApiServer(data_dir) as server2:
        # The binding is back, marked as not serving.
        listing = httpx.get(f"{server2.base}/admin/bindings", timeout=5.0).json()
        assert [b["device_id"] for b in listing["bindings"]] == ["press-11"]
        assert listing["bindings"][0]["serving"] is False
        resp = infer(server2, [0.9, 0.1], device_id="press-11")
        assert resp.status_code == 503
        assert resp.json()["detail"]["error"] == "bound_worker_unavailable"
        # A fresh model serves anonymous traffic; the bound device must be
        # explicitly re-bound to move on.
        assert upload(server2, artifact("r2", W_B, [0.0, 0.0], LABELS)).status_code == 201
        assert infer(server2, [0.9, 0.1]).json()["version"] == "r2"
        assert infer(server2, [0.9, 0.1], device_id="press-11").status_code == 503
        assert bind(server2, "press-11").json()["version"] == "r2"
        assert infer(server2, [0.9, 0.1], device_id="press-11").json()["version"] == "r2"
