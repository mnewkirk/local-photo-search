"""`--catchup` through every fleet layer (batch catch-up, Task 3).

Every layer between the admin UI and the claim request used to copy filter
keys one by one from a fixed list, so an unknown key was silently dropped and
the fleet ran over the WHOLE library. These pin that the catch-up scope
survives each hop — admin flags, run-workers.sh, `cli.py worker`, and the
worker's claim/status payloads — and that every hop refuses rather than
launching unscoped.
"""

import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest
from fastapi import HTTPException

from photosearch import worker as W

REPO = Path(__file__).resolve().parent.parent
CATCHUP_DONE = "No unfinished batches to catch up"


# ---------------------------------------------------------------------------
# admin_api
# ---------------------------------------------------------------------------

def test_admin_flag():
    from photosearch.admin_api import _filters_to_worker_flags
    assert _filters_to_worker_flags({"catchup": True}) == ["--catchup"]
    assert _filters_to_worker_flags({"catchup": False}) == []


def _stub_launch(monkeypatch):
    import photosearch.admin_api as A
    calls = []

    class R:
        returncode = 0; stdout = "ok"; stderr = ""

    monkeypatch.setattr(A.subprocess, "run", lambda cmd, **kw: (calls.append(cmd), R())[1])
    monkeypatch.setattr(A, "_run_workers_script", lambda: __file__)
    monkeypatch.setattr(A, "_fleet_server_url", lambda: "http://nas:8000")
    monkeypatch.setattr(A, "_native_repo_dir", lambda: ".")
    monkeypatch.setattr(A, "_fleet_env", lambda: {})
    # No client fixture here, so no test DB: the catch-up guard would open
    # web._db_path (a relative photo_index.db in the cwd).
    monkeypatch.setattr(A, "_catchup_run_live", lambda: None)
    return A, calls


def test_workers_start_refuses_unmapped_filters(monkeypatch):
    A, calls = _stub_launch(monkeypatch)
    with pytest.raises(HTTPException) as ei:
        A.admin_workers_start(A.WorkersStartRequest(passes=["clip"], filters={"bogus": 1}))
    assert ei.value.status_code == 400
    assert ei.value.detail == ("filters given but none map to a worker flag — "
                               "refusing an unscoped fleet")
    assert calls == []


def test_workers_start_refuses_partly_unknown_filters(monkeypatch):
    """A known key alongside an unknown one must not launch wider than asked."""
    A, calls = _stub_launch(monkeypatch)
    with pytest.raises(HTTPException) as ei:
        A.admin_workers_start(A.WorkersStartRequest(
            passes=["clip"], filters={"camera": "X", "bogus": 1}))
    assert ei.value.status_code == 400 and "bogus" in ei.value.detail
    assert calls == []


def test_workers_start_passes_catchup(monkeypatch):
    A, calls = _stub_launch(monkeypatch)
    A.admin_workers_start(A.WorkersStartRequest(passes=["clip"], filters={"catchup": True}))
    assert "--catchup" in calls[0]


def test_workers_start_refuses_catchup_with_other_filters(monkeypatch):
    A, calls = _stub_launch(monkeypatch)
    with pytest.raises(HTTPException) as ei:
        A.admin_workers_start(A.WorkersStartRequest(
            passes=["clip"], filters={"catchup": True, "camera": "X"}))
    assert ei.value.status_code == 400
    assert calls == []


# ---------------------------------------------------------------------------
# cli.py worker
# ---------------------------------------------------------------------------

def test_cli_worker_sends_catchup(monkeypatch):
    from click.testing import CliRunner
    import cli
    seen = {}
    monkeypatch.setattr(W, "run_worker", lambda **kw: seen.update(kw))
    monkeypatch.setattr(W, "install_log_timestamps", lambda: None)
    r = CliRunner().invoke(cli.cli, ["worker", "-s", "http://x", "-p", "clip", "--catchup"])
    assert r.exit_code == 0, r.output
    assert seen["filters"] == {"catchup": True}
    assert seen["directory"] is None and seen["collection_id"] is None


@pytest.mark.parametrize("extra", [
    ["-d", "/photos/2026/x"],
    ["--collection", "3"],
    ["--camera", "X"],
    ["--force"],
])
def test_cli_worker_catchup_exclusive(monkeypatch, extra):
    from click.testing import CliRunner
    import cli
    called = []
    monkeypatch.setattr(W, "run_worker", lambda **kw: called.append(kw))
    r = CliRunner().invoke(cli.cli, ["worker", "-s", "http://x", "-p", "clip",
                                     "--catchup", *extra])
    assert r.exit_code == 1, r.output
    assert called == []


# ---------------------------------------------------------------------------
# worker: payloads + scope echo, driven through the REAL WorkerClient
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, code=200, body=None):
        self.status_code = code
        self.ok = code < 400
        self._body = body if body is not None else {}
        self.text = json.dumps(self._body)
        self.reason = "x"
        self.headers = {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if not self.ok:
            import requests
            raise requests.HTTPError(f"{self.status_code}", response=self)

    def close(self):
        pass


class _Session:
    """Records every request; answers from a script."""

    def __init__(self, status_resp, claim_resps):
        self.headers = {}
        self.requests = []          # (endpoint, payload-or-params)
        self.status_resp = status_resp
        self.claim_resps = list(claim_resps)

    def get(self, url, params=None, timeout=None, **kw):
        if url.endswith("/api/health"):
            return _Resp(200, {"ok": True})
        if url.endswith("/api/worker/status"):
            p = dict(params or {})
            if "filters" in p:
                p["filters"] = json.loads(p["filters"])
            self.requests.append(("status", p))
            return self.status_resp
        raise AssertionError(f"unexpected GET {url}")

    def request(self, method, url, json=None, **kw):
        if url.endswith("/api/worker/claim-batch"):
            self.requests.append(("claim", json))
            return self.claim_resps.pop(0) if self.claim_resps else _Resp(
                200, {"batch_id": None, "photos": []})
        if url.endswith("/api/worker/submit-results"):
            self.requests.append(("submit", json))
            return _Resp(200, {"written": 1, "processed": 1})
        raise AssertionError(f"unexpected {method} {url}")


def _drive(monkeypatch, tmp_path, session, passes=("clip",)):
    monkeypatch.setattr(W.requests, "Session", lambda: session)
    monkeypatch.setattr(W, "_download_batch", lambda c, photos, d: {p["id"]: "x" for p in photos})
    monkeypatch.setattr(W, "_process_clip", lambda d, **k: [{"photo_id": 1}])
    monkeypatch.setattr(W, "_unload_pass_models", lambda p: None)
    monkeypatch.setattr(W, "_flush_caches", lambda: None)
    monkeypatch.setattr(W.time, "sleep", lambda s: None)
    monkeypatch.setattr(W.tempfile, "mkdtemp", lambda **k: str(tmp_path))
    monkeypatch.setattr(W.shutil, "rmtree", lambda *a, **k: None)

    class _HB:
        def __init__(self, *a, **k): pass
        claim_lapsed = False
        def start(self): pass
        def stop(self): pass
    monkeypatch.setattr(W, "_ClaimHeartbeat", _HB)
    W.run_worker(server="http://fake", passes=list(passes), filters={"catchup": True})


def _status(scope=True):
    body = {"queue_depth": {"clip": 1}, "active_claims": []}
    if scope:
        body["scope"] = "catchup"
    return _Resp(200, body)


def test_worker_claim_status_payloads_carry_catchup(monkeypatch, tmp_path):
    s = _Session(_status(), [_Resp(200, {"batch_id": "b0001", "photos": [{"id": 1}],
                                         "remaining": 0})])
    _drive(monkeypatch, tmp_path, s)
    claims = [p for k, p in s.requests if k == "claim"]
    statuses = [p for k, p in s.requests if k == "status"]
    assert claims and statuses
    assert all(p["filters"] == {"catchup": True} for p in claims)
    assert all(p["filters"] == {"catchup": True} for p in statuses)
    assert any(k == "submit" for k, _ in s.requests)


def test_worker_aborts_without_scope_echo(monkeypatch, tmp_path):
    s = _Session(_status(scope=False), [])
    with pytest.raises(SystemExit) as ei:
        _drive(monkeypatch, tmp_path, s)
    assert str(ei.value.code) == ("server did not confirm the catch-up scope — "
                                  "refusing to claim")
    assert not any(k == "claim" for k, _ in s.requests)


def test_worker_scope_handshake_asks_for_one_pass(monkeypatch, tmp_path):
    """The scope echo does not depend on passes: the handshake counts one
    pass, not the whole pipeline (each count is a scan on the NAS)."""
    s = _Session(_status(scope=False), [])
    with pytest.raises(SystemExit):
        _drive(monkeypatch, tmp_path, s, passes=("clip", "faces", "quality"))
    statuses = [p for k, p in s.requests if k == "status"]
    assert statuses[0]["passes"] == "clip"
    assert statuses[0]["filters"] == {"catchup": True}


def test_worker_aborts_when_initial_status_fails(monkeypatch, tmp_path):
    s = _Session(_Resp(500, {"detail": "boom"}), [])
    with pytest.raises(SystemExit):
        _drive(monkeypatch, tmp_path, s)
    assert not any(k == "claim" for k, _ in s.requests)


def test_worker_initial_status_404_is_clean_exit(monkeypatch, tmp_path):
    s = _Session(_Resp(404, {"detail": CATCHUP_DONE}), [])
    _drive(monkeypatch, tmp_path, s)          # returns, no SystemExit
    assert not any(k == "claim" for k, _ in s.requests)


def test_worker_claim_404_is_clean_exit(monkeypatch, tmp_path):
    s = _Session(_status(), [
        _Resp(200, {"batch_id": "b0001", "photos": [{"id": 1}], "remaining": 3}),
        _Resp(404, {"detail": CATCHUP_DONE}),
    ])
    _drive(monkeypatch, tmp_path, s)          # returns, no exception
    assert [k for k, _ in s.requests].count("claim") == 2


def test_worker_other_claim_404_still_raises(monkeypatch, tmp_path):
    s = _Session(_status(), [_Resp(404, {"detail": "something else"})])
    with pytest.raises(RuntimeError):
        _drive(monkeypatch, tmp_path, s)


# ---------------------------------------------------------------------------
# run-workers.sh
# ---------------------------------------------------------------------------

def _sh(*args):
    return subprocess.run(["bash", "run-workers.sh", *args], cwd=REPO,
                          capture_output=True, text=True, timeout=60)


def _scope_lines(out):
    return dict(line.split("=", 1) for line in out.splitlines()
                if line.startswith(("FILTERS_JSON=", "WORKER_CMD=")))


def test_run_workers_print_scope():
    r = _sh("-s", "http://x", "-p", "clip", "--catchup", "--print-scope")
    assert r.returncode == 0, r.stderr
    lines = _scope_lines(r.stdout)
    assert json.loads(lines["FILTERS_JSON"]) == {"catchup": True}
    assert lines["FILTERS_JSON"] == '{"catchup": true}'
    assert "--catchup" in lines["WORKER_CMD"].split()


def test_run_workers_print_scope_other_filters_unchanged():
    r = _sh("-s", "http://x", "-p", "clip", "--camera", "KODAK PIXPRO", "--print-scope")
    assert r.returncode == 0, r.stderr
    lines = _scope_lines(r.stdout)
    assert json.loads(lines["FILTERS_JSON"]) == {"camera": "KODAK PIXPRO"}
    assert "--catchup" not in lines["WORKER_CMD"]


@pytest.mark.parametrize("extra", [
    ["-d", "/photos/x"],
    ["-c", "3"],
    ["--camera", "X"],
    ["--force"],
])
def test_run_workers_catchup_exclusive(extra):
    r = _sh("-s", "http://x", "-p", "clip", "--catchup", *extra, "--print-scope")
    assert r.returncode == 1, r.stdout
    assert "WORKER_CMD=" not in r.stdout


def test_run_workers_alive_no_fleet():
    r = _sh("--native", "--name", f"nosuchfleet-{uuid.uuid4().hex[:8]}", "--alive")
    assert r.returncode == 1


def test_run_workers_alive_live_and_dead_pids():
    name = f"alivetest-{uuid.uuid4().hex[:8]}"
    rundir = Path(f"/tmp/photosearch-worker-fleet-{name}")
    rundir.mkdir(parents=True)
    try:
        dead = subprocess.Popen(["true"]); dead.wait()
        (rundir / "worker-1.pid").write_text(str(dead.pid))
        assert _sh("--native", "--name", name, "--alive").returncode == 1
        (rundir / "worker-2.pid").write_text(str(os.getpid()))
        assert _sh("--native", "--name", name, "--alive").returncode == 0
    finally:
        shutil.rmtree(rundir, ignore_errors=True)


def test_run_workers_syntax():
    assert subprocess.run(["bash", "-n", "run-workers.sh"], cwd=REPO).returncode == 0


def test_worker_refuses_force_with_catchup(monkeypatch, tmp_path):
    s = _Session(_status(), [])
    monkeypatch.setattr(W.requests, "Session", lambda: s)
    with pytest.raises(SystemExit):
        W.run_worker(server="http://fake", passes=["clip"],
                     filters={"catchup": True}, force=True)
    assert not any(k in ("claim", "status") for k, _ in s.requests)
