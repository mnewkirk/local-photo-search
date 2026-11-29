"""Catch-up launch, NAS kick, and fleet guards (batch catch-up, Task 6).

The danger every guard here exists for: a second `run-workers.sh --native
--name ui` KILLS the running `ui` fleet. So a catch-up launch must refuse
while a catch-up run is live or any `ui` pid is alive, the per-batch and
maintenance launchers must refuse while a catch-up fleet runs, and the run
marker is written BEFORE the fleet starts (a double-click then sees it).

Nothing here launches a real fleet, docker or a server: `subprocess.run`,
`Popen`, `_ui_fleet_alive` and `batch_api._proxy` are patched throughout.
"""

import json
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from photosearch import admin_api as admin
from photosearch import batch_api, batch_state, ingest_batches

_DIR = "2090/2090-05-01_CATCHUP"


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.delenv("PHOTOSEARCH_NAS_URL", raising=False)
    batch_api._reset_cache()
    yield
    batch_api._reset_cache()


class _R:
    def __init__(self, returncode=0, stdout="ok", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


@pytest.fixture
def launch(monkeypatch):
    """Record every subprocess.run / Popen and stub out the NAS kick."""
    box = {"run": [], "popen": [], "kick": [], "alive": False,
           "run_rc": 0, "order": [],
           "real_kick": getattr(admin, "_kick_catchup_advance", None)}

    def fake_run(cmd, **kw):
        box["run"].append(cmd)
        box["order"].append("fleet")
        return _R(returncode=box["run_rc"])

    def fake_popen(cmd, **kw):
        box["popen"].append((cmd, kw))
        return object()

    def fake_kick():
        box["kick"].append(True)
        return {"started": True, "reason": None}

    monkeypatch.setattr(admin.subprocess, "run", fake_run)
    monkeypatch.setattr(admin.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(admin, "_ui_fleet_alive", lambda: box["alive"])
    monkeypatch.setattr(admin, "_kick_catchup_advance", fake_kick)
    return box


def _make_batch(db, directory=_DIR):
    db.add_photo(filepath=f"{directory}/a.jpg", filename="a.jpg",
                 date_taken="2090-05-01T10:00:00")
    return ingest_batches.register_batch(db, directory)


def _passes_of(cmd):
    return cmd[cmd.index("-p") + 1].split(",")


def _fleet_cmds(box):
    return [c for c in box["run"] if "--alive" not in c and "--stop" not in c]


# -------------------------------------------------------------------------
# POST /api/admin/batch-catchup
# -------------------------------------------------------------------------

def test_launch_uses_catchup_scope(client, db, launch, monkeypatch):
    _make_batch(db)
    seen = {}
    real = admin.admin_workers_start

    def spy(req, *, _catchup=False):
        seen["req"] = req
        seen["_catchup"] = _catchup
        return real(req, _catchup=_catchup)

    monkeypatch.setattr(admin, "admin_workers_start", spy)
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 200, r.text
    req = seen["req"]
    assert req.filters == {"catchup": True}
    assert req.sequential is True
    assert req.count == 3
    assert seen["_catchup"] is True
    cmd = _fleet_cmds(launch)[0]
    assert "--catchup" in cmd and "--sequential" in cmd
    body = r.json()
    assert set(body) == {"fleet", "run", "passes", "kick"}
    assert body["kick"] == {"started": True, "reason": None}
    assert body["run"]["passes"] == body["passes"]


def test_marker_written_before_launch(client, db, launch, monkeypatch):
    _make_batch(db)
    real = batch_api.catchup_run_endpoint

    def spy(body):
        launch["order"].append("marker")
        return real(body)

    monkeypatch.setattr(batch_api, "catchup_run_endpoint", spy)
    assert client.post("/api/admin/batch-catchup", json={}).status_code == 200
    assert launch["order"][:2] == ["marker", "fleet"]


def test_marker_ended_when_launch_fails(client, db, launch):
    _make_batch(db)
    launch["run_rc"] = 1
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 500
    assert ingest_batches.live_catchup_run(db) is None
    row = db.conn.execute(
        "SELECT end_reason FROM batch_catchup_runs").fetchone()
    assert row["end_reason"] == "launch failed"
    assert launch["kick"] == []


def test_marker_kept_when_launch_times_out(client, db, launch, monkeypatch):
    """A 504 means the fleet may still come up: ending the marker would let
    a second click relaunch and kill it."""
    _make_batch(db)

    def slow(cmd, **kw):
        if "--alive" in cmd:
            return _R(returncode=1)
        raise admin.subprocess.TimeoutExpired(cmd, 180)

    monkeypatch.setattr(admin.subprocess, "run", slow)
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 504
    live = ingest_batches.live_catchup_run(db)
    assert live is not None and live["ended_at"] is None
    assert launch["kick"] == []


def test_double_click_launches_once(client, db, launch, monkeypatch):
    _make_batch(db)
    calls = []
    real = admin.admin_workers_start

    def spy(req, *, _catchup=False):
        calls.append(req)
        return real(req, _catchup=_catchup)

    monkeypatch.setattr(admin, "admin_workers_start", spy)
    assert client.post("/api/admin/batch-catchup", json={}).status_code == 200
    r2 = client.post("/api/admin/batch-catchup", json={})
    assert r2.status_code == 409
    assert len(calls) == 1


def test_passes_from_status_record(client, db, launch):
    _make_batch(db)
    ingest_batches.write_catchup_status(db, {"passes_needed": ["clip", "faces"]})
    r = client.post("/api/admin/batch-catchup", json={"count": 2})
    assert r.status_code == 200, r.text
    assert r.json()["passes"] == ["clip", "faces"]
    cmd = _fleet_cmds(launch)[0]
    assert _passes_of(cmd) == ["clip", "faces"]
    assert cmd[cmd.index("-n") + 1] == "2"


def test_passes_default_to_all_when_no_status(client, db, launch):
    _make_batch(db)
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 200, r.text
    assert r.json()["passes"] == list(batch_state.WORKER_PASSES)
    assert _passes_of(_fleet_cmds(launch)[0]) == list(batch_state.WORKER_PASSES)


def test_empty_passes_kicks_only(client, db, launch):
    _make_batch(db)
    ingest_batches.write_catchup_status(db, {"passes_needed": []})
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["fleet"] is None and body["run"] is None and body["passes"] == []
    assert _fleet_cmds(launch) == []
    assert launch["kick"] == [True]
    assert ingest_batches.live_catchup_run(db) is None


def test_nothing_to_catch_up_400(client, db, launch):
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 400
    assert r.json()["detail"] == "nothing to catch up"
    assert launch["run"] == [] and launch["kick"] == []


def test_refuses_when_run_live_409(client, db, launch):
    _make_batch(db)
    ingest_batches.start_catchup_run(db, ["clip"], "elsewhere")
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 409
    assert launch["run"] == [] and launch["kick"] == []


def test_refuses_when_ui_fleet_alive_409(client, db, launch):
    _make_batch(db)
    launch["alive"] = True
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 409
    assert r.json()["detail"] == "a worker fleet is already running on this machine"
    assert launch["run"] == []
    assert ingest_batches.live_catchup_run(db) is None


def test_stale_fleet_job_rows_do_not_block(client, db, launch):
    batch_id = _make_batch(db)
    ingest_batches.open_job(db, batch_id, "clip", "fleet")
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 200, r.text
    assert len(_fleet_cmds(launch)) == 1


def test_script_missing_400(client, db, launch, monkeypatch):
    _make_batch(db)
    monkeypatch.setattr(admin, "_run_workers_script",
                        lambda: "/nonexistent/run-workers.sh")
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 400
    assert "run-workers.sh not found" in r.json()["detail"]
    assert "Launch it from the machine with the GPU" in r.json()["detail"]


# -------------------------------------------------------------------------
# NAS kick
# -------------------------------------------------------------------------

def test_kick_docker_and_native_commands(client, monkeypatch):
    from photosearch import web
    runs, popens = [], []
    monkeypatch.setattr(admin.subprocess, "run",
                        lambda cmd, **kw: (runs.append((cmd, kw)), _R())[1])
    monkeypatch.setattr(admin.subprocess, "Popen",
                        lambda cmd, **kw: (popens.append((cmd, kw)), object())[1])

    monkeypatch.setattr(admin, "_deploy_mode", lambda: "docker")
    r = client.post("/api/admin/batch-catchup-kick")
    assert r.json() == {"started": True, "reason": None}
    cmd, kw = runs[0]
    assert cmd == ["docker", "compose", "-p", admin.COMPOSE_PROJECT,
                   "-f", admin.COMPOSE_FILE, "run", "-d", "--rm", "--no-deps",
                   admin.COMPOSE_SERVICE, "batch-catchup", "--apply"]
    assert kw["cwd"] == admin.REPO_DIR

    monkeypatch.setattr(admin, "_deploy_mode", lambda: "native")
    r = client.post("/api/admin/batch-catchup-kick")
    assert r.json() == {"started": True, "reason": None}
    import sys
    cmd, kw = popens[0]
    assert cmd == [sys.executable, "cli.py", "batch-catchup", "--apply",
                   "--db", web._db_path]
    assert kw["cwd"] == admin._native_repo_dir()
    assert kw["start_new_session"] is True


def test_kick_failure_is_reported_not_raised(client, monkeypatch):
    monkeypatch.setattr(admin, "_deploy_mode", lambda: "docker")
    monkeypatch.setattr(admin.subprocess, "run",
                        lambda cmd, **kw: _R(returncode=1, stderr="no such service"))
    r = client.post("/api/admin/batch-catchup-kick")
    assert r.status_code == 200
    assert r.json()["started"] is False
    assert "no such service" in r.json()["reason"]

    def boom(cmd, **kw):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(admin.subprocess, "run", boom)
    r = client.post("/api/admin/batch-catchup-kick")
    assert r.status_code == 200
    assert r.json()["started"] is False and "docker" in r.json()["reason"]

    monkeypatch.setattr(admin, "_deploy_mode", lambda: "native")
    monkeypatch.setattr(admin.subprocess, "Popen", boom)
    r = client.post("/api/admin/batch-catchup-kick")
    assert r.json()["started"] is False


# -------------------------------------------------------------------------
# Guards on the other launchers
# -------------------------------------------------------------------------

def test_per_batch_launch_refused_during_catchup(client, db, launch):
    batch_id = _make_batch(db)
    ingest_batches.start_catchup_run(db, ["clip"], "desktop")
    r = client.post("/api/admin/batch-launch-fleet", json={"batch_id": batch_id})
    assert r.status_code == 409
    assert r.json()["detail"] == (
        "a catch-up fleet is running — it already covers this batch")
    assert launch["run"] == []

    # A stale marker (old heartbeat, no live claims) does not refuse.
    db.conn.execute("UPDATE batch_catchup_runs SET heartbeat_at = "
                    "datetime('now', '-2 hours')")
    db.conn.commit()
    r = client.post("/api/admin/batch-launch-fleet", json={"batch_id": batch_id})
    assert r.status_code == 200, r.text


def test_workers_start_refused_during_catchup(client, db, launch):
    ingest_batches.start_catchup_run(db, ["clip"], "desktop")
    r = client.post("/api/admin/workers/start", json={"passes": ["clip"]})
    assert r.status_code == 409
    assert r.json()["detail"] == "a catch-up fleet is running — stop it first"
    assert launch["run"] == []


def test_workers_start_internal_flag_not_exposed_over_http(client, db, launch):
    ingest_batches.start_catchup_run(db, ["clip"], "desktop")
    r = client.post("/api/admin/workers/start?_catchup=true",
                    json={"passes": ["clip"]})
    assert r.status_code == 409


def test_workers_start_empty_people_filter_400(client, db, launch):
    """`{"people": []}` used to launch over the whole library."""
    r = client.post("/api/admin/workers/start",
                    json={"passes": ["clip"], "filters": {"people": []}})
    assert r.status_code == 400
    assert r.json()["detail"] == ("filters given but none map to a worker flag — "
                                  "refusing an unscoped fleet")
    assert launch["run"] == []


def test_workers_stop_ends_marker(client, db, launch):
    ingest_batches.start_catchup_run(db, ["clip"], "desktop")
    r = client.post("/api/admin/workers/stop")
    assert r.status_code == 200 and r.json()["ok"] is True
    assert ingest_batches.live_catchup_run(db) is None
    row = db.conn.execute("SELECT end_reason FROM batch_catchup_runs").fetchone()
    assert row["end_reason"] == "stopped"


def test_workers_stop_survives_marker_end_failure(client, db, launch, monkeypatch):
    def boom(body):
        raise HTTPException(502, "NAS down")

    monkeypatch.setattr(batch_api, "catchup_end_endpoint", boom)
    r = client.post("/api/admin/workers/stop")
    assert r.status_code == 200 and r.json()["ok"] is True


# -------------------------------------------------------------------------
# Replica mode
# -------------------------------------------------------------------------

def test_replica_mode_proxies(client, db, launch, monkeypatch):
    monkeypatch.setenv("PHOTOSEARCH_NAS_URL", "http://nas.example")
    monkeypatch.setattr(admin, "_kick_catchup_advance", launch["real_kick"])
    calls = []
    run = {"run_id": "r1", "passes": ["clip"]}

    def fake(method, path, *, params=None, json_body=None):
        calls.append((method, path, json_body))
        if path == "/api/batches/catchup":
            return {"candidates": 2, "status": {"passes_needed": ["clip"]},
                    "run": None, "list_limit": 50}
        if path == "/api/batches/catchup/run":
            return {"run": run}
        if path == "/api/batches/catchup/end":
            return {"run": None}
        if path == "/api/admin/batch-catchup-kick":
            return {"started": True, "reason": None}
        raise AssertionError(path)

    monkeypatch.setattr(batch_api, "_proxy", fake)
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["run"] == run and body["kick"] == {"started": True, "reason": None}
    paths = [c[1] for c in calls]
    assert paths == ["/api/batches/catchup", "/api/batches/catchup/run",
                     "/api/admin/batch-catchup-kick"]
    assert calls[1][2]["passes"] == ["clip"] and calls[1][2]["launched_from"]
    # the fleet launches HERE, against the NAS
    cmd = _fleet_cmds(launch)[0]
    assert cmd[cmd.index("-s") + 1] == "http://nas.example"
    assert ingest_batches.live_catchup_run(db) is None   # nothing written locally

    calls.clear()
    assert client.post("/api/admin/workers/stop").status_code == 200
    assert ("POST", "/api/batches/catchup/end", {"reason": "stopped"}) in calls

    calls.clear()
    r = client.post("/api/admin/batch-catchup-kick")
    assert r.json() == {"started": True, "reason": None}
    assert calls == [("POST", "/api/admin/batch-catchup-kick", None)]
    assert launch["popen"] == []


def test_replica_kick_failure_reported(client, monkeypatch):
    monkeypatch.setenv("PHOTOSEARCH_NAS_URL", "http://nas.example")

    def fake(method, path, *, params=None, json_body=None):
        raise HTTPException(502, "could not reach the authoritative server")

    monkeypatch.setattr(batch_api, "_proxy", fake)
    r = client.post("/api/admin/batch-catchup-kick")
    assert r.status_code == 200
    assert r.json()["started"] is False
    assert "could not reach" in r.json()["reason"]


# -------------------------------------------------------------------------
# _ui_fleet_alive
# -------------------------------------------------------------------------

def test_ui_fleet_alive_reads_exit_code(monkeypatch):
    cmds = []
    rc = {"v": 0}
    monkeypatch.setattr(admin.subprocess, "run",
                        lambda cmd, **kw: (cmds.append(cmd), _R(returncode=rc["v"]))[1])
    assert admin._ui_fleet_alive() is True
    assert cmds[0][0] == "bash"
    assert cmds[0][-4:] == ["--native", "--name", "ui", "--alive"]
    rc["v"] = 1
    assert admin._ui_fleet_alive() is False
    monkeypatch.setattr(admin, "_run_workers_script", lambda: "/nonexistent/run-workers.sh")
    assert admin._ui_fleet_alive() is False


# -------------------------------------------------------------------------
# request_intent
# -------------------------------------------------------------------------

def test_request_intent_rules():
    from photosearch.request_intent import infer_intent
    assert infer_intent("POST", "/api/admin/batch-catchup", "") == (
        "Launch a catch-up fleet over every unfinished batch")
    assert infer_intent("POST", "/api/admin/batch-catchup-kick", "") == (
        "Run the catch-up advance on the NAS now")


# -------------------------------------------------------------------------
# Final-review fixes
# -------------------------------------------------------------------------

def test_stale_status_launches_all_passes(client, db, launch):
    """A batch ingested after the last check: its passes are not in
    passes_needed yet, so the click launches every worker pass."""
    _make_batch(db)
    ingest_batches.write_catchup_status(db, {"passes_needed": []})
    db.conn.execute("UPDATE batch_catchup_status SET checked_at = "
                    "datetime('now', '-60 seconds')")
    db.conn.commit()
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 200, r.text
    assert r.json()["passes"] == list(batch_state.WORKER_PASSES)
    assert _passes_of(_fleet_cmds(launch)[0]) == list(batch_state.WORKER_PASSES)


def test_partial_status_launches_all_passes(client, db, launch):
    _make_batch(db)
    ingest_batches.write_catchup_status(db, {"passes_needed": ["clip"], "partial": True})
    db.conn.execute("UPDATE batch_catchup_status SET checked_at = "
                    "datetime('now', '+5 seconds')")
    db.conn.commit()
    r = client.post("/api/admin/batch-catchup", json={})
    assert r.status_code == 200, r.text
    assert r.json()["passes"] == list(batch_state.WORKER_PASSES)


def test_per_batch_launch_refused_while_ui_fleet_alive(client, db, launch):
    batch_id = _make_batch(db)
    launch["alive"] = True
    r = client.post("/api/admin/batch-launch-fleet", json={"batch_id": batch_id})
    assert r.status_code == 409
    assert r.json()["detail"] == "a worker fleet is already running on this machine"
    assert _fleet_cmds(launch) == []
