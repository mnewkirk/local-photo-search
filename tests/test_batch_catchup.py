"""Tests for photosearch/batch_catchup.py — the looping advance the 30-minute
NAS cron runs (`batch-catchup --apply`).

What is pinned here is what would quietly do the wrong work: a dry run that
writes, a second concurrent run, stacking reached any other way than through
`advance_nas_steps`, a failing batch that stops the loop or retries forever,
and a heartbeat that an early return skips.

The shared `db` fixture is pre-seeded under `2026/`, so batches here live
under `2090/`.
"""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from photosearch import batch_catchup, batch_state, ingest, ingest_batches, sharpness_backfill
from photosearch.batch_catchup import open_readonly
from photosearch.db import set_photo_filepath

DIRS = ["2090/2090-03-01_A", "2090/2090-03-02_B", "2090/2090-03-03_C"]


@pytest.fixture(autouse=True)
def _no_renice(monkeypatch):
    """`lower_priority` renices the calling process — never the test runner."""
    monkeypatch.setattr(sharpness_backfill, "lower_priority", lambda: {})


@pytest.fixture(autouse=True)
def _no_sweep(monkeypatch):
    monkeypatch.setattr(ingest, "sweep_lock_held", lambda db_path: False)


@pytest.fixture(autouse=True)
def _no_nas_url(monkeypatch):
    monkeypatch.delenv("PHOTOSEARCH_NAS_URL", raising=False)


def _make_batch(db, directory, count=2):
    ids = [db.add_photo(filepath=f"{directory}/img{i:03d}.jpg",
                        filename=f"img{i:03d}.jpg",
                        date_taken="2090-03-01T10:00:00")
           for i in range(count)]
    return ingest_batches.register_batch(db, directory), ids


def _grow(db, directory, n=0):
    db.add_photo(filepath=f"{directory}/late{n:03d}.jpg", filename=f"late{n:03d}.jpg",
                 date_taken="2090-03-01T11:00:00")
    ingest_batches.register_batch(db, directory)


def _finish_faces(db, ids):
    for pid in ids:
        db.add_face(pid, (10, 60, 60, 10), [0.0] * 512)
    db.conn.commit()


def _fake_runners(calls, fail_on=None, after=None):
    def make(step):
        def run(db, ctx):
            calls.append((ctx["batch_id"], step))
            if after:
                after(ctx["batch_id"], step)
            if fail_on is not None and fail_on(ctx["batch_id"], step):
                raise RuntimeError(f"{step} exploded")
            return {"step": step}
        return run
    return {s: make(s) for s in batch_state.NAS_STEPS}


def _ready_state(db, batch_id):
    batch = ingest_batches.get_batch(db, batch_id)
    return {"batch": batch, "sweep": None, "ready": True, "next_action": None,
            "steps": [{"step": s, "state": "completed"} for s in batch_state.STEP_ORDER]}


def _patch_state(overrides, counter=None):
    """Patch the batch_state batch_catchup calls: `overrides[id](db, id)`
    replaces the real one for those ids; `counter[id]` counts calls."""
    real = batch_state.batch_state

    def fake(db, batch_id):
        if counter is not None:
            counter[batch_id] = counter.get(batch_id, 0) + 1
        if batch_id in overrides:
            return overrides[batch_id](db, batch_id)
        return real(db, batch_id)
    return patch.object(batch_catchup.batch_state, "batch_state", fake)


def _run(db, apply=True, **kw):
    return batch_catchup.run_catchup(db, db_path=db.db_path, apply=apply, **kw)


def _claim(db, photo_ids):
    db.conn.execute(
        "INSERT INTO worker_claims (batch_id, worker_id, pass_type, photo_ids, expires_at) "
        "VALUES ('b', 'w', 'clip', ?, datetime('now', '+1 hour'))",
        (json.dumps(photo_ids),))
    db.conn.commit()


def _age_heartbeat(db, run_id, seconds=2701):
    db.conn.execute(
        "UPDATE batch_catchup_runs SET heartbeat_at = datetime('now', ?) WHERE run_id = ?",
        (f"-{seconds} seconds", run_id))
    db.conn.commit()


def _heartbeat(db, run_id):
    return db.conn.execute(
        "SELECT heartbeat_at FROM batch_catchup_runs WHERE run_id = ?",
        (run_id,)).fetchone()[0]


def _job_rows(db):
    return db.conn.execute("SELECT COUNT(*) FROM ingest_batch_jobs").fetchone()[0]


# =========================================================================


def test_dry_run_writes_nothing_and_takes_no_lock(db):
    _make_batch(db, DIRS[0])
    calls = []
    ro = open_readonly(db.db_path)
    with batch_catchup.catchup_lock(db.db_path):
        res = batch_catchup.run_catchup(ro, db_path=db.db_path, apply=False,
                                        runners=_fake_runners(calls))
    assert res["skipped"] is None
    assert res["candidates"] == 1 and res["checked"] == 1
    assert calls == []
    assert res["advanced"] == 1          # dry run counts what WOULD run
    assert ingest_batches.read_catchup_status(db) is None
    assert _job_rows(db) == 0
    with pytest.raises(sqlite3.OperationalError):
        ro.conn.execute("INSERT INTO batch_catchup_status (id, checked_at, body) "
                        "VALUES (1, 'x', '{}')")


def test_advances_every_unsettled_batch(db):
    b1, ids1 = _make_batch(db, DIRS[0])
    b2, ids2 = _make_batch(db, DIRS[1])
    _finish_faces(db, ids1)
    assert batch_state.batch_state(db, b1)["next_action"] == "launch_fleet"
    calls = []
    res = _run(db, runners=_fake_runners(calls))
    ran = {(b, s) for b, s in calls}
    assert (b1, "stacking") in ran and (b1, "match_faces") in ran
    assert (b2, "stacking") in ran and (b2, "match_faces") not in ran
    assert res["advanced"] == 2 and res["needs_fleet"] == 2
    status = ingest_batches.read_catchup_status(db)
    assert status["advanced"] == 2 and status["checked_at"]


def test_ready_batch_not_advanced(db):
    b1, _ = _make_batch(db, DIRS[0])
    calls = []
    with _patch_state({b1: _ready_state}):
        res = _run(db, runners=_fake_runners(calls))
    assert calls == []
    assert res["ready"] == 1 and res["advanced"] == 0
    assert str(b1) in res["settled"]


def test_continues_past_a_failing_batch(db):
    b1, _ = _make_batch(db, DIRS[0])
    b2, _ = _make_batch(db, DIRS[1])
    calls = []
    res = _run(db, runners=_fake_runners(calls, fail_on=lambda b, s: b == b1))
    assert (b2, "stacking") in calls
    assert res["errors"] == 1 and res["advanced"] == 1
    [eb] = res["error_batches"]
    assert eb["batch_id"] == b1 and eb["directory"] == DIRS[0]
    assert "exploded" in eb["error"] and eb["consecutive"] == 1
    assert res["failures"] == {str(b1): {"count": 1, "photo_count": 2}}


def test_raising_advance_is_an_error_not_a_crash(db):
    b1, _ = _make_batch(db, DIRS[0])
    b2, _ = _make_batch(db, DIRS[1])
    real = batch_catchup.batch_advance.advance_nas_steps

    def adv(db_, batch_id, **kw):
        if batch_id == b1:
            raise RuntimeError("boom")
        return real(db_, batch_id, **kw)
    calls = []
    with patch.object(batch_catchup.batch_advance, "advance_nas_steps", adv):
        res = _run(db, runners=_fake_runners(calls))
    assert res["errors"] == 1 and (b2, "stacking") in calls


def test_failure_cap(db):
    b1, _ = _make_batch(db, DIRS[0])
    calls = []
    runners = _fake_runners(calls, fail_on=lambda b, s: True)
    for n in range(1, 4):
        res = _run(db, runners=runners)
        assert res["errors"] == 1
        assert res["failures"][str(b1)]["count"] == n
    assert len(calls) == 3
    res = _run(db, runners=runners)
    assert res["failed_out"] == 1 and res["errors"] == 0
    assert len(calls) == 3
    _grow(db, DIRS[0])
    res = _run(db, runners=runners)
    assert len(calls) == 4
    assert res["failed_out"] == 0 and res["failures"][str(b1)]["count"] == 1


def test_success_clears_failures(db):
    b1, _ = _make_batch(db, DIRS[0])
    fail = {"on": True}
    calls = []
    runners = _fake_runners(calls, fail_on=lambda b, s: fail["on"])
    _run(db, runners=runners)
    fail["on"] = False
    res = _run(db, runners=runners)
    assert res["failures"] == {} and res["errors"] == 0


def test_settled_batch_skipped_until_changed(db):
    b1, _ = _make_batch(db, DIRS[0])
    counter = {}
    with _patch_state({b1: _ready_state}, counter):
        _run(db)
        assert counter[b1] == 1
        res = _run(db)
        assert res["settled_skipped"] == 1 and counter[b1] == 1
        # a skipped settled batch is still a ready one (the card's "N of M ready")
        assert res["ready"] == 1
        # register_batch growth -> rechecked
        _grow(db, DIRS[0])
        res = _run(db)
        assert res["settled_skipped"] == 0 and counter[b1] == 2
        _run(db)
        assert counter[b1] == 2
        # checked_at older than CATCHUP_FULL_RECHECK_SECONDS -> rechecked
        later = (datetime.now(timezone.utc).replace(tzinfo=None)
                 + timedelta(seconds=ingest_batches.CATCHUP_FULL_RECHECK_SECONDS + 60))
        _run(db, now=later)
        assert counter[b1] == 3
        _run(db)
        assert counter[b1] == 3
        # a live marker -> rechecked
        ingest_batches.start_catchup_run(db, ["clip"], "test")
        _run(db)
        assert counter[b1] == 4


def test_passes_needed_is_union_in_order(db):
    b1, _ = _make_batch(db, DIRS[0])
    b2, _ = _make_batch(db, DIRS[1])

    def state_with(*needs):
        def f(db_, batch_id):
            st = _ready_state(db_, batch_id)
            st["ready"], st["next_action"] = False, "launch_fleet"
            for row in st["steps"]:
                if row["step"] in needs:
                    row["state"] = "needs_queue"
            return st
        return f
    calls = []
    with _patch_state({b1: state_with("keywords"), b2: state_with("clip", "keywords")}):
        res = _run(db, runners=_fake_runners(calls))
    assert res["passes_needed"] == ["clip", "keywords"]
    assert res["needs_fleet"] == 2


def test_refuses_while_sweep_lock_held(db, monkeypatch):
    _make_batch(db, DIRS[0])
    monkeypatch.setattr(ingest, "sweep_lock_held", lambda p: True)
    calls = []
    res = _run(db, runners=_fake_runners(calls))
    assert res["skipped"] == "ingest sweep running"
    assert calls == [] and ingest_batches.read_catchup_status(db) is None


def test_yields_mid_loop(db, monkeypatch):
    b1, _ = _make_batch(db, DIRS[0])
    _make_batch(db, DIRS[1])
    held = {"v": False}
    monkeypatch.setattr(ingest, "sweep_lock_held", lambda p: held["v"])
    calls = []

    def after(b, s):
        held["v"] = True
    res = _run(db, runners=_fake_runners(calls, after=after))
    assert res["skipped"] == "yielded to ingest"
    assert {b for b, _ in calls} == {b1}
    status = ingest_batches.read_catchup_status(db)
    assert status["checked"] == 1 and status["advanced"] == 1


def test_second_concurrent_apply_is_skipped(db):
    _make_batch(db, DIRS[0])
    calls = []
    with batch_catchup.catchup_lock(db.db_path):
        res = _run(db, runners=_fake_runners(calls))
    assert res["skipped"] == "another batch-catchup is running"
    assert calls == []


def test_lock_is_released_after_a_run(db):
    _make_batch(db, DIRS[0])
    _run(db, runners=_fake_runners([]))
    with batch_catchup.catchup_lock(db.db_path):
        pass
    assert batch_catchup.catchup_lock_path(db.db_path).name == ".batch-catchup.lock"


def test_heartbeat_happens_before_sweep_skip(db, monkeypatch):
    _, ids = _make_batch(db, DIRS[0])
    run = ingest_batches.start_catchup_run(db, ["clip"], "test")
    _age_heartbeat(db, run["run_id"])
    before = _heartbeat(db, run["run_id"])
    _claim(db, ids[:1])
    monkeypatch.setattr(ingest, "sweep_lock_held", lambda p: True)
    res = _run(db)
    assert res["skipped"] == "ingest sweep running"
    assert _heartbeat(db, run["run_id"]) > before


def test_heartbeat_happens_before_lock_skip(db):
    _, ids = _make_batch(db, DIRS[0])
    run = ingest_batches.start_catchup_run(db, ["clip"], "test")
    _age_heartbeat(db, run["run_id"])
    before = _heartbeat(db, run["run_id"])
    _claim(db, ids[:1])
    with batch_catchup.catchup_lock(db.db_path):
        res = _run(db)
    assert res["skipped"] == "another batch-catchup is running"
    assert _heartbeat(db, run["run_id"]) > before


def test_ends_run_when_drained(db):
    b1, _ = _make_batch(db, DIRS[0])
    run = ingest_batches.start_catchup_run(db, ["clip"], "test")
    with _patch_state({b1: _ready_state}):
        res = _run(db)
    assert res["passes_needed"] == []
    row = db.conn.execute("SELECT ended_at, end_reason FROM batch_catchup_runs "
                          "WHERE run_id = ?", (run["run_id"],)).fetchone()
    assert row["ended_at"] and row["end_reason"] == "drained"


def test_not_drained_while_passes_needed(db):
    _make_batch(db, DIRS[0])
    run = ingest_batches.start_catchup_run(db, ["clip"], "test")
    res = _run(db, runners=_fake_runners([]))
    assert res["passes_needed"]
    assert ingest_batches.live_catchup_run(db)["run_id"] == run["run_id"]


def test_not_drained_when_yielded(db, monkeypatch):
    b1, _ = _make_batch(db, DIRS[0])
    b2, _ = _make_batch(db, DIRS[1])
    ingest_batches.start_catchup_run(db, ["clip"], "test")
    probes = {"n": 0}

    def probe(p):
        probes["n"] += 1
        return probes["n"] > 2      # entry probe + first batch, then yield
    monkeypatch.setattr(ingest, "sweep_lock_held", probe)
    with _patch_state({b1: _ready_state, b2: _ready_state}):
        res = _run(db)
    assert res["skipped"] == "yielded to ingest"
    assert ingest_batches.live_catchup_run(db) is not None


def test_never_unscoped_stacking(db):
    _make_batch(db, DIRS[0])
    b2, ids2 = _make_batch(db, DIRS[1])
    # empty b2 out: its photos move to another folder
    for pid in ids2:
        set_photo_filepath(db.conn, pid, f"2090/2090-04-01_moved/{pid}.jpg")
    db.conn.commit()
    seen = []

    def fake_run_stacking(db_, **kw):
        seen.append(kw)
        return []
    from photosearch import stacking
    with patch.object(stacking, "run_stacking", fake_run_stacking):
        _run(db)
    assert seen, "stacking should have run for the non-empty batch"
    for kw in seen:
        assert kw.get("photo_ids")
        assert not kw.get("clear") and kw.get("directory") is None


# =========================================================================
# CLI
# =========================================================================

def _cli():
    from cli import cli
    return cli


def test_batch_advance_respects_catchup_lock(db):
    b1, _ = _make_batch(db, DIRS[0])
    runner = CliRunner()
    with batch_catchup.catchup_lock(db.db_path):
        res = runner.invoke(_cli(), ["batch-advance", "--db", db.db_path,
                                     "--batch", str(b1), "--apply"])
        assert res.exit_code != 0
        assert "a catch-up advance is running" in res.output
        dry = runner.invoke(_cli(), ["batch-advance", "--db", db.db_path,
                                     "--batch", str(b1)])
        assert dry.exit_code == 0, dry.output
    assert _job_rows(db) == 0


def test_cli_output(db):
    _make_batch(db, DIRS[0])
    res = CliRunner().invoke(_cli(), ["batch-catchup", "--db", db.db_path])
    assert res.exit_code == 0, res.output
    assert any(line.startswith("Catch-up dry run:") for line in res.output.splitlines())
    assert "would run: stacking" in res.output
    assert ingest_batches.read_catchup_status(db) is None


def test_cli_apply_and_skipped(db, monkeypatch):
    _make_batch(db, DIRS[0])
    monkeypatch.setattr(ingest, "sweep_lock_held", lambda p: True)
    res = CliRunner().invoke(_cli(), ["batch-catchup", "--db", db.db_path, "--apply"])
    assert res.exit_code == 0, res.output
    assert "Catch-up skipped: ingest sweep running" in res.output


def test_not_drained_while_a_batch_is_failed_out(db):
    b1, _ = _make_batch(db, DIRS[0])
    b2, _ = _make_batch(db, DIRS[1])
    runners = _fake_runners([], fail_on=lambda b, s: b == b2)
    with _patch_state({b1: _ready_state}):
        for _ in range(ingest_batches.CATCHUP_MAX_FAILURES):
            _run(db, runners=runners)
        run = ingest_batches.start_catchup_run(db, ["clip"], "test")
        real = batch_catchup.batch_state.fleet_launch_passes
        with patch.object(batch_catchup.batch_state, "fleet_launch_passes",
                          lambda st: [] if st["batch"]["id"] == b1 else real(st)):
            res = _run(db, runners=runners)
    assert res["failed_out"] == 1 and res["passes_needed"] == []
    assert ingest_batches.live_catchup_run(db)["run_id"] == run["run_id"]


def test_heartbeats_between_batches(db):
    _, ids = _make_batch(db, DIRS[0])
    _make_batch(db, DIRS[1])
    run = ingest_batches.start_catchup_run(db, ["clip"], "test")
    _claim(db, ids[:1])
    beats = []
    real = ingest_batches.heartbeat_catchup_run

    def counting(db_, run_id):
        beats.append(run_id)
        real(db_, run_id)
    with patch.object(batch_catchup.ingest_batches, "heartbeat_catchup_run", counting):
        _run(db, runners=_fake_runners([]))
    assert beats == [run["run_id"]] * 3      # pre-loop + one per batch


def test_get_catchup_run(db):
    assert ingest_batches.get_catchup_run(db, "nope") is None
    run = ingest_batches.start_catchup_run(db, ["clip"], "test")
    ingest_batches.end_catchup_run(db, run["run_id"], "drained")
    got = ingest_batches.get_catchup_run(db, run["run_id"])
    assert got["end_reason"] == "drained" and got["passes"] == ["clip"]


def test_ready_counted_when_only_optional_step_runnable(db):
    """`rank_measure` is optional: `ready` is True while next_action still
    says advance_nas. That batch is ready and must be counted as such."""
    b1, _ = _make_batch(db, DIRS[0])

    def optional_only(db_, batch_id):
        st = _ready_state(db_, batch_id)
        st["next_action"] = "advance_nas"
        return st
    with _patch_state({b1: optional_only}):
        res = _run(db, runners=_fake_runners([]))
    assert res["ready"] == 1
    assert str(b1) not in res["settled"]     # something runnable: not settled


def test_stale_marker_revived_by_out_of_scope_claim_is_ended(db):
    """An old heartbeat kept "live" only by a claim OUTSIDE the catch-up
    scope is a dead run: the apply ends it as `stale`."""
    _make_batch(db, DIRS[0])
    other = db.add_photo(filepath="2091/2091-01-01_other/x.jpg", filename="x.jpg",
                         date_taken="2091-01-01T10:00:00")
    run = ingest_batches.start_catchup_run(db, ["clip"], "test")
    _age_heartbeat(db, run["run_id"])
    _claim(db, [other])
    assert ingest_batches.live_catchup_run(db) is not None   # revived
    res = _run(db, runners=_fake_runners([]))
    assert res["run"] is None
    got = ingest_batches.get_catchup_run(db, run["run_id"])
    assert got["ended_at"] and got["end_reason"] == "stale"


def test_stale_marker_with_in_scope_claim_is_kept(db):
    _, ids = _make_batch(db, DIRS[0])
    run = ingest_batches.start_catchup_run(db, ["clip"], "test")
    _age_heartbeat(db, run["run_id"])
    _claim(db, ids[:1])
    _run(db, runners=_fake_runners([]))
    assert ingest_batches.get_catchup_run(db, run["run_id"])["ended_at"] is None


def test_dry_run_never_ends_a_stale_marker(db):
    _make_batch(db, DIRS[0])
    other = db.add_photo(filepath="2091/2091-01-01_other/x.jpg", filename="x.jpg",
                         date_taken="2091-01-01T10:00:00")
    run = ingest_batches.start_catchup_run(db, ["clip"], "test")
    _age_heartbeat(db, run["run_id"])
    _claim(db, [other])
    _run(db, apply=False)
    assert ingest_batches.get_catchup_run(db, run["run_id"])["ended_at"] is None


def test_yield_marks_status_partial(db, monkeypatch):
    _make_batch(db, DIRS[0])
    _make_batch(db, DIRS[1])
    held = {"v": False}
    monkeypatch.setattr(ingest, "sweep_lock_held", lambda p: held["v"])

    def after(b, s):
        held["v"] = True
    _run(db, runners=_fake_runners([], after=after))
    assert ingest_batches.read_catchup_status(db)["partial"] is True
    held["v"] = False
    _run(db, runners=_fake_runners([]))
    assert ingest_batches.read_catchup_status(db)["partial"] is False


def test_summary_line_counts_unchanged(db):
    b1, _ = _make_batch(db, DIRS[0])
    with _patch_state({b1: _ready_state}):
        _run(db)
        res = _run(db)
    line = batch_catchup.summary_line(res, True)
    assert "1 unchanged" in line


# =========================================================================
# Aggregated step diagram (docs/superpowers/specs/2026-11-29-catchup-card-diagram-design.md)
# =========================================================================

def _state_with(spec):
    """A fake batch_state whose steps all read completed (done=eligible=2)
    except those in `spec`: {step: {state, done, eligible, failed, waiting_on}}."""
    def make(db, batch_id):
        batch = ingest_batches.get_batch(db, batch_id)
        steps = []
        for s in batch_state.STEP_ORDER:
            row = {"step": s, "kind": "worker" if s in batch_state.WORKER_PASSES else "nas",
                   "state": "completed", "total": 2, "eligible": 2, "done": 2,
                   "remaining": 0, "failed": 0, "waiting_on": None, "detail": None}
            row.update(spec.get(s, {}))
            steps.append(row)
        ready = all(r["state"] == "completed" for r in steps
                    if r["step"] != "ingest" and r["step"] not in batch_state.OPTIONAL_STEPS)
        return {"batch": batch, "sweep": None, "ready": ready,
                "next_action": None if ready else "advance_nas", "steps": steps}
    return make


def _no_advance():
    return patch.object(batch_catchup.batch_advance, "advance_nas_steps",
                        lambda db_, batch_id, **kw: {"ran": [], "steps": [], "error": None})


def _step(res, name):
    return next(s for s in res["steps"] if s["step"] == name)


def test_steps_sum_worker_counts_and_count_nas_batches(db):
    b1, _ = _make_batch(db, DIRS[0])
    b2, _ = _make_batch(db, DIRS[1])
    b3, _ = _make_batch(db, DIRS[2])
    overrides = {
        b1: _state_with({"describe": {"state": "running", "done": 1, "eligible": 2},
                         "stacking": {"state": "waiting", "waiting_on": "clip", "done": 0}}),
        b2: _state_with({"describe": {"state": "needs_queue", "done": 0, "eligible": 2, "failed": 1},
                         "stacking": {"state": "waiting", "waiting_on": "clip", "done": 0}}),
        b3: _state_with({"stacking": {"state": "waiting", "waiting_on": "faces", "done": 0}}),
    }
    with _patch_state(overrides), _no_advance():
        res = _run(db)
    names = [s["step"] for s in res["steps"]]
    assert names == [s for s in batch_state.STEP_ORDER if s != "ingest"]

    d = _step(res, "describe")
    assert d["kind"] == "worker"
    assert (d["done"], d["eligible"], d["failed"]) == (3, 6, 1)
    assert d["state"] == "running"          # running beats needs_queue
    assert d["batches"] == {"running": 1, "needs_queue": 1, "completed": 1}
    assert d["batches_total"] == 3
    assert "unit" not in d

    st = _step(res, "stacking")
    assert st["kind"] == "nas" and st["unit"] == "batches"
    assert (st["done"], st["eligible"]) == (0, 3)
    assert st["state"] == "waiting" and st["waiting_on"] == "clip"   # most common
    assert st["batches"] == {"waiting": 3}

    m = _step(res, "match_faces")
    assert m["state"] == "completed" and (m["done"], m["eligible"]) == (3, 3)
    assert m["waiting_on"] is None
    c = _step(res, "clip")
    assert c["state"] == "completed" and (c["done"], c["eligible"]) == (6, 6)
    # the settled entry is not written for the unready batches
    assert str(b1) not in res["settled"]


def test_step_state_precedence(db):
    b1, _ = _make_batch(db, DIRS[0])
    b2, _ = _make_batch(db, DIRS[1])

    def agg(s1, s2):
        with _patch_state({b1: _state_with({"faces": {"state": s1}}),
                           b2: _state_with({"faces": {"state": s2}})}), _no_advance():
            return _step(_run(db), "faces")["state"]
    # blocked outranks waiting, as in a single batch: a failure is never
    # buried behind a dependency that may itself never finish.
    assert agg("blocked", "waiting") == "blocked"
    assert agg("blocked", "needs_queue") == "needs_queue"
    assert agg("waiting", "needs_queue") == "needs_queue"
    assert agg("needs_queue", "queued") == "queued"
    assert agg("queued", "running") == "running"
    assert agg("blocked", "completed") == "blocked"
    assert agg("completed", "completed") == "completed"


def test_settled_batch_stores_compact_steps_and_skip_adds_them(db):
    b1, _ = _make_batch(db, DIRS[0])
    b2, _ = _make_batch(db, DIRS[1])
    with _patch_state({b1: _state_with({"faces": {"done": 5, "eligible": 7, "failed": 0}}),
                       b2: _state_with({"stacking": {"state": "blocked", "done": 0}})}), \
            _no_advance():
        first = _run(db)
        assert first["settled"][str(b1)]["steps"]["faces"] == [5, 7, 0]
        assert "ingest" not in first["settled"][str(b1)]["steps"]
        res = _run(db)
    assert res["settled_skipped"] == 1
    f = _step(res, "faces")
    assert (f["done"], f["eligible"]) == (7, 9)        # 5 (stored) + 2 (b2)
    assert f["batches"]["completed"] == 2
    st = _step(res, "stacking")
    assert st["state"] == "blocked" and (st["done"], st["eligible"]) == (1, 2)
    assert st["failed"] == 1


def test_legacy_settled_entry_without_steps_counts_completed_zero(db):
    b1, _ = _make_batch(db, DIRS[0])
    b2, _ = _make_batch(db, DIRS[1])
    with _patch_state({b1: _ready_state}):
        _run(db)
    status = ingest_batches.read_catchup_status(db)
    status["settled"][str(b1)].pop("steps", None)   # as 001812f wrote it
    ingest_batches.write_catchup_status(db, {k: v for k, v in status.items()
                                             if k != "checked_at"})
    with _patch_state({b2: _state_with({"clip": {"state": "running", "done": 1}})}), \
            _no_advance():
        res = _run(db)
    assert res["settled_skipped"] == 1
    c = _step(res, "clip")
    assert (c["done"], c["eligible"]) == (1, 2)       # the legacy entry adds zeros
    assert c["batches"] == {"completed": 1, "running": 1} and c["batches_total"] == 2
    assert _step(res, "stacking")["done"] == 2        # ...but counts as completed


def test_blocked_batches_list_directories_and_steps(db):
    b1, _ = _make_batch(db, DIRS[0])
    b2, _ = _make_batch(db, DIRS[1])
    with _patch_state({b1: _state_with({"describe": {"state": "blocked", "failed": 2},
                                        "stacking": {"state": "blocked"}}),
                       b2: _state_with({"clip": {"state": "running"}})}), _no_advance():
        res = _run(db)
    assert res["blocked_batches"] == [
        {"batch_id": b1, "directory": DIRS[0], "steps": ["describe", "stacking"]}]
    status = ingest_batches.read_catchup_status(db)
    assert status["blocked_batches"] == res["blocked_batches"]
    assert len(status["steps"]) == len(batch_state.STEP_ORDER) - 1


def test_no_candidates_no_steps(db):
    res = _run(db)
    assert res["steps"] == [] and res["blocked_batches"] == []
