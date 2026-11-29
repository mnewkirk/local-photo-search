"""Schema v44 catch-up store: the run marker, the status row and the
candidate/claim reads in photosearch/ingest_batches.py."""

import json
import threading

import pytest

from photosearch.db import SCHEMA_VERSION, PhotoDB
from photosearch.ingest_batches import (
    CatchupRunning,
    any_live_claims,
    catchup_candidates,
    catchup_photo_ids,
    dismiss_batch,
    end_catchup_run,
    end_live_catchup_run,
    heartbeat_catchup_run,
    live_catchup_run,
    mark_ready,
    read_catchup_status,
    register_batch,
    start_catchup_run,
    write_catchup_status,
)

DIRS = ["2026/2026-11-01_phone-x", "2026/2026-11-02_phone-x", "2026/2026-11-03_phone-x"]


@pytest.fixture
def store(tmp_db_path):
    db = PhotoDB(tmp_db_path)
    db.set_photo_root("/photos")
    batches, photos = [], []
    for d in DIRS:
        pid = db.add_photo(filepath=f"{d}/a.jpg", filename="a.jpg",
                           date_taken="2026-11-01T10:00:00")
        photos.append(pid)
        batches.append(register_batch(db, d))
    db.conn.commit()
    return db, batches, photos


def _claim(db, photo_ids, expires="+1 hour", batch_id="b1"):
    db.conn.execute(
        "INSERT INTO worker_claims (batch_id, worker_id, pass_type, photo_ids, expires_at) "
        "VALUES (?, 'w', 'clip', ?, datetime('now', ?))",
        (batch_id, json.dumps(photo_ids), expires),
    )
    db.conn.commit()


def _age_heartbeat(db, run_id, seconds):
    db.conn.execute(
        "UPDATE batch_catchup_runs SET heartbeat_at = datetime('now', ?) WHERE run_id = ?",
        (f"-{seconds} seconds", run_id),
    )
    db.conn.commit()


def test_candidates_exclude_dismissed_and_reviewed(store):
    db, b, _ = store
    dismiss_batch(db, b[1])
    mark_ready(db, b[2])
    assert [c["id"] for c in catchup_candidates(db)] == [b[0]]


def test_catchup_photo_ids_follow_candidates(store):
    db, b, photos = store
    assert sorted(catchup_photo_ids(db)) == sorted(photos)
    new = db.add_photo(filepath="2026/2026-11-04_phone-x/a.jpg", filename="a.jpg",
                       date_taken="2026-11-04T10:00:00")
    register_batch(db, "2026/2026-11-04_phone-x")
    assert new in catchup_photo_ids(db)


def test_catchup_photo_ids_uses_folder_index(store):
    db, _, _ = store
    plan = db.conn.execute(
        "EXPLAIN QUERY PLAN SELECT id FROM photos WHERE folder IN "
        "(SELECT directory FROM ingest_batches "
        "WHERE dismissed_at IS NULL AND ready_at IS NULL)"
    ).fetchall()
    assert "idx_photos_folder" in " ".join(str(tuple(r)) for r in plan)


def test_start_run_refuses_while_live(store):
    db, _, _ = store
    run = start_catchup_run(db, ["clip"], "cli")
    assert len(run["run_id"]) == 32
    with pytest.raises(CatchupRunning) as exc:
        start_catchup_run(db, ["clip"], "cli")
    assert exc.value.run["run_id"] == run["run_id"]


def test_start_run_is_atomic(store, tmp_db_path):
    db, _, _ = store
    results, barrier = [], threading.Barrier(2)

    def go():
        d = PhotoDB(tmp_db_path)  # sqlite connections are per-thread
        barrier.wait()
        try:
            results.append(start_catchup_run(d, ["clip"], "t"))
        except CatchupRunning:
            results.append(None)

    ts = [threading.Thread(target=go) for _ in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sum(r is not None for r in results) == 1
    assert db.conn.execute("SELECT COUNT(*) FROM batch_catchup_runs").fetchone()[0] == 1


def test_stale_heartbeat_without_claims_is_not_live(store):
    db, _, _ = store
    run = start_catchup_run(db, ["clip"], None)
    _age_heartbeat(db, run["run_id"], 2701)
    assert live_catchup_run(db) is None
    assert start_catchup_run(db, ["clip"], None)["run_id"] != run["run_id"]


def test_stale_heartbeat_with_live_claim_is_live(store):
    db, _, photos = store
    run = start_catchup_run(db, ["clip"], None)
    _age_heartbeat(db, run["run_id"], 2701)
    _claim(db, photos[:1])
    live = live_catchup_run(db)
    assert live and live["run_id"] == run["run_id"]
    assert live["passes"] == ["clip"]


def test_ended_run_is_not_live(store):
    db, _, _ = store
    run = start_catchup_run(db, ["clip"], None)
    end_catchup_run(db, run["run_id"], "done")
    assert live_catchup_run(db) is None


def test_heartbeat_refreshes(store):
    db, _, _ = store
    run = start_catchup_run(db, ["clip"], None)
    _age_heartbeat(db, run["run_id"], 2701)
    heartbeat_catchup_run(db, run["run_id"])
    assert live_catchup_run(db) is not None


def test_end_live_catchup_run(store):
    db, _, _ = store
    assert end_live_catchup_run(db, "stopped") is None
    run = start_catchup_run(db, ["clip"], None)
    ended = end_live_catchup_run(db, "stopped")
    assert ended["run_id"] == run["run_id"] and ended["end_reason"] == "stopped"
    assert live_catchup_run(db) is None


def test_any_live_claims_scoped(store):
    db, b, photos = store
    assert any_live_claims(db) is False
    _claim(db, [photos[0]])
    assert any_live_claims(db, [photos[1]]) is False
    assert any_live_claims(db, [photos[0]]) is True
    assert any_live_claims(db) is True


def test_any_live_claims_ignores_expired(store):
    db, _, photos = store
    _claim(db, [photos[0]], expires="-1 hour")
    assert any_live_claims(db) is False
    assert any_live_claims(db, [photos[0]]) is False


def test_status_roundtrip(store):
    db, _, _ = store
    assert read_catchup_status(db) is None
    write_catchup_status(db, {"n": 1})
    write_catchup_status(db, {"n": 2, "x": "y"})
    got = read_catchup_status(db)
    assert got["n"] == 2 and got["x"] == "y" and got["checked_at"]
    assert db.conn.execute("SELECT COUNT(*) FROM batch_catchup_status").fetchone()[0] == 1


def test_schema_version_is_44(tmp_db_path):
    assert SCHEMA_VERSION == 44
    db = PhotoDB(tmp_db_path)
    assert int(db.conn.execute(
        "SELECT value FROM schema_info WHERE key='version'").fetchone()[0]) == 44


def test_status_checked_at_cannot_be_overwritten_by_body(store):
    db, _, _ = store
    write_catchup_status(db, {"checked_at": "bogus", "n": 1})
    got = read_catchup_status(db)
    assert got["checked_at"] != "bogus" and got["n"] == 1


def test_heartbeat_does_not_touch_an_ended_run(store):
    db, _, _ = store
    run = start_catchup_run(db, ["clip"], None)
    end_catchup_run(db, run["run_id"], "done")
    _age_heartbeat(db, run["run_id"], 5000)
    before = db.conn.execute(
        "SELECT heartbeat_at FROM batch_catchup_runs WHERE run_id = ?",
        (run["run_id"],)).fetchone()[0]
    heartbeat_catchup_run(db, run["run_id"])
    after = db.conn.execute(
        "SELECT heartbeat_at FROM batch_catchup_runs WHERE run_id = ?",
        (run["run_id"],)).fetchone()[0]
    assert after == before


def test_start_run_supersedes_stale_unended_rows(store):
    db, _, _ = store
    old = start_catchup_run(db, ["clip"], "first")
    _age_heartbeat(db, old["run_id"], 2701)
    assert live_catchup_run(db) is None
    new = start_catchup_run(db, ["faces"], "second")
    rows = {r["run_id"]: dict(r) for r in db.conn.execute(
        "SELECT run_id, ended_at, end_reason FROM batch_catchup_runs")}
    assert rows[old["run_id"]]["ended_at"] and rows[old["run_id"]]["end_reason"] == "superseded"
    assert rows[new["run_id"]]["ended_at"] is None
    assert live_catchup_run(db)["run_id"] == new["run_id"]
