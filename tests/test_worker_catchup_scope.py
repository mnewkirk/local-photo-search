"""`filters={"catchup": true}` — the worker scope over every unfinished batch."""

import json

import pytest

from photosearch.ingest_batches import dismiss_batch, register_batch

DIRS = ["2026/2026-11-01_phone-x", "2026/2026-11-02_phone-x", "2026/2026-11-03_phone-x"]
CATCHUP = {"catchup": True}


@pytest.fixture(autouse=True)
def _not_shutting_down(monkeypatch):
    # An earlier TestClient teardown leaves the shutdown flag set (503s).
    from photosearch import worker_api
    monkeypatch.setattr(worker_api, "_shutting_down", False)


@pytest.fixture
def batches(db):
    """Three registered batches (two photos each); the third is dismissed."""
    ids, bids = {}, {}
    for d in DIRS:
        ids[d] = [db.add_photo(filepath=f"{d}/{n}.jpg", filename=f"{n}.jpg",
                               date_taken="2026-11-01T10:00:00") for n in ("a", "b")]
        bids[d] = register_batch(db, d)
    dismiss_batch(db, bids[DIRS[2]])
    db.conn.commit()
    return ids, bids


def _claim(client, **body):
    body.setdefault("worker_id", "w")
    body.setdefault("pass_type", "clip")
    body.setdefault("limit", 100)
    return client.post("/api/worker/claim-batch", json=body)


def test_claim_scoped_to_catchup_folders(client, batches):
    ids, _ = batches
    r = _claim(client, filters=CATCHUP)
    assert r.status_code == 200
    body = r.json()
    assert body["scope"] == "catchup"
    assert {p["id"] for p in body["photos"]} == set(ids[DIRS[0]] + ids[DIRS[1]])


def test_status_scoped_to_catchup(client, batches):
    r = client.get("/api/worker/status",
                   params={"passes": "clip", "filters": json.dumps(CATCHUP)})
    assert r.status_code == 200
    body = r.json()
    assert body["queue_depth"]["clip"] == 4
    assert body["scope"] == "catchup"


def test_unscoped_responses_have_no_scope_key(client, batches):
    assert "scope" not in _claim(client).json()
    assert "scope" not in client.get("/api/worker/status", params={"passes": "clip"}).json()
    # A falsy catchup key is dropped, not a scope.
    r = _claim(client, filters={"catchup": False})
    assert r.status_code == 200 and "scope" not in r.json()


def test_catchup_never_builds_search_filter(client, batches, monkeypatch):
    from photosearch import tools

    def boom(*a, **k):
        raise AssertionError("catch-up must not reach _build_filter_sql")
    monkeypatch.setattr(tools, "_build_filter_sql", boom)
    assert _claim(client, filters=CATCHUP).status_code == 200
    r = client.get("/api/worker/status",
                   params={"passes": "clip", "filters": json.dumps(CATCHUP)})
    assert r.status_code == 200


def test_catchup_with_other_filter_keys_is_400(client, batches):
    r = _claim(client, filters={"catchup": True, "camera": "x"})
    assert r.status_code == 400
    r = client.get("/api/worker/status",
                   params={"filters": json.dumps({"catchup": True, "date_from": "2026-01-01"})})
    assert r.status_code == 400


def test_catchup_with_directory_is_400(client, batches):
    assert _claim(client, filters=CATCHUP, directory=DIRS[0]).status_code == 400


def test_catchup_with_collection_is_400(client, batches, db):
    assert _claim(client, filters=CATCHUP,
                  collection_id=db._test_collection_id).status_code == 400


def test_catchup_with_no_candidates_is_404(client, db):
    r = _claim(client, filters=CATCHUP)
    assert r.status_code == 404
    assert "No unfinished batches to catch up" in r.json()["detail"]


def test_clear_pass_refuses_catchup(client, batches, db):
    pid = batches[0][DIRS[0]][0]
    db.conn.execute("INSERT INTO worker_processed (photo_id, pass_type, attempts) "
                    "VALUES (?, 'clip', 1)", (pid,))
    db.conn.commit()
    r = client.post("/api/worker/clear-pass", json={"pass_type": "clip", "filters": CATCHUP})
    assert r.status_code == 400
    assert r.json()["detail"] == "clear-pass cannot target the catch-up scope"
    assert db.conn.execute("SELECT COUNT(*) FROM worker_processed").fetchone()[0] == 1


def test_dismissed_mid_run_leaves_scope(client, batches, db):
    ids, bids = batches
    first = {p["id"] for p in _claim(client, filters=CATCHUP).json()["photos"]}
    assert first == set(ids[DIRS[0]] + ids[DIRS[1]])
    dismiss_batch(db, bids[DIRS[1]])
    db.conn.commit()
    r = client.get("/api/worker/status",
                   params={"passes": "clip", "filters": json.dumps(CATCHUP)})
    assert r.json()["queue_depth"]["clip"] == 2
