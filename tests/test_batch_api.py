"""Tests for photosearch/batch_api.py (M "ingest batch" Task 4).

The cache is the point of this module — see its docstring. Two shapes get
exercised directly:

  1. two GETs inside the TTL must call ``batch_state`` exactly once
     (memoized read);
  2. a GET while the module lock is held by someone else must return
     promptly with ``stale: True`` and must NOT call ``batch_state`` — this
     is the direct regression test for the 2026-09-19 incident where
     stacked status polls filled all 40 request threads.

Per globals.md the shared ``db`` fixture is pre-seeded under ``2026/``, so
every fixture here builds photos under ``2090/``.
"""

import pytest

from photosearch import batch_api, ingest_batches

_DIR = "2090/2090-01-01_TEST"


@pytest.fixture(autouse=True)
def _reset_batch_cache():
    """The module-level memo/lock are process-global state — reset around
    every test so two different DB paths (or two tests) can't serve each
    other's data, and so a test that holds the lock never leaks it."""
    batch_api._reset_cache()
    yield
    if batch_api._lock.locked():
        batch_api._lock.release()
    live_lock = getattr(batch_api, "_live_lock", None)
    if live_lock is not None and live_lock.locked():
        live_lock.release()
    batch_api._reset_cache()


def _make_batch(db, directory: str = _DIR, count: int = 3, **kw):
    """Add `count` photos under `directory` and register the batch."""
    ids = []
    for i in range(count):
        ids.append(db.add_photo(
            filepath=f"{directory}/img{i:03d}.jpg",
            filename=f"img{i:03d}.jpg",
            date_taken=f"2090-01-01T10:0{i}:00",
        ))
    batch_id = ingest_batches.register_batch(db, directory, **kw)
    return batch_id, ids


# =========================================================================
# GET /api/batches — pure SQL, no derivation
# =========================================================================

class TestListBatches:
    def test_no_sweep_and_lists_registered_batch(self, client, db):
        batch_id, _ = _make_batch(db)
        resp = client.get("/api/batches")
        assert resp.status_code == 200
        data = resp.json()
        assert data["sweep"] is None
        assert any(b["id"] == batch_id for b in data["batches"])

    def test_active_sweep_surfaced(self, client, db):
        run_id = ingest_batches.start_sweep(db)
        resp = client.get("/api/batches")
        data = resp.json()
        assert data["sweep"] is not None
        assert data["sweep"]["run_id"] == run_id
        assert data["sweep"]["status"] == "moving"

    def test_dismissed_hidden_by_default_and_included_on_request(self, client, db):
        batch_id, _ = _make_batch(db)
        ingest_batches.dismiss_batch(db, batch_id)

        resp = client.get("/api/batches")
        assert all(b["id"] != batch_id for b in resp.json()["batches"])

        resp2 = client.get("/api/batches", params={"include_dismissed": 1})
        assert any(b["id"] == batch_id for b in resp2.json()["batches"])


# =========================================================================
# GET /api/batches/{id} — cached derived state
# =========================================================================

class TestGetBatchStatus:
    def test_404_unknown_batch(self, client):
        resp = client.get("/api/batches/999999")
        assert resp.status_code == 404

    def test_shape(self, client, db):
        batch_id, _ = _make_batch(db)
        resp = client.get(f"/api/batches/{batch_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["batch"]["id"] == batch_id
        assert data["stale"] is False
        assert "computed_at" in data
        assert isinstance(data["steps"], list) and data["steps"]
        assert "ready" in data
        assert "next_action" in data

    def test_two_gets_within_ttl_call_batch_state_once(self, client, db, monkeypatch):
        batch_id, _ = _make_batch(db)

        calls = {"n": 0}
        real = batch_api._batch_state

        def counting(db_, bid):
            calls["n"] += 1
            return real(db_, bid)

        monkeypatch.setattr(batch_api, "_batch_state", counting)

        resp1 = client.get(f"/api/batches/{batch_id}")
        resp2 = client.get(f"/api/batches/{batch_id}")

        assert resp1.status_code == 200
        assert resp2.status_code == 200
        assert calls["n"] == 1
        assert resp1.json() == resp2.json()

    def test_lock_busy_with_existing_memo_returns_stale_without_computing(
        self, client, db, monkeypatch
    ):
        batch_id, _ = _make_batch(db)
        first = client.get(f"/api/batches/{batch_id}").json()
        assert first["stale"] is False

        # Force the memo entry to look expired so the next GET attempts a
        # recompute (and hits the busy lock) instead of a cheap TTL hit.
        key = batch_api._key(batch_id)
        computed_at, cached_value = batch_api._memo[key]
        batch_api._memo[key] = (
            computed_at - batch_api._TTL_SECONDS - 1, cached_value
        )

        calls = {"n": 0}
        real = batch_api._batch_state

        def counting(db_, bid):
            calls["n"] += 1
            return real(db_, bid)

        monkeypatch.setattr(batch_api, "_batch_state", counting)

        # Hold the lock from the TEST thread — the endpoint runs its sync
        # `def` in FastAPI's threadpool, so this reproduces the incident's
        # "another request is already deriving" shape without needing a
        # second Thread object.
        batch_api._lock.acquire()
        try:
            resp = client.get(f"/api/batches/{batch_id}")
        finally:
            batch_api._lock.release()

        assert resp.status_code == 200
        data = resp.json()
        assert data["stale"] is True
        assert data["batch"]["id"] == batch_id
        assert data["computed_at"] == first["computed_at"]  # unchanged, still old value
        assert calls["n"] == 0  # never recomputed

    def test_lock_busy_with_no_memo_returns_minimal_placeholder(self, client, db, monkeypatch):
        batch_id, _ = _make_batch(db)

        calls = {"n": 0}
        real = batch_api._batch_state

        def counting(db_, bid):
            calls["n"] += 1
            return real(db_, bid)

        monkeypatch.setattr(batch_api, "_batch_state", counting)

        batch_api._lock.acquire()
        try:
            resp = client.get(f"/api/batches/{batch_id}")
        finally:
            batch_api._lock.release()

        assert resp.status_code == 200
        data = resp.json()
        assert data["stale"] is True
        assert data["computing"] is True
        assert data["steps"] == []
        assert data["batch"]["id"] == batch_id
        assert calls["n"] == 0

    def test_lock_busy_no_memo_unknown_batch_still_404s(self, client):
        batch_api._lock.acquire()
        try:
            resp = client.get("/api/batches/999999")
        finally:
            batch_api._lock.release()
        assert resp.status_code == 404


# =========================================================================
# Write endpoints
# =========================================================================

class TestWriteEndpoints:
    def test_dismiss_invalidates_cache_and_hides_from_list(self, client, db):
        batch_id, _ = _make_batch(db)
        client.get(f"/api/batches/{batch_id}")
        assert batch_api._key(batch_id) in batch_api._memo

        resp = client.post(f"/api/batches/{batch_id}/dismiss")
        assert resp.status_code == 200
        assert batch_api._key(batch_id) not in batch_api._memo

        listing = client.get("/api/batches").json()
        assert all(b["id"] != batch_id for b in listing["batches"])

    def test_dismiss_unknown_batch_404(self, client):
        resp = client.post("/api/batches/999999/dismiss")
        assert resp.status_code == 404

    def test_ready_invalidates_cache(self, client, db):
        batch_id, _ = _make_batch(db)
        client.get(f"/api/batches/{batch_id}")
        assert batch_api._key(batch_id) in batch_api._memo

        resp = client.post(f"/api/batches/{batch_id}/ready")
        assert resp.status_code == 200
        assert batch_api._key(batch_id) not in batch_api._memo
        assert resp.json()["batch"]["ready_at"] is not None

    def test_ready_unknown_batch_404(self, client):
        resp = client.post("/api/batches/999999/ready")
        assert resp.status_code == 404

    def test_register_400_on_directory_with_no_photos(self, client, db):
        resp = client.post("/api/batches/register", json={"directory": "2090/nope"})
        assert resp.status_code == 400

    def test_register_adopts_existing_folder(self, client, db):
        directory = "2090/2090-02-02_adopt"
        for i in range(2):
            db.add_photo(
                filepath=f"{directory}/img{i:03d}.jpg",
                filename=f"img{i:03d}.jpg",
                date_taken=f"2090-02-02T10:0{i}:00",
            )
        resp = client.post(
            "/api/batches/register",
            json={"directory": directory, "source": "ingest-incoming"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["batch"]["directory"] == directory
        assert data["batch"]["photo_count"] == 2

    def test_register_invalidates_memo_when_widening_existing_batch(self, client, db):
        batch_id, _ = _make_batch(db, count=1)
        client.get(f"/api/batches/{batch_id}")
        assert batch_api._key(batch_id) in batch_api._memo

        db.add_photo(
            filepath=f"{_DIR}/img999.jpg", filename="img999.jpg",
            date_taken="2090-01-01T10:09:00",
        )
        resp = client.post("/api/batches/register", json={"directory": _DIR})
        assert resp.status_code == 200
        assert resp.json()["batch_id"] == batch_id
        assert batch_api._key(batch_id) not in batch_api._memo


# =========================================================================
# Fix round 1 — review findings
# =========================================================================

class TestGenerationGuardsAgainstLostInvalidation:
    """FINDING 1: a write's invalidation must never be clobbered by an
    in-flight recompute that started before it. Simulated deterministically
    (no threads/sleeps) by making the FIRST call into the real
    ``batch_state`` also perform the invalidation itself mid-derivation —
    exactly the interleaving the finding describes: thread A is already
    inside ``_batch_state`` when thread B's write commits and invalidates.
    """

    def test_invalidation_during_compute_is_not_cached(self, client, db, monkeypatch):
        batch_id, _ = _make_batch(db)
        key = batch_api._key(batch_id)

        original = batch_api._batch_state
        calls = {"n": 0}

        def racing(db_, bid):
            calls["n"] += 1
            if calls["n"] == 1:
                # Simulate a concurrent write's invalidation landing while
                # THIS call is still mid-derivation — before the caller has
                # had a chance to store anything in the memo.
                batch_api._invalidate(key)
            return original(db_, bid)

        monkeypatch.setattr(batch_api, "_batch_state", racing)

        first = client.get(f"/api/batches/{batch_id}")
        assert first.status_code == 200
        assert first.json()["stale"] is False  # still a valid, freshly-computed response

        # The critical assertion: despite computing successfully, the
        # response must NOT have been cached, because the generation
        # changed underneath it mid-compute.
        assert key not in batch_api._memo
        assert calls["n"] == 1

        # So the very next GET must recompute rather than serve a
        # resurrected pre-write snapshot for another _TTL_SECONDS.
        second = client.get(f"/api/batches/{batch_id}")
        assert second.status_code == 200
        assert calls["n"] == 2
        # This time nothing raced it, so it's cached normally.
        assert key in batch_api._memo


class TestMemoKeyedByDbPath:
    """FINDING 2: the memo must be keyed on (db_path, batch_id), not
    batch_id alone — batch_id is only unique within one DB file. Two
    independent DB files, each minting batch_id 1 for their first batch,
    must not serve each other's cached state. Deliberately does NOT call
    `_reset_cache()` between the two DBs — that's the scenario the finding
    describes (the next task's tests, in another file, would otherwise
    inherit this file's memo).
    """

    def test_two_db_paths_same_batch_id_do_not_share_memo(self, client, db, tmp_path):
        from photosearch import web
        from photosearch.db import PhotoDB

        batch_id, _ = _make_batch(db)
        first = client.get(f"/api/batches/{batch_id}")
        assert first.status_code == 200
        first_data = first.json()
        assert first_data["batch"]["directory"] == _DIR

        other_db_path = str(tmp_path / "other.db")
        other_db = PhotoDB(other_db_path)
        other_db.set_photo_root("/photos")
        other_dir = "2091/2091-01-01_OTHER"
        for i in range(2):
            other_db.add_photo(
                filepath=f"{other_dir}/img{i:03d}.jpg",
                filename=f"img{i:03d}.jpg",
                date_taken=f"2091-01-01T10:0{i}:00",
            )
        other_batch_id = ingest_batches.register_batch(other_db, other_dir)
        # The whole point: same numeric id as the first DB's batch (both are
        # the first row ever inserted into a fresh `ingest_batches` table).
        assert other_batch_id == batch_id

        original_db_path = web._db_path
        original_photo_root = web._photo_root
        try:
            web._db_path = other_db_path
            web._photo_root = "/photos"
            resp = client.get(f"/api/batches/{other_batch_id}")
        finally:
            web._db_path = original_db_path
            web._photo_root = original_photo_root
            other_db.close()

        assert resp.status_code == 200
        data = resp.json()
        assert data["batch"]["directory"] == other_dir
        assert data["batch"]["directory"] != first_data["batch"]["directory"]


# =========================================================================
# GET /{id}/blocked and POST /{id}/invalidate (docs/plans/batch-blocked-rerun.md)
# =========================================================================

def _exhaust(db, ids, pass_type):
    from photosearch.db import MAX_PROCESS_ATTEMPTS
    for pid in ids:
        db.conn.execute(
            "INSERT OR REPLACE INTO worker_processed (photo_id, pass_type, attempts) "
            "VALUES (?, ?, ?)", (pid, pass_type, MAX_PROCESS_ATTEMPTS))
    db.conn.commit()


class TestBlockedEndpoint:
    def test_lists_the_blocked_photos(self, client, db):
        batch_id, ids = _make_batch(db)
        _exhaust(db, ids[:1], "describe")
        db.log_error("describe", str(ids[0]), "worker: description ends mid-sentence")
        resp = client.get(f"/api/batches/{batch_id}/blocked",
                          params={"step": "describe"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1 and data["truncated"] is False
        assert data["photos"] == [{
            "photo_id": ids[0], "filename": "img000.jpg", "folder": _DIR,
            "attempts": 3,
            "last_error": "worker: description ends mid-sentence"}]

    @pytest.mark.parametrize("step", ["stacking", "ingest", "bogus"])
    def test_400_on_a_non_worker_pass(self, client, db, step):
        batch_id, _ = _make_batch(db)
        resp = client.get(f"/api/batches/{batch_id}/blocked", params={"step": step})
        assert resp.status_code == 400

    def test_404_unknown_batch(self, client):
        resp = client.get("/api/batches/999999/blocked", params={"step": "describe"})
        assert resp.status_code == 404

    def test_faces_is_an_empty_list_not_an_error(self, client, db):
        batch_id, ids = _make_batch(db)
        _exhaust(db, ids, "faces")   # exhausted with no face rows == done
        resp = client.get(f"/api/batches/{batch_id}/blocked", params={"step": "faces"})
        assert resp.status_code == 200
        assert resp.json() == {"total": 0, "truncated": False, "photos": []}


class TestCatchupBlockedEndpoint:
    """GET /catchup/blocked — one panel's worth of blocked photos across
    every catch-up candidate batch."""

    def test_lists_blocked_photos_across_candidate_batches(self, client, db):
        a, a_ids = _make_batch(db, "2090/2090-01-01_phone-a")
        b, b_ids = _make_batch(db, "2090/2090-01-02_phone-b")
        _exhaust(db, [a_ids[0], b_ids[2]], "aesthetics")
        db.log_error("aesthetics", str(b_ids[2]), "worker: no score")
        data = client.get("/api/batches/catchup/blocked",
                          params={"step": "aesthetics"}).json()
        assert data["total"] == 2 and data["truncated"] is False
        assert [(p["photo_id"], p["batch_id"], p["folder"]) for p in data["photos"]] == [
            (a_ids[0], a, "2090/2090-01-01_phone-a"),
            (b_ids[2], b, "2090/2090-01-02_phone-b")]
        assert data["photos"][1]["last_error"] == "worker: no score"

    def test_reviewed_and_dismissed_batches_are_left_out(self, client, db):
        a, a_ids = _make_batch(db, "2090/2090-01-01_phone-a")
        b, b_ids = _make_batch(db, "2090/2090-01-02_phone-b")
        c, c_ids = _make_batch(db, "2090/2090-01-03_phone-c")
        ingest_batches.mark_ready(db, b)
        ingest_batches.dismiss_batch(db, c)
        _exhaust(db, a_ids + b_ids + c_ids, "describe")
        data = client.get("/api/batches/catchup/blocked",
                          params={"step": "describe"}).json()
        assert {p["batch_id"] for p in data["photos"]} == {a}
        assert data["total"] == 3

    @pytest.mark.parametrize("step", ["stacking", "ingest", "bogus"])
    def test_400_on_a_non_worker_pass(self, client, db, step):
        _make_batch(db)
        r = client.get("/api/batches/catchup/blocked", params={"step": step})
        assert r.status_code == 400

    def test_faces_is_an_empty_list(self, client, db):
        _, ids = _make_batch(db)
        _exhaust(db, ids, "faces")
        assert client.get("/api/batches/catchup/blocked",
                          params={"step": "faces"}).json() == {
            "total": 0, "truncated": False, "photos": []}

    def test_proxied_in_replica_mode(self, client, db, nas):
        nas["box"]["response"] = _FakeResponse(
            {"total": 0, "truncated": False, "photos": []})
        client.get("/api/batches/catchup/blocked", params={"step": "describe"})
        call = nas["calls"][0]
        assert call["url"] == "http://nas.example:8000/api/batches/catchup/blocked"
        assert call["params"] == {"step": "describe"}


class TestInvalidateEndpoint:
    def test_invalidate_clears_the_memo_and_the_next_get_recomputes(
            self, client, db, monkeypatch):
        batch_id, _ = _make_batch(db)
        calls = {"n": 0}
        real = batch_api._batch_state

        def counting(db_, bid):
            calls["n"] += 1
            return real(db_, bid)

        monkeypatch.setattr(batch_api, "_batch_state", counting)

        client.get(f"/api/batches/{batch_id}")
        client.get(f"/api/batches/{batch_id}")
        assert calls["n"] == 1                       # memoized

        resp = client.post(f"/api/batches/{batch_id}/invalidate")
        assert resp.status_code == 200
        assert resp.json() == {"batch_id": batch_id, "invalidated": True}
        assert batch_api._key(batch_id) not in batch_api._memo

        client.get(f"/api/batches/{batch_id}")
        assert calls["n"] == 2                       # recomputed after invalidate

    def test_invalidate_bumps_the_generation(self, client, db):
        """So a recompute already in flight cannot cache its pre-re-run
        snapshot (TestGenerationGuardsAgainstLostInvalidation)."""
        batch_id, _ = _make_batch(db)
        key = batch_api._key(batch_id)
        before = batch_api._generation.get(key, 0)
        client.post(f"/api/batches/{batch_id}/invalidate")
        assert batch_api._generation.get(key, 0) == before + 1

    def test_404_unknown_batch(self, client):
        resp = client.post("/api/batches/999999/invalidate")
        assert resp.status_code == 404


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = str(payload)

    def json(self):
        return self._payload


@pytest.fixture
def nas(monkeypatch):
    """Replica mode with a recording stand-in for `requests.request`."""
    monkeypatch.setenv("PHOTOSEARCH_NAS_URL", "http://nas.example:8000/")
    calls = []
    box = {"response": _FakeResponse({"ok": True})}

    def fake_request(method, url, params=None, json=None, timeout=None,
                     headers=None):
        calls.append({"method": method, "url": url, "params": params})
        return box["response"]

    import requests
    monkeypatch.setattr(requests, "request", fake_request)
    return {"calls": calls, "box": box}


class TestBlockedAndInvalidateProxy:
    def test_blocked_comes_from_the_nas_not_the_local_copy(self, client, db, nas):
        batch_id, ids = _make_batch(db)
        _exhaust(db, ids, "describe")   # local copy says 3 — must NOT be used
        nas["box"]["response"] = _FakeResponse(
            {"total": 1, "truncated": False, "photos": [
                {"photo_id": 77, "filename": "x.jpg", "attempts": 3,
                 "last_error": "worker: boom"}]})
        data = client.get(f"/api/batches/{batch_id}/blocked",
                          params={"step": "describe"}).json()
        assert data["total"] == 1 and data["photos"][0]["photo_id"] == 77
        call = nas["calls"][0]
        assert call["method"] == "GET"
        assert call["url"] == f"http://nas.example:8000/api/batches/{batch_id}/blocked"
        assert call["params"] == {"step": "describe"}

    def test_blocked_validation_is_the_nas_s_job(self, client, db, nas):
        """The NAS's own 400 survives the hop; the replica does not answer
        for it locally."""
        nas["box"]["response"] = _FakeResponse(
            {"detail": "not a worker pass: stacking"}, status_code=400)
        r = client.get("/api/batches/1/blocked", params={"step": "stacking"})
        assert r.status_code == 400
        assert r.json()["detail"] == "not a worker pass: stacking"
        assert nas["calls"], "did not proxy"

    def test_invalidate_goes_to_the_nas(self, client, db, nas):
        """The memo that matters is the NAS's — the replica's /batches
        reads are proxied and never touch its own memo."""
        batch_id, _ = _make_batch(db)
        nas["box"]["response"] = _FakeResponse(
            {"batch_id": batch_id, "invalidated": True})
        resp = client.post(f"/api/batches/{batch_id}/invalidate")
        assert resp.status_code == 200
        assert resp.json() == {"batch_id": batch_id, "invalidated": True}
        assert nas["calls"][0]["method"] == "POST"
        assert nas["calls"][0]["url"].endswith(f"/api/batches/{batch_id}/invalidate")


# =========================================================================
# Catch-up summary and run-marker endpoints
# =========================================================================

class TestCatchupEndpoints:
    def test_catchup_get_shape(self, client, db):
        _make_batch(db)
        ingest_batches.write_catchup_status(
            db, {"settled": {"1": ["clip"]}, "failures": {"1": 2}, "total": 5})
        resp = client.get("/api/batches/catchup")
        assert resp.status_code == 200
        data = resp.json()
        assert set(data) == {"candidates", "status", "run", "list_limit",
                             "status_stale"}
        assert data["candidates"] >= 1
        assert data["list_limit"] == 50
        assert data["run"] is None
        assert data["status"]["total"] == 5
        assert "checked_at" in data["status"]
        assert "settled" not in data["status"]
        assert "failures" not in data["status"]

    def test_catchup_get_without_status(self, client):
        data = client.get("/api/batches/catchup").json()
        assert data["status"] is None
        assert data["status_stale"] is True

    @staticmethod
    def _age_status(db, seconds):
        db.conn.execute("UPDATE batch_catchup_status SET checked_at = "
                        "datetime('now', ?)", (f"{seconds:+d} seconds",))
        db.conn.commit()

    def test_catchup_status_fresh_when_checked_after_every_batch(self, client, db):
        _make_batch(db)
        ingest_batches.write_catchup_status(db, {"passes_needed": []})
        self._age_status(db, 5)          # checked strictly after the batch changed
        assert client.get("/api/batches/catchup").json()["status_stale"] is False

    def test_catchup_status_stale_when_a_batch_changed_after_the_check(self, client, db):
        batch_id, _ = _make_batch(db)
        ingest_batches.write_catchup_status(db, {"passes_needed": []})
        self._age_status(db, -60)        # the check predates the batch
        assert client.get("/api/batches/catchup").json()["status_stale"] is True

    def test_catchup_status_stale_when_partial(self, client, db):
        _make_batch(db)
        ingest_batches.write_catchup_status(db, {"passes_needed": [], "partial": True})
        self._age_status(db, 5)
        assert client.get("/api/batches/catchup").json()["status_stale"] is True

    def test_catchup_run_rejects_empty_passes(self, client):
        resp = client.post("/api/batches/catchup/run",
                           json={"passes": [], "launched_from": None})
        assert resp.status_code == 400
        assert client.get("/api/batches/catchup").json()["run"] is None

    def test_catchup_route_not_shadowed_by_batch_id(self, client):
        assert client.get("/api/batches/catchup").status_code == 200

    def test_catchup_run_starts_and_shows_in_get(self, client):
        resp = client.post("/api/batches/catchup/run",
                           json={"passes": ["clip"], "launched_from": "desktop"})
        assert resp.status_code == 200
        run = resp.json()["run"]
        assert run["passes"] == ["clip"]
        assert client.get("/api/batches/catchup").json()["run"]["run_id"] == run["run_id"]

    def test_catchup_run_conflict(self, client):
        body = {"passes": ["clip"], "launched_from": None}
        assert client.post("/api/batches/catchup/run", json=body).status_code == 200
        assert client.post("/api/batches/catchup/run", json=body).status_code == 409

    def test_catchup_run_rejects_unknown_pass(self, client):
        resp = client.post("/api/batches/catchup/run",
                           json={"passes": ["clip", "bogus"], "launched_from": None})
        assert resp.status_code == 400
        assert "bogus" in resp.json()["detail"]
        assert client.get("/api/batches/catchup").json()["run"] is None

    def test_catchup_end(self, client):
        assert client.post("/api/batches/catchup/end",
                           json={"reason": "done"}).json() == {"run": None}
        run = client.post("/api/batches/catchup/run",
                          json={"passes": ["clip"], "launched_from": None}).json()["run"]
        ended = client.post("/api/batches/catchup/end",
                            json={"reason": "done"}).json()["run"]
        assert ended["run_id"] == run["run_id"]
        assert ended["ended_at"] is not None
        assert client.get("/api/batches/catchup").json()["run"] is None

    def test_catchup_proxies_in_replica_mode(self, client, db, monkeypatch):
        monkeypatch.setenv("PHOTOSEARCH_NAS_URL", "http://nas.example")
        calls = []

        def fake(method, path, *, params=None, json_body=None):
            calls.append((method, path, json_body))
            return {"proxied": True}

        monkeypatch.setattr(batch_api, "_proxy", fake)
        run_body = {"passes": ["clip"], "launched_from": "desktop"}
        assert client.get("/api/batches/catchup").json() == {"proxied": True}
        assert client.post("/api/batches/catchup/run", json=run_body).json() == {"proxied": True}
        assert client.post("/api/batches/catchup/end", json={"reason": "x"}).json() == {"proxied": True}
        assert calls == [
            ("GET", "/api/batches/catchup", None),
            ("POST", "/api/batches/catchup/run", run_body),
            ("POST", "/api/batches/catchup/end", {"reason": "x"}),
        ]
        assert ingest_batches.live_catchup_run(db) is None


def test_request_intent_rules():
    from photosearch.request_intent import infer_intent
    assert infer_intent("GET", "/api/batches/catchup", "") == "Load the catch-up summary"
    assert infer_intent("POST", "/api/batches/catchup/run", "") == "Record a catch-up fleet run"
    assert infer_intent("POST", "/api/batches/catchup/end", "") == "End the catch-up fleet run"


# =========================================================================
# GET /api/batches/catchup — aggregated steps pass through
# GET /api/batches/catchup/live — the card's live worker overlay
# =========================================================================

def test_catchup_get_passes_steps_and_blocked_batches_through(client, db):
    _make_batch(db)
    steps = [{"step": "clip", "state": "running"}]
    blocked = [{"batch_id": 1, "directory": _DIR, "steps": ["describe"]}]
    ingest_batches.write_catchup_status(
        db, {"settled": {"1": {"steps": {}}}, "failures": {}, "steps": steps,
             "blocked_batches": blocked})
    status = client.get("/api/batches/catchup").json()["status"]
    assert status["steps"] == steps and status["blocked_batches"] == blocked
    assert "settled" not in status and "failures" not in status


class TestCatchupLive:
    def test_not_live_without_a_run(self, client, db, monkeypatch):
        _make_batch(db)
        monkeypatch.setattr(batch_api, "_live_counts",
                            lambda *a, **k: pytest.fail("counted with no run"))
        assert client.get("/api/batches/catchup/live").json() == {"live": False}

    def test_scoped_counts_with_a_run(self, client, db):
        _, ids = _make_batch(db, count=3)
        _make_batch(db, "2090/2090-01-02_OTHER", count=2)
        # an unrelated photo outside every batch must not be counted
        db.add_photo(filepath="2090/loose/x.jpg", filename="x.jpg")
        db.conn.execute(
            "INSERT INTO worker_claims (batch_id, worker_id, pass_type, photo_ids, expires_at) "
            "VALUES ('b', 'w', 'faces', ?, datetime('now', '+1 hour'))", (f"[{ids[0]}]",))
        db.conn.commit()
        ingest_batches.start_catchup_run(db, ["faces", "quality"], "test")
        data = client.get("/api/batches/catchup/live").json()
        assert data["live"] is True and data["computed_at"]
        assert set(data["passes"]) == {"faces", "quality"}
        faces = data["passes"]["faces"]
        assert faces["total"] == 5
        from photosearch import worker_api
        scope = ingest_batches.catchup_photo_ids(db)
        assert len(scope) == 5
        assert faces["remaining"] == worker_api._count_scoped(db, "faces", scope) == 5
        assert faces["running"] is True
        assert data["passes"]["quality"]["running"] is False

    def test_memo_hit_within_ttl(self, client, db, monkeypatch):
        _make_batch(db)
        ingest_batches.start_catchup_run(db, ["clip"], "test")
        calls = []
        real = batch_api._live_counts

        def counting(*a, **k):
            calls.append(1)
            return real(*a, **k)
        monkeypatch.setattr(batch_api, "_live_counts", counting)
        first = client.get("/api/batches/catchup/live").json()
        second = client.get("/api/batches/catchup/live").json()
        assert len(calls) == 1 and first == second
        assert batch_api._LIVE_TTL_SECONDS == 45

    def test_lock_held_returns_computing_without_counting(self, client, db, monkeypatch):
        _make_batch(db)
        ingest_batches.start_catchup_run(db, ["clip"], "test")
        monkeypatch.setattr(batch_api, "_live_counts",
                            lambda *a, **k: pytest.fail("waited on the lock"))
        assert batch_api._live_lock.acquire(blocking=False)
        try:
            assert client.get("/api/batches/catchup/live").json() == {"computing": True}
        finally:
            batch_api._live_lock.release()

    def test_lock_held_serves_stale_memo(self, client, db, monkeypatch):
        _make_batch(db)
        ingest_batches.start_catchup_run(db, ["clip"], "test")
        first = client.get("/api/batches/catchup/live").json()
        monkeypatch.setattr(batch_api, "_LIVE_TTL_SECONDS", -1)
        assert batch_api._live_lock.acquire(blocking=False)
        try:
            stale = client.get("/api/batches/catchup/live").json()
        finally:
            batch_api._live_lock.release()
        assert stale["stale"] is True and stale["passes"] == first["passes"]

    def test_proxied_in_replica_mode(self, client, db, monkeypatch):
        monkeypatch.setenv("PHOTOSEARCH_NAS_URL", "http://nas.example")
        calls = []

        def fake(method, path, *, params=None, json_body=None):
            calls.append((method, path))
            return {"proxied": True}
        monkeypatch.setattr(batch_api, "_proxy", fake)
        monkeypatch.setattr(batch_api, "_live_counts",
                            lambda *a, **k: pytest.fail("computed locally"))
        assert client.get("/api/batches/catchup/live").json() == {"proxied": True}
        assert calls == [("GET", "/api/batches/catchup/live")]


def test_request_intent_live_rule():
    from photosearch.request_intent import infer_intent
    assert (infer_intent("GET", "/api/batches/catchup/live", "")
            == "Load live catch-up worker progress")


# =========================================================================
# /catchup/live counts a pass exactly like a batch card (fix round 1)
# =========================================================================

class TestCatchupLiveCountsLikeABatchCard:
    @staticmethod
    def _live(client):
        return client.get("/api/batches/catchup/live").json()["passes"]

    @staticmethod
    def _card(db, batch_id, step):
        from photosearch.batch_state import batch_state
        return next(r for r in batch_state(db, batch_id)["steps"] if r["step"] == step)

    def _assert_same(self, live, card):
        for k in ("eligible", "remaining", "failed", "done", "total"):
            assert live[k] == card[k], (k, live, card)

    def test_exhausted_attempt_photo_is_failed_not_done(self, client, db):
        from photosearch.db import MAX_PROCESS_ATTEMPTS
        batch_id, ids = _make_batch(db, count=3)
        db.conn.execute(
            "INSERT INTO worker_processed (photo_id, pass_type, attempts) VALUES (?, 'clip', ?)",
            (ids[0], MAX_PROCESS_ATTEMPTS))
        db.conn.commit()
        ingest_batches.start_catchup_run(db, ["clip"], "test")
        clip = self._live(client)["clip"]
        assert clip["failed"] == 1 and clip["done"] == 0 and clip["remaining"] == 2
        self._assert_same(clip, self._card(db, batch_id, "clip"))

    def test_gated_pass_counts_only_described_photos(self, client, db):
        batch_id, ids = _make_batch(db, count=3)
        db.conn.execute("UPDATE photos SET description = 'a dog' WHERE id = ?", (ids[0],))
        db.conn.commit()
        ingest_batches.start_catchup_run(db, ["keywords"], "test")
        kw = self._live(client)["keywords"]
        assert kw["total"] == 3 and kw["eligible"] == 1 and kw["done"] == 0
        self._assert_same(kw, self._card(db, batch_id, "keywords"))

    def test_unprobed_video_is_not_done_for_video_scan(self, client, db):
        batch_id, _ = _make_batch(db, count=1)
        db.add_photo(filepath=f"{_DIR}/clip.mp4", filename="clip.mp4",
                     media_type="video", date_taken="2090-01-01T11:00:00")
        ingest_batches.register_batch(db, _DIR)
        ingest_batches.start_catchup_run(db, ["video-scan"], "test")
        vs = self._live(client)["video-scan"]
        assert vs["total"] == 1 and vs["eligible"] == 0 and vs["done"] == 0
        self._assert_same(vs, self._card(db, batch_id, "video-scan"))

    def test_faces_empty_output_counts_as_done(self, client, db):
        from photosearch.db import MAX_PROCESS_ATTEMPTS
        batch_id, ids = _make_batch(db, count=2)
        db.conn.execute(
            "INSERT INTO worker_processed (photo_id, pass_type, attempts) VALUES (?, 'faces', ?)",
            (ids[0], MAX_PROCESS_ATTEMPTS))
        db.conn.commit()
        ingest_batches.start_catchup_run(db, ["faces"], "test")
        faces = self._live(client)["faces"]
        assert faces["failed"] == 0 and faces["done"] == 1
        self._assert_same(faces, self._card(db, batch_id, "faces"))

    def test_live_has_its_own_lock(self, client, db):
        _make_batch(db)
        ingest_batches.start_catchup_run(db, ["clip"], "test")
        assert batch_api._lock.acquire(blocking=False)   # a per-batch derivation
        try:
            data = client.get("/api/batches/catchup/live").json()
        finally:
            batch_api._lock.release()
        assert data["live"] is True and "clip" in data["passes"]
        assert batch_api._live_lock is not batch_api._lock

    def test_memo_of_an_older_run_is_evicted(self, client, db):
        _make_batch(db)
        old = ingest_batches.start_catchup_run(db, ["clip"], "test")
        client.get("/api/batches/catchup/live")
        ingest_batches.end_catchup_run(db, old["run_id"], "done")
        ingest_batches.start_catchup_run(db, ["clip"], "test")
        client.get("/api/batches/catchup/live")
        assert [k[1] for k in batch_api._live_memo] != [old["run_id"]]
        assert all(k[1] != old["run_id"] for k in batch_api._live_memo)
        assert len(batch_api._live_memo) == 1
