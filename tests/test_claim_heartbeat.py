"""Claim renewal: the server's renew-claim route, the client's reading of its
answer, and the heartbeat thread that keeps a long batch's claim alive.

Before these, every run_worker test stubbed `_ClaimHeartbeat`, renew-claim
was 33% covered, and the heartbeat's `healthy` flag was written but never
read: a worker whose claim had lapsed carried on with no sign of it.
"""

import threading

import pytest
import requests

from photosearch import worker as W
from photosearch import worker_api


# ---------------------------------------------------------------------------
# Server: POST /api/worker/renew-claim
# ---------------------------------------------------------------------------

@pytest.fixture
def live_client(client, monkeypatch):
    # A prior TestClient teardown can leave the drain flag set, which 503s
    # every /api/worker/* call (docs/plans/test-isolation-fixes.md).
    monkeypatch.setattr(worker_api, "_shutting_down", False)
    return client


def _expires_at(db, batch_id):
    row = db.conn.execute("SELECT expires_at FROM worker_claims WHERE batch_id = ?",
                          (batch_id,)).fetchone()
    return row["expires_at"] if row else None


def test_renew_extends_a_live_claim(live_client, db):
    bid = db.claim_photos("w1", "clip", [1, 2], ttl_minutes=1)
    before = _expires_at(db, bid)
    r = live_client.post("/api/worker/renew-claim",
                         json={"batch_id": bid, "ttl_minutes": 60})
    assert r.status_code == 200 and r.json()["batch_id"] == bid
    assert _expires_at(db, bid) > before


def test_renew_of_an_unknown_claim_is_410(live_client):
    r = live_client.post("/api/worker/renew-claim",
                         json={"batch_id": "no-such-batch", "ttl_minutes": 30})
    assert r.status_code == 410


# ---------------------------------------------------------------------------
# Client: WorkerClient.renew_claim tells "gone" from "could not reach"
# ---------------------------------------------------------------------------

class _Resp:
    def __init__(self, status):
        self.status_code = status
        self.ok = 200 <= status < 300
        self.headers = {}

    def close(self):
        pass


def _client_answering(monkeypatch, answer):
    c = W.WorkerClient("http://nas.example:8000", worker_id="t", probe=False)

    def request(method, url, **kw):
        if isinstance(answer, BaseException):
            raise answer
        return _Resp(answer)
    monkeypatch.setattr(c.session, "request", request)
    return c


@pytest.mark.parametrize("answer,expected", [
    (200, W.RENEW_OK),
    (410, W.RENEW_GONE),
    (500, W.RENEW_FAILED),
    (requests.exceptions.ConnectionError("down"), W.RENEW_FAILED),
])
def test_client_classifies_the_renew_answer(monkeypatch, answer, expected):
    assert _client_answering(monkeypatch, answer).renew_claim("b", 30) == expected


# ---------------------------------------------------------------------------
# Heartbeat thread
# ---------------------------------------------------------------------------

class _ScriptedClient:
    """renew_claim answers from a script; the last answer repeats."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = 0
        self.done = threading.Event()

    def renew_claim(self, batch_id, ttl_minutes):
        self.calls += 1
        ans = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if self.calls >= self.stop_after:
            self.done.set()
        return ans


def _run_heartbeat(answers, stop_after):
    c = _ScriptedClient(answers)
    c.stop_after = stop_after
    hb = W._ClaimHeartbeat(c, "batch-1234", ttl_minutes=30)
    hb._interval = 0.01
    hb._retry_delay = 0.01
    with hb:
        assert c.done.wait(5), "heartbeat never reached the expected call count"
        # Give a gone claim's thread a moment to prove it stopped calling.
        threading.Event().wait(0.1)
    return hb, c


def test_a_healthy_claim_stays_healthy():
    hb, _ = _run_heartbeat([W.RENEW_OK], stop_after=3)
    assert hb.healthy and not hb.claim_lapsed


def test_a_gone_claim_stops_renewing_and_reads_as_lapsed():
    hb, c = _run_heartbeat([W.RENEW_GONE], stop_after=1)
    assert hb.claim_lapsed
    assert c.calls == 1, "retrying a 410 is pointless: the claim no longer exists"


def test_repeated_failures_mark_the_claim_lapsed():
    # Each failed beat retries once, so 3 failed beats = 6 calls.
    hb, _ = _run_heartbeat([W.RENEW_FAILED], stop_after=6)
    assert not hb.healthy and hb.claim_lapsed


def test_a_failed_beat_rescued_by_its_retry_is_not_a_failure():
    hb, _ = _run_heartbeat([W.RENEW_FAILED, W.RENEW_OK] * 4, stop_after=8)
    assert hb.healthy and not hb.claim_lapsed
