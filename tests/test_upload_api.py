"""Tests for the browser upload route (photosearch/upload_api.py).

Uploads only drop files into _incoming/<source>/ and run the ordinary ingest
sweep; these tests pin the write (never overwrite, never a half-written name
the sweep could pick up), the guards, the hash -> photo/batch lookup, and that
a replica forwards every call to the NAS.
"""
import hashlib
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from photosearch import upload_api


@pytest.fixture
def env(tmp_path, monkeypatch):
    db_path = str(tmp_path / "x.db")
    root = tmp_path / "photos"
    incoming = root / "_incoming"
    (incoming / "matt").mkdir(parents=True)
    monkeypatch.setenv("PHOTOSEARCH_DB", db_path)
    monkeypatch.setenv("PHOTOSEARCH_INCOMING_ROOT", str(incoming))
    monkeypatch.delenv("PHOTOSEARCH_NAS_URL", raising=False)
    from photosearch import web
    monkeypatch.setattr(web, "_db_path", db_path, raising=False)
    return {"db": db_path, "incoming": incoming, "client": TestClient(web.app)}


def _post(client, name, body, source="auto", **params):
    return client.post("/api/upload/file", params={"filename": name, "source": source, **params},
                       content=body)


def test_sources_lists_existing_labels_and_extensions(env):
    (env["incoming"] / ".stfolder").mkdir()
    (env["incoming"] / "unknown-camera").mkdir()
    body = env["client"].get("/api/upload/sources").json()
    assert body["sources"] == ["matt"]          # auto is separate; dot-dirs hidden
    assert body["auto"] == "unknown-camera"
    assert ".jpg" in body["extensions"] and ".arw" in body["extensions"]
    assert body["available"] is True


def test_upload_auto_lands_in_unknown_camera_with_hash(env):
    data = b"\xff\xd8fake-jpeg-bytes"
    r = _post(env["client"], "IMG_1.JPG", data, mtime=1700000000)
    assert r.status_code == 200, r.text
    body = r.json()
    dest = env["incoming"] / "unknown-camera" / "IMG_1.JPG"
    assert body["saved_as"] == "unknown-camera/IMG_1.JPG"
    assert body["sha256"] == hashlib.sha256(data).hexdigest()
    assert body["has_date"] is False and body["date_taken"] is None   # no EXIF
    assert dest.read_bytes() == data
    assert int(dest.stat().st_mtime) == 1700000000
    # No temp file left behind for the sweep to trip over.
    assert [p.name for p in dest.parent.iterdir()] == ["IMG_1.JPG"]


def test_name_collision_never_overwrites_and_same_bytes_is_duplicate(env):
    c = env["client"]
    assert _post(c, "a.jpg", b"one", source="matt").json()["saved_as"] == "matt/a.jpg"
    second = _post(c, "a.jpg", b"two", source="matt").json()
    assert second["saved_as"] == "matt/a (1).jpg" and not second["duplicate"]
    again = _post(c, "a.jpg", b"one", source="matt").json()
    assert again["saved_as"] == "matt/a.jpg" and again["duplicate"]
    assert (env["incoming"] / "matt" / "a.jpg").read_bytes() == b"one"
    assert sorted(p.name for p in (env["incoming"] / "matt").iterdir()) == ["a (1).jpg", "a.jpg"]


@pytest.mark.parametrize("name,source,code", [
    ("notes.txt", "auto", 400),          # not media
    (".hidden.jpg", "auto", 400),        # dot-file: the sweep would ignore it
    ("../../evil.jpg", "auto", 200),     # basename only — stays in the source dir
    ("ok.jpg", "nobody", 400),           # unknown source label
    ("ok.jpg", "../matt", 400),
])
def test_guards(env, name, source, code):
    r = _post(env["client"], name, b"x", source=source)
    assert r.status_code == code, r.text
    if code == 200:
        assert r.json()["saved_as"] == "unknown-camera/evil.jpg"
    assert not (env["incoming"].parent.parent / "evil.jpg").exists()


def test_empty_body_is_rejected_and_leaves_nothing(env):
    r = _post(env["client"], "e.jpg", b"", source="matt")
    assert r.status_code == 400
    assert list((env["incoming"] / "matt").iterdir()) == []


def test_resolve_reports_photo_batch_pending_and_no_row(env):
    from photosearch.db import PhotoDB
    with PhotoDB(env["db"]) as db:
        db.conn.execute(
            "INSERT INTO photos (id, filepath, filename, file_hash, folder) "
            "VALUES (7, '/photos/2026/2026-11-28_X/a.jpg', 'a.jpg', 'h1', '/photos/2026/2026-11-28_X')")
        db.conn.execute(
            "INSERT INTO ingest_batches (id, directory, photo_count) VALUES (3, '/photos/2026/2026-11-28_X', 1)")
        db.conn.commit()
    (env["incoming"] / "matt" / "wait.jpg").write_bytes(b"w")
    items = [{"sha256": "h1", "saved_as": "matt/a.jpg"},
             {"sha256": "h2", "saved_as": "matt/wait.jpg"},
             {"sha256": "h3", "saved_as": "matt/gone.arw"},
             {"sha256": "h4", "saved_as": "../../etc/passwd"}]
    out = env["client"].post("/api/upload/resolve", json={"items": items}).json()["items"]
    assert out[0]["status"] == "indexed" and out[0]["photo_id"] == 7 and out[0]["batch_id"] == 3
    assert out[1]["status"] == "pending"
    assert out[2]["status"] == "filed_no_row"
    assert out[3]["status"] == "filed_no_row"     # outside _incoming is never "pending"


def test_ingest_refuses_while_another_sweep_holds_the_lock(env):
    from photosearch import admin_api
    assert admin_api._ingest_lock.acquire(blocking=False)
    try:
        assert env["client"].post("/api/upload/ingest").status_code == 409
    finally:
        admin_api._ingest_lock.release()


def test_ingest_native_command_targets_the_incoming_root(env, monkeypatch):
    from photosearch import admin_api
    monkeypatch.setattr(admin_api, "_deploy_mode", lambda: "native")
    cmd, cwd = upload_api._ingest_cmd()
    assert cmd[2:4] == ["ingest-incoming", "--no-colors"]
    assert cmd[cmd.index("--incoming-root") + 1] == str(env["incoming"])
    assert cmd[cmd.index("--photo-root") + 1] == str(env["incoming"].parent)
    monkeypatch.setattr(admin_api, "_deploy_mode", lambda: "docker")
    cmd, _ = upload_api._ingest_cmd()
    assert cmd[:2] == ["docker", "compose"] and cmd[-2:] == ["ingest-incoming", "--no-colors"]


def test_ingest_streams_a_terminal_event(env, monkeypatch):
    """The SSE always ends in `done` (here: a stand-in command that exits 0)."""
    monkeypatch.setattr(upload_api, "_ingest_cmd", lambda: (["true"], None))
    r = env["client"].post("/api/upload/ingest")
    assert r.status_code == 200
    assert "event: done" in r.text and '"returncode": 0' in r.text


class TestReplica:
    def test_json_routes_forward_to_the_nas(self, env, monkeypatch):
        monkeypatch.setenv("PHOTOSEARCH_NAS_URL", "http://nas.example")
        calls = []

        def fake(method, path, *, params=None, json_body=None):
            calls.append((method, path, json_body))
            return {"proxied": True}

        monkeypatch.setattr(upload_api, "_proxy_json", fake)
        c = env["client"]
        assert c.get("/api/upload/sources").json() == {"proxied": True}
        body = {"items": [{"sha256": "h", "saved_as": "matt/a.jpg"}]}
        assert c.post("/api/upload/resolve", json=body).json() == {"proxied": True}
        assert calls == [("GET", "/api/upload/sources", None),
                         ("POST", "/api/upload/resolve", body)]

    def test_file_is_forwarded_whole_and_nothing_written_locally(self, env, monkeypatch):
        monkeypatch.setenv("PHOTOSEARCH_NAS_URL", "http://nas.example")
        import requests
        seen = {}

        class Resp:
            status_code = 200
            def json(self):
                return {"saved_as": "matt/a.jpg", "forwarded": True}

        def fake_post(url, params=None, data=None, headers=None, timeout=None):
            seen.update(url=url, params=params, body=data.read(), length=headers["Content-Length"])
            return Resp()

        monkeypatch.setattr(requests, "post", fake_post)
        r = _post(env["client"], "a.jpg", b"abc", source="matt", mtime=5)
        assert r.json()["forwarded"] is True
        assert seen == {"url": "http://nas.example/api/upload/file",
                        "params": {"filename": "a.jpg", "source": "matt", "mtime": 5.0},
                        "body": b"abc", "length": "3"}
        assert list((env["incoming"] / "matt").iterdir()) == []

    def test_ingest_forward_reports_unreachable_nas_as_fatal(self, env, monkeypatch):
        monkeypatch.setenv("PHOTOSEARCH_NAS_URL", "http://nas.example")
        import requests

        def boom(*a, **k):
            raise requests.ConnectionError("down")

        monkeypatch.setattr(requests, "post", boom)
        r = env["client"].post("/api/upload/ingest")
        assert "event: fatal" in r.text and "down" in r.text


def test_request_intent_rules():
    from photosearch.request_intent import infer_intent
    assert infer_intent("POST", "/api/upload/file", "filename=a.jpg&source=matt") == \
        "Upload a.jpg into _incoming/matt"
    assert infer_intent("POST", "/api/upload/ingest", "") == "Run the ingest sweep over uploaded files"
    assert infer_intent("POST", "/api/upload/resolve", "") == "Look up where uploaded files were filed"


def test_upload_reports_the_exif_date(env):
    import io
    from PIL import Image
    ex = Image.Exif()
    ex.get_ifd(0x8769)[0x9003] = "2026:07:20 10:11:12"
    buf = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buf, "JPEG", exif=ex.tobytes())
    body = _post(env["client"], "dated.jpg", buf.getvalue()).json()
    assert body["has_date"] is True and body["date_taken"].startswith("2026-07-20")
