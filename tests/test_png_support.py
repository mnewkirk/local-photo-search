"""PNG is a first-class still: indexed, ingested, uploadable, served as PNG.

Screenshots, exports and edits are often PNG with an alpha channel or a
palette. Every pixel reader converts to RGB, so those must still index and
thumbnail; the dimensions come from the header when there is no EXIF.
"""
import numpy as np
import pytest
from PIL import Image

from photosearch.exif import extract_exif
from photosearch.index import find_photos, is_real_image, still_mime_type


def _png(path, mode="RGBA", size=(40, 30)):
    rgb = (np.random.default_rng(0).random((size[1], size[0], 3)) * 255).astype("uint8")
    img = Image.fromarray(rgb)
    if mode == "RGBA":
        img = Image.fromarray(np.dstack([rgb, np.full(rgb.shape[:2], 128, "uint8")]), "RGBA")
    elif mode == "P":
        img = img.convert("P", palette=Image.ADAPTIVE)
    img.save(path)
    return path


def test_find_photos_includes_png(tmp_path):
    _png(tmp_path / "shot.png")
    (tmp_path / "notes.txt").write_text("x")
    assert [p.rsplit("/", 1)[-1] for p in find_photos(str(tmp_path))] == ["shot.png"]


def test_ingest_treats_png_as_a_photo():
    from photosearch.ingest import INGEST_EXTENSIONS, ALL_MEDIA_EXTENSIONS
    assert ".png" in INGEST_EXTENSIONS and ".png" in ALL_MEDIA_EXTENSIONS


@pytest.mark.parametrize("mode", ["RGBA", "P", "RGB"])
def test_png_dims_come_from_the_header(tmp_path, mode):
    p = str(_png(tmp_path / "a.png", mode=mode))
    assert is_real_image(p)
    ex = extract_exif(p)
    assert (ex["image_width"], ex["image_height"]) == (40, 30)


def test_png_exif_orientation_swaps_dims(tmp_path):
    p = tmp_path / "rot.png"
    img = Image.new("RGB", (40, 30))
    exif = Image.Exif()
    exif[0x0112] = 6
    img.save(p, exif=exif.tobytes())
    ex = extract_exif(str(p))
    assert (ex["image_width"], ex["image_height"]) == (30, 40)


def test_still_mime_type():
    assert still_mime_type("/x/a.PNG") == "image/png"
    assert still_mime_type("/x/a.jpg") == "image/jpeg"
    assert still_mime_type("/x/a.heic") == "image/heic"
    assert still_mime_type("/x/a.weird") == "image/jpeg"


def test_rgba_png_thumbnail_preview_and_full(tmp_path, monkeypatch):
    """Thumbnails/previews encode as JPEG (alpha dropped); /full keeps PNG."""
    db_path = str(tmp_path / "x.db")
    monkeypatch.setenv("PHOTOSEARCH_DB", db_path)
    from photosearch import web, worker_api
    # An earlier TestClient's lifespan shutdown leaves this set, and the
    # middleware then 503s /full.
    monkeypatch.setattr(worker_api, "_shutting_down", False)
    monkeypatch.setattr(web, "_db_path", db_path, raising=False)
    monkeypatch.setattr(web, "_ensure_thumb_dir", lambda: str(tmp_path), raising=False)
    monkeypatch.setattr(web, "_ensure_preview_dir", lambda: str(tmp_path), raising=False)
    p = str(_png(tmp_path / "a.png"))
    from photosearch.db import PhotoDB
    with PhotoDB(db_path) as db:
        db.conn.execute("INSERT INTO photos (id, filepath, filename) VALUES (1, ?, 'a.png')", (p,))
        db.conn.commit()
    from fastapi.testclient import TestClient
    c = TestClient(web.app)
    for kind in ("thumbnail", "preview"):
        r = c.get(f"/api/photos/1/{kind}")
        assert r.status_code == 200, (kind, r.text)
        assert r.content[:3] == b"\xff\xd8\xff"
    r = c.get("/api/photos/1/full")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "image/png"
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_upload_accepts_png(tmp_path, monkeypatch):
    incoming = tmp_path / "_incoming"
    incoming.mkdir()
    monkeypatch.setenv("PHOTOSEARCH_INCOMING_ROOT", str(incoming))
    monkeypatch.setenv("PHOTOSEARCH_DB", str(tmp_path / "x.db"))
    monkeypatch.delenv("PHOTOSEARCH_NAS_URL", raising=False)
    from photosearch import web
    from fastapi.testclient import TestClient
    c = TestClient(web.app)
    assert ".png" in c.get("/api/upload/sources").json()["extensions"]
    data = _png(tmp_path / "s.png").read_bytes()
    r = c.post("/api/upload/file", params={"filename": "Screenshot 1.png"}, content=data)
    assert r.status_code == 200, r.text
    assert r.json()["saved_as"] == "unknown-camera/Screenshot 1.png"
