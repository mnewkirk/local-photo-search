"""Add photos from the browser (the /upload page).

The upload does NOT invent a second ingest path. It drops each file into
``_incoming/<source>/`` — exactly where Syncthing and the SD importer put
theirs — and then runs the ordinary ``ingest-incoming`` sweep, which dedups by
hash, files by EXIF date (and camera, for the ``unknown-camera`` source),
registers the photo rows and the dated-folder batch. The page then sends the
user to that batch on ``/batches``, whose Run button launches the pipeline.

  ``GET  /api/upload/sources``  — the ``_incoming`` source labels to file under
  ``POST /api/upload/file``     — one file per request, raw body; written to a
                                   hidden temp file, fsynced, then hard-linked
                                   to a name that is never already taken
  ``POST /api/upload/ingest``   — SSE: the ingest sweep (terminal ``done`` /
                                   ``fatal``)
  ``POST /api/upload/resolve``  — where each uploaded hash ended up: photo id,
                                   folder, batch id, or still waiting

One file per request keeps a cancel safe: every file that answered is whole
on disk and the rest never started (no half-written name the sweep could pick
up — the temp file is a dot-file, which the sweep ignores).

Replica mode (``PHOTOSEARCH_NAS_URL`` set): the NAS is the only writer, so
every route forwards to the NAS. The file is spooled to a local temp file
first so the forward has a Content-Length.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/upload", tags=["upload"])

# The source label whose folder name comes from each file's own EXIF camera
# model (ingest._file_suffix); "Auto" on the page.
AUTO_SOURCE = "unknown-camera"
_CHUNK = 1024 * 1024
_MAX_BYTES = int(os.environ.get("PHOTOSEARCH_UPLOAD_MAX_BYTES", str(20 * 1024 ** 3)))
_MAX_RESOLVE = 2000
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,63}$")


def _nas_url() -> str:
    return (os.environ.get("PHOTOSEARCH_NAS_URL") or "").rstrip("/")


def incoming_root() -> Path:
    env = os.environ.get("PHOTOSEARCH_INCOMING_ROOT")
    if env:
        return Path(env)
    return Path(os.environ.get("PHOTO_ROOT") or "/photos") / "_incoming"


def _photo_root() -> Path:
    return incoming_root().parent


def _existing_sources(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir()
                  if p.is_dir() and not p.name.startswith("."))


def _source_dir(source: str) -> Path:
    """The `_incoming/<source>/` dir for a label the sweep already knows.

    Only "auto" or an existing source dir: a new label would mint a new
    `_phone-<label>` folder family, which is a decision for whoever set up
    the sync, not a typo in an upload form.
    """
    root = incoming_root()
    if not root.is_dir():
        raise HTTPException(503, f"incoming root not found: {root}")
    if source in ("", "auto"):
        d = root / AUTO_SOURCE
        d.mkdir(exist_ok=True)
        return d
    if source not in _existing_sources(root):
        raise HTTPException(400, f"unknown source {source!r}")
    return root / source


def _clean_filename(name: str) -> str:
    from .ingest import ALL_MEDIA_EXTENSIONS
    base = os.path.basename((name or "").replace("\\", "/")).strip()
    if not base or base.startswith(".") or not _NAME_RE.match(base):
        raise HTTPException(400, f"unusable filename {name!r}")
    if Path(base).suffix.lower() not in ALL_MEDIA_EXTENSIONS:
        raise HTTPException(400, f"{base}: not a photo, RAW or video file")
    return base


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _link_unique(tmp: Path, dest_dir: Path, name: str, digest: str) -> tuple[Path, bool]:
    """Give `tmp` a final name in `dest_dir` without ever overwriting.

    Returns (path, duplicate). A name already holding the same bytes is a
    re-upload: keep the existing file and report it as a duplicate.
    """
    stem, ext = os.path.splitext(name)
    for i in range(1000):
        cand = dest_dir / (name if i == 0 else f"{stem} ({i}){ext}")
        try:
            os.link(tmp, cand)
            return cand, False
        except FileExistsError:
            if cand.is_file() and _hash_file(cand) == digest:
                return cand, True
    raise HTTPException(409, f"no free name for {name} in {dest_dir}")


def _proxy_json(method: str, path: str, *, params=None, json_body=None):
    from .batch_api import _proxy
    return _proxy(method, path, params=params, json_body=json_body)


# ---------------------------------------------------------------------------
# GET /api/upload/sources
# ---------------------------------------------------------------------------

@router.get("/sources")
def upload_sources():
    if _nas_url():
        return _proxy_json("GET", "/api/upload/sources")
    from .ingest import ALL_MEDIA_EXTENSIONS
    root = incoming_root()
    return {"incoming_root": str(root), "auto": AUTO_SOURCE,
            "extensions": sorted(ALL_MEDIA_EXTENSIONS),
            "sources": [s for s in _existing_sources(root) if s != AUTO_SOURCE],
            "available": root.is_dir()}


# ---------------------------------------------------------------------------
# POST /api/upload/file
# ---------------------------------------------------------------------------

@router.post("/file")
async def upload_file(request: Request,
                      filename: str = Query(...),
                      source: str = Query("auto"),
                      mtime: Optional[float] = Query(None, description=(
                          "The file's own modified time, epoch seconds — the "
                          "sweep's date fallback when the file has no EXIF date"))):
    name = _clean_filename(filename)
    if _nas_url():
        return await _forward_file(request, name, source, mtime)

    dest_dir = _source_dir(source)
    h = hashlib.sha256()
    size = 0
    fd, tmp_name = tempfile.mkstemp(prefix=".upload-", suffix=".part", dir=dest_dir)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            async for chunk in request.stream():
                size += len(chunk)
                if size > _MAX_BYTES:
                    raise HTTPException(413, f"{name}: larger than {_MAX_BYTES} bytes")
                h.update(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        if size == 0:
            raise HTTPException(400, f"{name}: empty file")
        digest = h.hexdigest()
        if mtime and mtime > 0:
            os.utime(tmp, (mtime, mtime))
        final, duplicate = await run_in_threadpool(_link_unique, tmp, dest_dir, name, digest)
    finally:
        tmp.unlink(missing_ok=True)

    # An EXIF-less file (saved from Messages, a screenshot) is filed by its
    # mtime and gets no date_taken: it sorts last and misses date filters, so
    # the page warns about it up front.
    from .exif import extract_exif
    date_taken = (await run_in_threadpool(extract_exif, str(final))).get("date_taken")
    rel = final.relative_to(incoming_root()).as_posix()
    logger.info("UPLOAD  %s -> _incoming/%s (%d bytes%s)", name, rel, size,
                ", duplicate" if duplicate else "")
    return {"filename": name, "saved_as": rel, "bytes": size,
            "sha256": digest, "duplicate": duplicate,
            "date_taken": date_taken, "has_date": bool(date_taken)}


async def _forward_file(request: Request, name: str, source: str, mtime: Optional[float]):
    """Replica: spool the body locally, then hand it to the NAS whole."""
    import requests
    from .request_intent import outbound_headers

    spool = tempfile.SpooledTemporaryFile(max_size=64 * 1024 * 1024)
    try:
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > _MAX_BYTES:
                raise HTTPException(413, f"{name}: larger than {_MAX_BYTES} bytes")
            spool.write(chunk)
        spool.seek(0)
        nas = _nas_url()

        def send():
            headers = outbound_headers(f"Forward upload of {name} to the NAS")
            headers["Content-Type"] = "application/octet-stream"
            headers["Content-Length"] = str(size)
            return requests.post(f"{nas}/api/upload/file",
                                 params={"filename": name, "source": source,
                                         **({"mtime": mtime} if mtime else {})},
                                 data=spool, headers=headers, timeout=(10, 1800))
        try:
            resp = await run_in_threadpool(send)
        except requests.RequestException as exc:
            raise HTTPException(502, f"could not reach the authoritative server at {nas}: {exc}")
    finally:
        spool.close()
    if resp.status_code >= 400:
        detail = resp.text[:300]
        try:
            detail = resp.json().get("detail", detail)
        except ValueError:
            pass
        raise HTTPException(resp.status_code, detail)
    return resp.json()


# ---------------------------------------------------------------------------
# POST /api/upload/ingest — SSE
# ---------------------------------------------------------------------------

def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _ingest_cmd() -> tuple[list[str], Optional[str]]:
    """The sweep command and its cwd: the same throwaway sibling container the
    admin Ingest button uses on the NAS, else the CLI in a child process."""
    from . import admin_api
    if admin_api._deploy_mode() == "docker":
        return ([
            "docker", "compose", "-p", admin_api.COMPOSE_PROJECT,
            "-f", admin_api.COMPOSE_FILE, "run", "--rm", "--no-deps",
            admin_api.COMPOSE_SERVICE, "ingest-incoming", "--no-colors",
        ], admin_api.REPO_DIR)
    repo = Path(__file__).resolve().parent.parent
    return ([
        sys.executable, str(repo / "cli.py"), "ingest-incoming", "--no-colors",
        "--incoming-root", str(incoming_root()), "--photo-root", str(_photo_root()),
    ], str(repo))


@router.post("/ingest")
def upload_ingest():
    if _nas_url():
        return StreamingResponse(_forward_ingest(), media_type="text/event-stream")

    from . import admin_api
    # Shares the admin Ingest button's lock: two sweeps in this process would
    # race for the same files (the CLI's flock also guards the cron).
    if not admin_api._ingest_lock.acquire(blocking=False):
        raise HTTPException(409, "an ingest-incoming sweep is already running")
    cmd, cwd = _ingest_cmd()

    async def gen():
        try:
            async for chunk in admin_api._stream_subprocess(cmd, cwd=cwd, env=os.environ.copy()):
                yield chunk
        finally:
            admin_api._ingest_lock.release()

    return StreamingResponse(gen(), media_type="text/event-stream")


def _forward_ingest():
    """Replica: pass the NAS's SSE stream through, always ending in a terminal
    event even if the NAS drops the connection."""
    import requests
    from .request_intent import outbound_headers
    nas = _nas_url()
    saw_terminal = False
    try:
        with requests.post(f"{nas}/api/upload/ingest", stream=True, timeout=(10, None),
                           headers=outbound_headers("Run the ingest sweep on the NAS")) as resp:
            if resp.status_code >= 400:
                detail = resp.text[:300]
                try:
                    detail = resp.json().get("detail", detail)
                except ValueError:
                    pass
                yield _sse("fatal", {"error": f"NAS {resp.status_code}: {detail}"})
                return
            for chunk in resp.iter_content(chunk_size=None):
                if b"event: done" in chunk or b"event: fatal" in chunk:
                    saw_terminal = True
                yield chunk
    except requests.RequestException as exc:
        yield _sse("fatal", {"error": f"could not reach the authoritative server at {nas}: {exc}"})
        return
    if not saw_terminal:
        yield _sse("fatal", {"error": "the NAS closed the stream before the sweep finished"})


# ---------------------------------------------------------------------------
# POST /api/upload/resolve
# ---------------------------------------------------------------------------

class ResolveItem(BaseModel):
    sha256: str
    saved_as: Optional[str] = None


class ResolveRequest(BaseModel):
    items: list[ResolveItem]


@router.post("/resolve")
def upload_resolve(body: ResolveRequest):
    if len(body.items) > _MAX_RESOLVE:
        raise HTTPException(400, f"at most {_MAX_RESOLVE} items")
    if _nas_url():
        return _proxy_json("POST", "/api/upload/resolve", json_body=body.model_dump())

    from .web import _get_db
    root = incoming_root().resolve()
    out = []
    with _get_db() as db:
        for it in body.items:
            row = db.conn.execute(
                "SELECT id, folder, filename, media_type FROM photos WHERE file_hash = ? "
                "ORDER BY id LIMIT 1", (it.sha256,)).fetchone()
            entry = {"sha256": it.sha256, "saved_as": it.saved_as}
            if row:
                batch = db.conn.execute(
                    "SELECT id FROM ingest_batches WHERE directory = ?",
                    (row["folder"],)).fetchone()
                entry.update(status="indexed", photo_id=row["id"], folder=row["folder"],
                             filename=row["filename"], media_type=row["media_type"],
                             batch_id=batch["id"] if batch else None)
            else:
                pending = False
                if it.saved_as:
                    p = (root / it.saved_as).resolve()
                    pending = p.is_relative_to(root) and p.is_file()
                # Gone from _incoming with no row: a RAW companion (moved, never
                # given a row) or a file the sweep left alone for a reason it logged.
                entry["status"] = "pending" if pending else "filed_no_row"
            out.append(entry)
    return {"items": out}
