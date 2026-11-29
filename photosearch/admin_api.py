"""Admin endpoints — deploy control surface for the /status page.

Exposes git pull / docker build / docker restart against the host's git repo
(mounted at REPO_DIR) and Docker daemon (via /var/run/docker.sock). Reads the
BUILD_SHA file written at image-build time so the UI can tell whether the
running container is on the latest commit.

Trust boundary: these endpoints assume the same operator audience as the rest
of /status — i.e. you're on your own LAN/tailnet. Mounting docker.sock gives
the container effective root on the host; only deploy this on a network you
control.
"""
import asyncio
import json
import logging
import os
import shlex
import subprocess
import threading
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/admin", tags=["admin"])

# Mount points inside the container.
REPO_DIR = os.environ.get("PHOTOSEARCH_REPO_DIR", "/repo")
COMPOSE_FILE = os.environ.get("PHOTOSEARCH_COMPOSE_FILE", f"{REPO_DIR}/docker-compose.nas.yml")
COMPOSE_SERVICE = os.environ.get("PHOTOSEARCH_COMPOSE_SERVICE", "photosearch")
# The MCP server (M24a) runs as a sibling container that reuses the
# photosearch image, so it never needs its own build — only a recreate after
# the shared image is rebuilt.
MCP_SERVICE = os.environ.get("PHOTOSEARCH_COMPOSE_MCP_SERVICE", "photosearch-mcp")
# Compose project name — must match whatever the running containers were
# labeled with, or compose won't recognize them and will try to create
# fresh ones (hitting the explicit container_name conflicts). The compose
# file pins `name: photosearch` at the top level so this also matches a
# NAS-shell `docker compose` run from /volume1/docker/photosearch.
COMPOSE_PROJECT = os.environ.get("PHOTOSEARCH_COMPOSE_PROJECT", "photosearch")
# Host-side path to the repo. Restart spawns a *separate* helper container
# (running docker:cli) to do the actual `compose up`, so it survives the
# moment compose kills the running photosearch container — otherwise the
# subprocess running compose dies with its parent container right between
# "old container died" and "start new container", leaving the new one
# stranded in Created state. The helper needs its own /repo mount from
# the host, so we need the host path, not the in-container /repo path.
HOST_REPO_DIR = os.environ.get("HOST_REPO_DIR", "/volume1/docker/photosearch")

# Written at image-build time by the Dockerfile from the GIT_SHA build arg.
BUILD_SHA_FILE = Path("/app/BUILD_SHA")

# Serialize destructive ops: only one git-pull or build at a time.
_op_lock = threading.Lock()
# Separate lock for ingest-incoming so a long sweep doesn't block /version
# polling or deploy actions (they don't conflict), but two ingests can't race
# on the same _incoming/ files within this process.
_ingest_lock = threading.Lock()
# Light-index pass (EXIF + file-hash insert, no heavy passes). Its own guard so
# two library scans can't run at once, but it never blocks deploy/ingest.
_light_index_lock = threading.Lock()


def _native_repo_dir() -> str:
    """The project checkout dir — used when NOT running in the NAS container.

    The local replica (M26a) runs `cli.py serve` natively from the cloned
    repo, so REPO_DIR (=/repo, the docker mount) doesn't exist but the
    checkout two levels up from this file is a real git repo.
    """
    return str(Path(__file__).resolve().parent.parent)


def _active_repo_dir() -> Optional[str]:
    """The git repo to operate on: the docker mount if present, else the
    native checkout. None if neither is a git repo."""
    if Path(REPO_DIR, ".git").exists():
        return REPO_DIR
    nd = _native_repo_dir()
    if Path(nd, ".git").exists():
        return nd
    return None


def _deploy_mode() -> str:
    """How this instance is deployed, which decides the restart mechanism:

    - 'docker'  — running in the NAS container off the /repo mount; restart
      swaps the container via a helper container, build = docker compose build.
    - 'native'  — running `cli.py serve` directly off the checkout (the local
      replica); restart re-execs the process, no build step.
    - 'none'    — no git repo reachable at all (deploy controls unavailable).
    """
    if Path(REPO_DIR, ".git").exists():
        return "docker"
    if Path(_native_repo_dir(), ".git").exists():
        return "native"
    return "none"


def _run_git(args: list[str], timeout: int = 30) -> tuple[int, str, str]:
    """Run a git command in the active repo dir. Returns (rc, stdout, stderr).

    Uses -c safe.directory=* because the mounted repo is owned by the host
    user (UGOS / UID 1000ish), not the container's user, so git's hardened
    ownership check otherwise refuses to touch it. (Harmless for the native
    checkout, which is owned by the same user.)
    """
    cmd = ["git", "-c", "safe.directory=*", "-C", _active_repo_dir() or REPO_DIR] + args
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except FileNotFoundError:
        return 127, "", "git not installed in this image"
    except subprocess.TimeoutExpired:
        return 124, "", f"git timed out after {timeout}s"


def _repo_available() -> bool:
    return _active_repo_dir() is not None


def _deployed_sha() -> Optional[str]:
    """The git SHA the *running* code was started from, or None if unknown.

    In docker mode this is baked into /app/BUILD_SHA at image-build time. In
    native mode there's no image, so we capture HEAD once at process startup
    (`_NATIVE_STARTUP_SHA`); after a `git pull` it stays pinned to the old
    commit until a restart re-execs the process, which is exactly the
    "running code is behind HEAD — restart to apply" signal the UI wants.
    """
    if _deploy_mode() == "native":
        return _NATIVE_STARTUP_SHA
    try:
        return BUILD_SHA_FILE.read_text().strip() or None
    except FileNotFoundError:
        return None
    except OSError:
        return None


# Captured once at import (process startup) so native mode can tell whether the
# running code is behind a subsequently-pulled HEAD. None in docker mode (we use
# the baked BUILD_SHA there) or if HEAD can't be read.
def _capture_startup_sha() -> Optional[str]:
    if _deploy_mode() != "native":
        return None
    rc, sha, _ = _run_git(["rev-parse", "HEAD"])
    return sha if rc == 0 else None


_NATIVE_STARTUP_SHA = _capture_startup_sha()


def _commit_info(ref: str) -> Optional[dict]:
    """Return {sha, sha_short, subject, date} for a git ref, or None."""
    rc, out, _ = _run_git(["log", "-1", "--format=%H%x00%h%x00%s%x00%cI", ref])
    if rc != 0 or not out:
        return None
    parts = out.split("\x00")
    if len(parts) != 4:
        return None
    return {"sha": parts[0], "sha_short": parts[1], "subject": parts[2], "date": parts[3]}


@router.get("/version")
def admin_version():
    """Current git state + deployed-image SHA + drift indicator.

    Does NOT fetch from the remote — call /git-fetch (or /git-pull) first to
    refresh `origin/main`. Cheap to poll; safe.
    """
    if not _repo_available():
        return {
            "available": False,
            "mode": "none",
            "reason": f"git repo not mounted at {REPO_DIR}",
            "deployed_sha": _deployed_sha(),
        }

    head = _commit_info("HEAD")
    upstream = _commit_info("@{upstream}")  # tracking branch (usually origin/main)

    # Working-tree cleanliness — empty porcelain output = clean. Returning
    # the file list (capped) lets the UI show *what* is dirty when the
    # operator wonders why the indicator hasn't gone green yet.
    rc, status_out, _ = _run_git(["status", "--porcelain"])
    dirty = (rc == 0 and bool(status_out))
    dirty_files = []
    if dirty:
        for line in status_out.splitlines()[:30]:
            dirty_files.append(line.rstrip())

    # Ahead / behind vs upstream
    ahead = behind = 0
    if head and upstream:
        rc, counts, _ = _run_git(["rev-list", "--left-right", "--count", "HEAD...@{upstream}"])
        if rc == 0:
            try:
                a, b = counts.split()
                ahead, behind = int(a), int(b)
            except ValueError:
                pass

    deployed = _deployed_sha()
    deployed_matches_head = bool(deployed and head and deployed == head["sha"])

    return {
        "available": True,
        "mode": _deploy_mode(),
        "head": head,
        "upstream": upstream,
        "dirty": dirty,
        "dirty_files": dirty_files,
        "ahead": ahead,
        "behind": behind,
        "deployed_sha": deployed,
        "deployed_matches_head": deployed_matches_head,
        "compose_file": COMPOSE_FILE,
        "compose_service": COMPOSE_SERVICE,
    }


@router.post("/git-fetch")
def admin_git_fetch():
    """`git fetch origin` — refresh remote refs so /version reflects ahead/behind."""
    if not _repo_available():
        raise HTTPException(404, f"git repo not mounted at {REPO_DIR}")
    if not _op_lock.acquire(blocking=False):
        raise HTTPException(409, "another admin operation is in progress")
    try:
        rc, out, err = _run_git(["fetch", "origin"], timeout=60)
        if rc != 0:
            raise HTTPException(500, f"git fetch failed: {err or out}")
        return {"ok": True, "output": (out + "\n" + err).strip()}
    finally:
        _op_lock.release()


@router.post("/git-pull")
def admin_git_pull():
    """`git pull --ff-only origin <current-branch>` — refuse to merge."""
    if not _repo_available():
        raise HTTPException(404, f"git repo not mounted at {REPO_DIR}")
    if not _op_lock.acquire(blocking=False):
        raise HTTPException(409, "another admin operation is in progress")
    try:
        # Fast-forward only — if the branch can't fast-forward, fail loudly
        # rather than create a merge commit from inside the container.
        rc, out, err = _run_git(["pull", "--ff-only"], timeout=120)
        if rc != 0:
            combined = (err + "\n" + out).strip()
            raise HTTPException(500, f"git pull failed: {combined}")
        return {"ok": True, "output": (out + "\n" + err).strip()}
    finally:
        _op_lock.release()


async def _stream_subprocess(cmd: list[str], cwd: Optional[str] = None, env: Optional[dict] = None):
    """Run a subprocess and yield SSE events for each output line + a terminal event."""
    yield f"event: start\ndata: {json.dumps({'cmd': ' '.join(shlex.quote(c) for c in cmd)})}\n\n"
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=cwd, env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
    except FileNotFoundError as e:
        yield f"event: fatal\ndata: {json.dumps({'error': str(e)})}\n\n"
        return
    try:
        assert proc.stdout is not None
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            try:
                text = line.decode("utf-8", errors="replace").rstrip()
            except Exception:
                text = repr(line)
            yield f"event: line\ndata: {json.dumps({'line': text})}\n\n"
        rc = await proc.wait()
        yield f"event: done\ndata: {json.dumps({'returncode': rc})}\n\n"
    except asyncio.CancelledError:
        proc.terminate()
        raise


@router.post("/docker-build")
async def admin_docker_build():
    """`docker compose build photosearch` — SSE stream of build output.

    Passes GIT_SHA via an explicit --build-arg (not just env-var expansion in
    the compose file — that occasionally evaluated to "unknown" even with the
    env set on the subprocess). The new image bakes /app/BUILD_SHA, and
    /version's deployed_matches_head flips true once a restart picks it up.
    """
    if _deploy_mode() == "native":
        raise HTTPException(
            400,
            "no build step in native/local-replica mode — Python changes apply "
            "on Restart (re-exec); the frontend is served straight from disk.",
        )
    if not _op_lock.acquire(blocking=False):
        raise HTTPException(409, "another admin operation is in progress")

    rc, sha, _ = _run_git(["rev-parse", "HEAD"])
    git_sha = sha if rc == 0 else "unknown"

    env = os.environ.copy()
    env["GIT_SHA"] = git_sha   # also exported for compose-file fallback expansion
    cmd = [
        "docker", "compose", "-p", COMPOSE_PROJECT, "-f", COMPOSE_FILE, "build",
        "--build-arg", f"GIT_SHA={git_sha}",
        COMPOSE_SERVICE,
    ]

    async def gen():
        try:
            # Emit the SHA up front so the user can see it land in BUILD_SHA.
            yield f"event: line\ndata: {json.dumps({'line': '[admin] passing GIT_SHA=' + git_sha[:12]})}\n\n"
            async for chunk in _stream_subprocess(cmd, cwd=REPO_DIR, env=env):
                yield chunk
        finally:
            _op_lock.release()

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/ingest-incoming")
async def admin_ingest_incoming(dry_run: bool = False):
    """`docker compose run --rm photosearch ingest-incoming --no-colors` — SSE.

    Sweeps /photos/_incoming/<source>/ into the library (date routing, hash
    dedup, CLIP index) — the same job the daily cron runs. Launched in a
    throwaway sibling container (not in-process) so the heavy CLIP import
    doesn't run inside the web server, and `--no-deps` keeps it from touching
    ollama. Matches the `--no-colors` cadence of the cron (colors are not a
    worker pass; backfill later with `photosearch index <dir>`).

    Pass `?dry_run=true` to scan + report without moving anything.
    """
    if not _ingest_lock.acquire(blocking=False):
        raise HTTPException(409, "an ingest-incoming sweep is already running")

    cmd = [
        "docker", "compose", "-p", COMPOSE_PROJECT, "-f", COMPOSE_FILE,
        "run", "--rm", "--no-deps", COMPOSE_SERVICE,
        "ingest-incoming", "--no-colors",
    ]
    if dry_run:
        cmd.append("--dry-run")

    async def gen():
        try:
            async for chunk in _stream_subprocess(cmd, cwd=REPO_DIR, env=os.environ.copy()):
                yield chunk
        finally:
            _ingest_lock.release()

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/warm-face-crops")
async def admin_warm_face_crops(
    date_from: str = "",
    date_to: str = "",
    person: str = "",
    all_faces: bool = True,
    workers: int = 3,
):
    """`docker compose run --rm photosearch warm-face-crops …` — SSE.

    Pre-generates face-crop thumbnails so a review panel is browsable
    immediately. Without this, `/faces` and the Bulk-unmatch grid fetch each
    crop cold — a full image decode on the N100, ~2s each — so a 120-face grid
    dribbles in over minutes and a large person is unusable.

    **Scope it.** `--all` over the whole library is hours on this box; one
    shoot is minutes. The endpoint defaults to every face (not just matched
    ones) because the panels that need warming browse unknowns too, but a date
    range is what keeps that affordable.

    Runs in a throwaway sibling container, like the other heavy jobs here, so a
    long decode loop never sits inside the web server's process.
    """
    if not _ingest_lock.acquire(blocking=False):
        raise HTTPException(409, "another long-running admin job is already active")

    cmd = [
        "docker", "compose", "-p", COMPOSE_PROJECT, "-f", COMPOSE_FILE,
        "run", "--rm", "--no-deps", COMPOSE_SERVICE,
        "warm-face-crops", "--workers", str(max(1, min(8, workers))),
    ]
    if person:
        cmd += ["--person", person]
    elif all_faces:
        cmd.append("--all")
    if date_from:
        cmd += ["--date-from", date_from]
    if date_to:
        cmd += ["--date-to", date_to]

    async def gen():
        try:
            async for chunk in _stream_subprocess(cmd, cwd=REPO_DIR, env=os.environ.copy()):
                yield chunk
        finally:
            _ingest_lock.release()

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/light-index")
async def admin_light_index(directory: str = "/photos"):
    """`docker compose run --rm photosearch index <dir> --no-colors` — SSE.

    Light index pass: walk <dir> and insert EXIF + file-hash rows for any new
    photos. No CLIP, no colors, no faces/quality/describe, and --no-geocode (the
    reverse-geocode stage loads the GeoNames dataset and OOM-killed the run on
    the 8 GB N100 — place_names are backfilled by the maintenance sweep's geocode
    stage instead). Just the rows. This is the prerequisite that creates DB
    records so the worker fleet can then claim them for the heavy passes.
    Idempotent: only files not already in the DB are added, so it's safe to
    re-run on the whole library.

    Runs in a throwaway sibling container (not in-process, so the scan doesn't
    run inside the web server); `--no-deps` keeps it off ollama. The `index`
    entrypoint case maps `index <dir> --no-colors` to
    `cli.py index <dir> --db <DB> --no-colors`.

    `directory` must resolve under /photos (the library mount). Defaults to the
    whole library.
    """
    norm = os.path.normpath(directory)
    if norm != "/photos" and not norm.startswith("/photos/"):
        raise HTTPException(400, "directory must be under /photos")
    if not _light_index_lock.acquire(blocking=False):
        raise HTTPException(409, "a light index pass is already running")

    cmd = [
        "docker", "compose", "-p", COMPOSE_PROJECT, "-f", COMPOSE_FILE,
        "run", "--rm", "--no-deps", COMPOSE_SERVICE,
        "index", norm, "--no-colors", "--no-geocode",
    ]

    async def gen():
        try:
            async for chunk in _stream_subprocess(cmd, cwd=REPO_DIR, env=os.environ.copy()):
                yield chunk
        finally:
            _light_index_lock.release()

    return StreamingResponse(gen(), media_type="text/event-stream")


def _replica_sync_script() -> str:
    """Path to sync-replica.sh — env override or repo-root default."""
    env = os.environ.get("PHOTOSEARCH_REPLICA_SYNC_SCRIPT")
    if env:
        return env
    return str(Path(__file__).resolve().parent.parent / "sync-replica.sh")


def run_replica_sync_blocking(timeout: int = 1800) -> None:
    """Run sync-replica.sh to completion. Raises on failure.

    A blocking SIBLING of the /api/admin/replica-sync SSE endpoint, not a
    refactor of it: that endpoint streams output line-by-line via
    _stream_subprocess (async), so it has no blocking invocation to share.
    The genuinely shared unit is _replica_sync_script(), which both use.

    Callers are off the event loop (the maintenance pre-flight runs in the
    sweep's worker thread), so blocking here is fine.

    Takes _op_lock like every other admin op: this runs sync-replica.sh, which
    ATOMICALLY SWAPS the whole DB file. An unguarded swap could race a manual
    Sync-from-NAS or a Restart. Raises RuntimeError rather than queueing --
    an aborted sweep is cheap; a corrupted swap is not.
    """
    script = _replica_sync_script()
    if not Path(script).exists():
        raise FileNotFoundError(f"sync script not found: {script}")

    if not _op_lock.acquire(blocking=False):
        raise RuntimeError(
            "another admin operation is in progress; retry when it finishes")
    try:
        try:
            subprocess.run(
                ["bash", script],
                env=os.environ.copy(),
                check=True, capture_output=True, timeout=timeout,
            )
        except subprocess.CalledProcessError as e:
            # capture_output=True discards stderr into the exception, but
            # CalledProcessError's default message is just "returned non-zero
            # exit status N" — surface a stderr tail so the pre-flight's
            # wrapped error (web.py) actually says WHY the sync failed.
            stderr = e.stderr or b""
            if isinstance(stderr, bytes):
                stderr = stderr.decode(errors="replace")
            tail = stderr[-500:]
            raise RuntimeError(
                f"{script} failed (exit {e.returncode}): {tail}"
            ) from e
    finally:
        # finally, so a failed sync can't wedge every future admin op.
        _op_lock.release()


@router.get("/replica-status")
def admin_replica_status():
    """Replica freshness for the /status card (M26a).

    Reports the local replica's photo count + last-sync time (DB file mtime),
    and — if PHOTOSEARCH_NAS_URL is set — the source NAS's count so the UI can
    show drift. `replica_mode` is true when this instance proxies images from a
    NAS (i.e. it's running off a replica, not on the NAS itself).
    """
    import time
    nas_url = (os.environ.get("PHOTOSEARCH_NAS_URL") or "").rstrip("/")
    db_path = os.environ.get("PHOTOSEARCH_DB", "photo_index.db")

    local_count = None
    last_sync = None
    try:
        from .db import PhotoDB
        with PhotoDB(db_path) as db:
            local_count = db.conn.execute("SELECT COUNT(*) AS n FROM photos").fetchone()["n"]
        mtime = os.path.getmtime(db_path)
        last_sync = {
            "epoch": int(mtime),
            "age_seconds": int(time.time() - mtime),
        }
    except Exception as e:
        logger.warning("replica-status local read failed: %s", e)

    nas_count = None
    if nas_url:
        try:
            import urllib.request
            from .request_intent import outbound_headers
            # The fingerprint is one indexed COUNT; /api/stats is every
            # library counter (12.5 s cold on the NAS, 2026-10-09).
            req = urllib.request.Request(
                f"{nas_url}/api/admin/maintenance-fingerprint",
                headers=outbound_headers(
                    "Compare photo counts with the NAS (replica status)"))
            with urllib.request.urlopen(req, timeout=8) as r:
                nas_count = json.loads(r.read()).get("photo_count")
        except Exception as e:
            logger.info("replica-status NAS reach failed: %s", e)

    return {
        "replica_mode": bool(nas_url),
        "nas_url": nas_url or None,
        "db_path": db_path,
        "local_photos": local_count,
        "nas_photos": nas_count,
        "drift": (nas_count - local_count)
                 if (nas_count is not None and local_count is not None) else None,
        "last_sync": last_sync,
        "sync_script": _replica_sync_script(),
    }


@router.get("/maintenance-fingerprint")
def admin_maintenance_fingerprint():
    """Photo-index fingerprint + per-stage watermarks. Cheap — two indexed
    queries (~7ms on 150k photos), unlike /api/stats' full COUNT scans.

    Serves two consumers: the replica's pre-flight guard before a push, and the
    NAS-vs-replica drift panel on /status.
    """
    from .db import PhotoDB
    from .maintenance_sync import photo_fingerprint

    db_path = os.environ.get("PHOTOSEARCH_DB", "photo_index.db")
    with PhotoDB(db_path) as db:
        fp = photo_fingerprint(db)
        runs = db.get_maintenance_runs()

    return {
        "photo_count": fp["photo_count"],
        "photo_max_id": fp["photo_max_id"],
        "stages": {
            name: {
                "last_run_at": r["last_run_at"],
                "source": r["source"],
                "applied": r["applied"],
            }
            for name, r in runs.items()
        },
        "replica_mode": bool((os.environ.get("PHOTOSEARCH_NAS_URL") or "").strip()),
    }


@router.get("/maintenance-nas-fingerprint")
def admin_maintenance_nas_fingerprint():
    """Proxy the NAS's own /maintenance-fingerprint for the drift panel (Task 10).

    The browser can't reach the NAS directly (CORS / tailnet), so this host
    fetches on its behalf — mirrors admin_workers_queue_status's proxy shape.
    Like that endpoint, a failure comes back as a normal 200 with an `error`
    field rather than a non-2xx status, so the frontend's `fetch(...).then(r
    => r.json())` chain doesn't need special-casing for HTTP error responses.
    """
    nas = (os.environ.get("PHOTOSEARCH_NAS_URL") or "").rstrip("/")
    if not nas:
        return {"error": "not in replica mode", "stages": {}}
    import requests
    try:
        from .request_intent import outbound_headers
        r = requests.get(f"{nas}/api/admin/maintenance-fingerprint", timeout=10,
                         headers=outbound_headers(
                             "Read the NAS maintenance fingerprint"))
        r.raise_for_status()
        return r.json()
    except requests.RequestException as exc:
        return {"error": f"could not reach NAS: {exc}", "stages": {}}


@router.post("/maintenance-apply")
def admin_maintenance_apply(payload: dict):
    """Receive replica-computed maintenance results (the transfer path).

    Only 'transfer' stages arrive here; 'trigger' stages are a separate call to
    this host's own maintenance-sweep. Applies in ONE transaction so a failure
    can't leave half-replaced stacks.
    """
    from .db import PhotoDB
    from .maintenance_sync import fingerprints_match, photo_fingerprint, push_mode

    db_path = os.environ.get("PHOTOSEARCH_DB", "photo_index.db")
    remote_fp = payload.get("fingerprint") or {}
    stages = payload.get("stages") or {}
    applied = {}

    with PhotoDB(db_path) as db:
        local_fp = photo_fingerprint(db)
        if not fingerprints_match(local_fp, remote_fp):
            # The photo index moved under the replica (e.g. the nightly ingest
            # landed mid-run). Its results describe a different library, so
            # reject the WHOLE request rather than applying part of it.
            raise HTTPException(status_code=409, detail={
                "error": "fingerprint_mismatch",
                "local": local_fp,
                "remote": remote_fp,
            })

        # Validate stage names BEFORE opening the transaction so an unknown name
        # (client typo, or a newer replica naming a stage this build doesn't
        # know) is a clean 400, not a ValueError raised mid-transaction that
        # surfaces as an unhelpful 500.
        for name in stages:
            try:
                push_mode(name)
            except ValueError:
                raise HTTPException(status_code=400, detail={
                    "error": "unknown_stage",
                    "stage": name,
                    "message": f"unknown maintenance stage: {name!r}",
                })

        runs = db.get_maintenance_runs()
        try:
            db.conn.execute("BEGIN IMMEDIATE")
            for name, info in stages.items():
                if push_mode(name) != "transfer":
                    applied[name] = {"status": "skipped", "reason": "not_transfer_mode"}
                    continue

                incoming = info.get("last_run_at") or ""
                existing = (runs.get(name) or {}).get("last_run_at") or ""
                if existing and incoming <= existing:
                    # ISO8601 UTC strings sort lexicographically == chronologically.
                    applied[name] = {"status": "skipped", "reason": "nas_fresher"}
                    continue

                if name == "stacking":
                    rows = payload.get("stacking")
                    if rows is None:
                        # Distinguish "replica found zero stacks" ([] - a
                        # legitimate full-replace-with-nothing) from "no
                        # stacking payload was sent at all" (missing/None -
                        # a client bug that would otherwise silently wipe
                        # every stack on the NAS).
                        raise HTTPException(status_code=400, detail={
                            "error": "stacking_payload_missing",
                            "message": "stages included 'stacking' but no "
                                       "stacking payload was sent; refusing "
                                       "to wipe the NAS's stacks. Send [] to "
                                       "mean 'zero stacks computed'.",
                        })
                    # Full replace: stacking is a full re-detect, so replace is
                    # its natural semantics. stack_members cascades on delete.
                    db.conn.execute("DELETE FROM photo_stacks")
                    for stack in rows:
                        cur = db.conn.execute("INSERT INTO photo_stacks DEFAULT VALUES")
                        stack_id = cur.lastrowid
                        for member in stack.get("members") or []:
                            db.conn.execute(
                                "INSERT INTO stack_members (stack_id, photo_id, is_top) "
                                "VALUES (?, ?, ?)",
                                (stack_id, member["photo_id"], int(member.get("is_top", 0))),
                            )
                    applied[name] = {"status": "applied", "stacks": len(rows)}

                # commit=False: stamp inside the SAME transaction that replaced
                # the stacks, so a rollback can't leave a watermark claiming
                # work that didn't land.
                db.record_maintenance_run(
                    stage=name,
                    last_run_at=incoming,
                    photo_count=local_fp["photo_count"],
                    photo_max_id=local_fp["photo_max_id"],
                    applied=applied.get(name, {}).get("stacks"),
                    source="replica",
                    commit=False,
                )
            db.conn.commit()
        except Exception:
            db.conn.rollback()
            raise

    return {"applied": applied}


# A face-state file is ~9 MB at 260k faces. The cap only exists so a
# misdirected upload can't fill the NAS's /tmp.
_FACE_STATE_MAX_BYTES = 512 * 1024 * 1024


@router.post("/maintenance-apply-face-state")
async def admin_maintenance_apply_face_state(request: Request):
    """Receive a replica-computed face-state file (the face_state push mode).

    The body is the raw SQLite file from face_state.export_face_state; its
    face_state_meta table carries the photo fingerprint and the per-stage
    watermarks. Streamed to a temp file, then applied in ONE transaction that
    also stamps the watermarks, so a failure can't claim work that didn't land.
    """
    import tempfile
    from starlette.concurrency import run_in_threadpool

    fd, path = tempfile.mkstemp(suffix=".face-state.db")
    try:
        size = 0
        with os.fdopen(fd, "wb") as fh:
            async for chunk in request.stream():
                size += len(chunk)
                if size > _FACE_STATE_MAX_BYTES:
                    raise HTTPException(status_code=413, detail={
                        "error": "face_state_too_large",
                        "max_bytes": _FACE_STATE_MAX_BYTES,
                    })
                fh.write(chunk)
        return await run_in_threadpool(_apply_face_state_file, path)
    finally:
        for suffix in ("", "-journal"):
            try:
                os.remove(path + suffix)
            except OSError:
                pass


def _apply_face_state_file(path: str) -> dict:
    from .db import PhotoDB
    from .face_state import apply_face_state, read_meta
    from .maintenance_sync import fingerprints_match, photo_fingerprint, push_mode

    try:
        meta = read_meta(path)
    except ValueError as e:
        raise HTTPException(status_code=400, detail={
            "error": "bad_face_state_file", "message": str(e)})
    stages = meta.get("stages") or {}
    if not stages:
        raise HTTPException(status_code=400, detail={
            "error": "no_stages", "message": "face-state file names no stages"})
    for name in stages:
        try:
            mode = push_mode(name)
        except ValueError:
            raise HTTPException(status_code=400, detail={
                "error": "unknown_stage", "stage": name,
                "message": f"unknown maintenance stage: {name!r}"})
        if mode != "face_state":
            raise HTTPException(status_code=400, detail={
                "error": "not_face_state_mode", "stage": name,
                "message": f"{name!r} is a {mode} stage, not a face_state one"})

    db_path = os.environ.get("PHOTOSEARCH_DB", "photo_index.db")
    applied: dict = {}
    with PhotoDB(db_path) as db:
        local_fp = photo_fingerprint(db)
        remote_fp = meta.get("fingerprint") or {}
        if not fingerprints_match(local_fp, remote_fp):
            raise HTTPException(status_code=409, detail={
                "error": "fingerprint_mismatch",
                "local": local_fp,
                "remote": remote_fp,
            })

        runs = db.get_maintenance_runs()
        fresh = {}
        for name, info in stages.items():
            incoming = (info or {}).get("last_run_at") or ""
            existing = (runs.get(name) or {}).get("last_run_at") or ""
            if existing and incoming <= existing:
                # ISO8601 UTC strings sort lexicographically == chronologically.
                applied[name] = {"status": "skipped", "reason": "nas_fresher"}
            else:
                fresh[name] = incoming
        if not fresh:
            return {"applied": applied}

        # Only apply what the replica actually recomputed. A recluster-only run
        # left persons as they were at sync time, so filling them would re-apply
        # a label someone cleared on the NAS since. A match-only run didn't
        # renumber, so copying its (sync-time) cluster ids would revert any
        # split or merge made on the NAS since.
        reclustered = "recluster" in fresh
        matched = "match_faces" in fresh

        def stamp(summary):
            for name, ts in fresh.items():
                db.record_maintenance_run(
                    stage=name,
                    last_run_at=ts,
                    photo_count=local_fp["photo_count"],
                    photo_max_id=local_fp["photo_max_id"],
                    applied=summary["persons"] if name == "match_faces" else summary["clusters"],
                    source="replica",
                    commit=False,
                )

        summary = apply_face_state(
            db, path,
            apply_persons=matched,
            apply_clusters=reclustered,
            renumbered=reclustered,
            before_commit=stamp,
        )

    for name in fresh:
        entry = {"status": "applied"}
        if name == "match_faces":
            entry["persons"] = summary["persons"]
        else:
            entry.update(clusters=summary["clusters"],
                         cleared_absent=summary["cleared_absent"],
                         ignored_before=summary["ignored_before"],
                         ignored_after=summary["ignored_after"])
        applied[name] = entry
    return {"applied": applied}


@router.get("/maintenance-push-status")
def admin_maintenance_push_status():
    """Last/current replica->NAS push. Backs the Retry affordance."""
    from . import web
    with web._push_lock:
        return dict(web._push_status)


@router.post("/replica-sync")
async def admin_replica_sync():
    """`bash sync-replica.sh` — SSE stream of a fresh replica pull (M26a).

    Pulls a consistent DB snapshot from the NAS (dump-db + cat-stream, atomic
    swap) so local search reflects the latest ingest. Requires ssh access to
    the NAS from this machine (replica mode is meant for a native local run).
    Thumbnails are not mirrored — image routes lazily proxy them from the NAS.
    """
    if not _op_lock.acquire(blocking=False):
        raise HTTPException(409, "another admin operation is in progress")

    script = _replica_sync_script()
    if not Path(script).exists():
        _op_lock.release()
        raise HTTPException(404, f"sync script not found: {script}")
    cmd = ["bash", script]

    async def gen():
        try:
            async for chunk in _stream_subprocess(cmd, env=os.environ.copy()):
                yield chunk
        finally:
            _op_lock.release()

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/restart-mcp")
async def admin_restart_mcp():
    """`docker compose up -d --force-recreate --no-deps photosearch-mcp` — SSE.

    Recreates the MCP sibling container. It reuses the photosearch image, so
    it needs no build of its own — but after the shared image is rebuilt (the
    Build button), the MCP container keeps running the *old* image until it's
    recreated. This is that recreate.

    Unlike /restart, no helper container is needed: we're recreating a
    DIFFERENT container from the one serving this request, so the compose
    subprocess isn't in the PID namespace being torn down — a plain streamed
    subprocess completes normally.

    --force-recreate because the image tag (photosearch-photosearch) is
    unchanged after a rebuild, so compose otherwise sees no config change and
    skips the swap. --no-deps so it doesn't drag photosearch/ollama along.
    """
    if _deploy_mode() == "native":
        raise HTTPException(
            400, "no MCP sibling container in native/local-replica mode",
        )
    if not _op_lock.acquire(blocking=False):
        raise HTTPException(409, "another admin operation is in progress")

    cmd = [
        "docker", "compose", "-p", COMPOSE_PROJECT, "-f", COMPOSE_FILE,
        "up", "-d", "--force-recreate", "--no-deps", MCP_SERVICE,
    ]

    async def gen():
        try:
            async for chunk in _stream_subprocess(cmd, cwd=REPO_DIR, env=os.environ.copy()):
                yield chunk
        finally:
            _op_lock.release()

    return StreamingResponse(gen(), media_type="text/event-stream")


def _restart_native():
    """Restart the local-replica process by re-execing it.

    The replica runs `cli.py serve` as a single uvicorn process (no docker, no
    workers), so the clean way to apply pulled Python changes is to replace the
    process image with the same argv+env. We do it from a daemon thread after a
    short delay so the HTTP response flushes first — the client then sees the
    listening socket drop (same UX as the docker swap) and auto-polls /version.
    """
    if not _op_lock.acquire(blocking=False):
        raise HTTPException(409, "another admin operation is in progress")
    try:
        import sys
        import time

        argv = [sys.executable] + sys.argv

        def _reexec():
            time.sleep(0.8)  # let the JSON response flush to the client
            logger.info("native restart: re-exec %s", " ".join(argv))
            try:
                os.execv(sys.executable, argv)
            except Exception as e:  # pragma: no cover — exec rarely returns
                logger.error("native restart re-exec failed: %s", e)

        threading.Thread(target=_reexec, daemon=True).start()
        return {
            "ok": True,
            "note": "restarting local replica (process re-exec) — this "
                    "connection will drop for a few seconds; the page auto-polls "
                    "for the new process.",
        }
    finally:
        _op_lock.release()


@router.post("/restart")
def admin_restart():
    """Restart the running app to apply pulled code.

    Native (local-replica) mode re-execs the `cli.py serve` process — see
    `_restart_native`. Docker (NAS) mode does the helper-container swap below.

    Docker path: trigger `docker compose up -d --no-deps photosearch
    photosearch-mcp` via a *separate* helper container so the compose process
    survives this container's death. The MCP sibling runs the same image, so it
    rides along: compose recreates each container whose image changed (a fresh
    build) and leaves it alone otherwise. Restarting only photosearch left the
    MCP server a build behind whenever nobody clicked Restart MCP.

    Why a helper container instead of in-process subprocess: when compose
    SIGKILLs the running photosearch container after stop_grace_period, every
    process inside that container's PID namespace dies — including the
    subprocess that's running compose itself. That happens BETWEEN "old
    container died" and "start new container", leaving the new container
    stranded in Created state. setsid/nohup don't help — they're in the same
    PID namespace. A separate `docker run` container has its own lifecycle.

    Also extends active worker claims by 15 minutes before triggering the
    helper, so workers' in-flight batches survive the swap gap even if
    `renew-claim` calls 503/timeout during the brief downtime.

    --no-deps is required: without it, compose follows depends_on and tries to
    ensure ollama (and other deps) are also up. If those containers were
    created with different project labels, compose decides it needs to create
    them and hits a name conflict on `photosearch-ollama` etc.

    Returns immediately after launching the helper. The container then dies
    as docker swaps it for the fresh one, so the client sees a connection
    drop — that's expected.
    """
    if _deploy_mode() == "native":
        return _restart_native()
    if not _op_lock.acquire(blocking=False):
        raise HTTPException(409, "another admin operation is in progress")
    try:
        # Extend active claims so workers' in-flight batches survive the
        # restart gap. Best-effort: if the DB import or write fails we still
        # proceed with the restart — the worker would just lose some claims.
        extended = 0
        try:
            from .db import PhotoDB
            db_path = os.environ.get("PHOTOSEARCH_DB", "/data/photo_index.db")
            with PhotoDB(db_path) as db:
                cur = db.conn.execute(
                    "UPDATE worker_claims "
                    "SET expires_at = datetime('now', '+15 minutes') "
                    "WHERE expires_at > datetime('now')"
                )
                extended = cur.rowcount
                db.conn.commit()
        except Exception as e:
            logger.warning("claim TTL extension before restart failed: %s", e)

        # Launch helper: `docker run --rm -d docker:cli compose up -d ...`.
        # --detach so this `docker run` returns as soon as the helper is
        #   started (we don't want to wait for the swap to complete, and
        #   we can't anyway — we'd get killed mid-wait).
        # --rm so the helper container removes itself when compose finishes.
        # We mount docker.sock + the host repo, then run compose inside it.
        helper_cmd = [
            "docker", "run", "--rm", "--detach",
            "--name", "photosearch-restart-helper",
            "-v", "/var/run/docker.sock:/var/run/docker.sock",
            "-v", f"{HOST_REPO_DIR}:/repo",
            "-w", "/repo",
            "docker:cli",
            "compose", "-p", COMPOSE_PROJECT, "-f", "docker-compose.nas.yml",
            "up", "-d", "--no-deps", COMPOSE_SERVICE, MCP_SERVICE,
        ]
        try:
            r = subprocess.run(helper_cmd, capture_output=True, text=True, timeout=30)
        except FileNotFoundError:
            raise HTTPException(500, "docker CLI not installed in this image")
        if r.returncode != 0:
            err = r.stderr.strip() or r.stdout.strip()
            # If a previous helper got wedged (name conflict), surface a
            # clear hint about it — clean up and retry are both manual.
            if "is already in use by container" in err:
                err += " — run `docker rm -f photosearch-restart-helper` and retry"
            raise HTTPException(500, f"restart helper launch failed: {err}")

        helper_id = r.stdout.strip()[:12]
        note = (f"restart helper {helper_id} launched in detached container; "
                "expect a connection drop while the swap completes")
        if extended:
            note += f" — extended TTL on {extended} active claim(s) to ride out the gap"
        return {"ok": True, "note": note, "helper_container": helper_id}
    finally:
        _op_lock.release()


# ---------------------------------------------------------------------------
# Re-run index passes (M28) — image-view "re-run this pass" + bulk re-queue.
# Compute on the desktop (LM Studio / GPU), write authoritative to the NAS,
# mirror the touched rows into the local replica DB. See photosearch/rerun.py.
# ---------------------------------------------------------------------------

from pydantic import BaseModel  # noqa: E402


class RerunRequest(BaseModel):
    photo_ids: list[int]
    passes: list[str]
    mode: str = "sync"  # "sync" = compute now in-process; "queue" = re-queue for the fleet


class MirrorRequest(BaseModel):
    photo_ids: list[int]


@router.post("/rerun-passes")
def admin_rerun_passes(req: RerunRequest):
    """Re-run index passes on specific photos.

    mode='sync'  — compute each (photo, pass) here via LM Studio / local models,
                   submit to the NAS, and mirror the result into the local DB.
                   Instant feedback; best for one photo from the image view.
    mode='queue' — clear the (photo, pass) state on the NAS so the worker fleet
                   re-processes it (poll /rerun-passes mirror or /mirror-photos
                   to pull results once a worker finishes).
    """
    from . import rerun
    if not req.photo_ids:
        raise HTTPException(400, "photo_ids is required (explicit scoping)")
    bad = [p for p in req.passes if p not in rerun.ALL_PASSES]
    if bad:
        raise HTTPException(400, f"unknown pass type(s): {', '.join(bad)}")
    if not req.passes:
        raise HTTPException(400, "passes is required")

    if req.mode == "queue":
        try:
            return {"mode": "queue", "result": rerun.requeue_passes(req.photo_ids, req.passes)}
        except Exception as e:
            raise HTTPException(500, f"re-queue failed: {e}")

    if req.mode != "sync":
        raise HTTPException(400, "mode must be 'sync' or 'queue'")

    # sync — compute each pass for each photo in dependency order (describe
    # before the text passes that read its output).
    order = [p for p in rerun.ALL_PASSES if p in req.passes]
    from . import web
    results, errors = [], []
    with web._get_db() as db:
        for pid in req.photo_ids:
            for pass_type in order:
                try:
                    results.append(rerun.run_pass_sync(db, pid, pass_type))
                except Exception as e:
                    errors.append({"photo_id": pid, "pass": pass_type, "error": str(e)})
    return {"mode": "sync", "results": results, "errors": errors}


# ---------------------------------------------------------------------------
# Local Topaz upscaling (M30) — image-view "upscale this photo". Runs the
# Topaz Photo AI CLI on THIS machine (never the Topaz cloud API) and writes the
# result to a standalone export tree. See photosearch/upscale.py.
# ---------------------------------------------------------------------------


class UpscaleRequest(BaseModel):
    photo_ids: list[int]
    # None = let Topaz Autopilot choose (and never touch the user's settings).
    # Any decimal in [1.05, 6]: the planner asks for exactly the factor a
    # plan needs rather than rounding up to a whole number.
    scale: Optional[float] = None
    enhancements: list[str] = ["upscale"]
    # None = Autopilot's own pick (usually "High Fidelity V2").
    model: Optional[str] = None
    # True replaces Autopilot's settings rather than merging into them, which
    # is what stops its "Sharpen Strong" from riding along and adding halos.
    override: bool = False
    # Topaz has no working strength control, so this blends the result
    # toward a plain resize afterward. 1.0 = full Topaz. 0.25 is the
    # default because full strength visibly over-synthesizes texture on
    # detailed natural subjects (rock, scree, foliage).
    strength: float = 0.25
    overwrite: bool = False


@router.post("/upscale-photo")
def admin_upscale_photo(req: UpscaleRequest):
    """Upscale photos locally with Topaz Photo AI into the export tree.

    Synchronous: a 2x upscale runs ~20-30s per photo, so this is sized for the
    image view's one-photo-at-a-time use, not bulk work.
    """
    from . import upscale, web

    if not req.photo_ids:
        raise HTTPException(400, "photo_ids is required (explicit scoping)")
    # A RANGE, not membership in SCALES — those are only the UI presets. Topaz
    # takes arbitrary decimals, and /split asks for the exact factor a plan
    # needs (1.3, 2.1, ...). This check was left as a membership test when the
    # rest moved to a range, which rejected every non-preset factor.
    if req.scale is not None and not (
            upscale.MIN_SCALE <= req.scale <= upscale.MAX_SCALE):
        raise HTTPException(
            400, f"scale must be between {upscale.MIN_SCALE} and "
                 f"{upscale.MAX_SCALE}, or null for auto")
    bad = [e for e in req.enhancements if e not in upscale.ENHANCEMENTS]
    if bad:
        raise HTTPException(400, f"unknown enhancement(s): {', '.join(bad)}")
    if not req.enhancements:
        raise HTTPException(400, "at least one enhancement is required")

    try:
        upscale.cli_path()
    except upscale.TopazError as e:
        # 503, not 500: the service is fine, the local Topaz install isn't.
        raise HTTPException(503, str(e))

    results, errors = [], []
    with web._get_db() as db:
        for pid in req.photo_ids:
            try:
                results.append(upscale.upscale_photo(
                    db, pid, scale=req.scale,
                    enhancements=tuple(req.enhancements),
                    model=req.model, override=req.override,
                    strength=req.strength,
                    overwrite=req.overwrite))
            except Exception as e:
                errors.append({"photo_id": pid, "error": str(e)})
    root = upscale.export_root()
    return {"results": results, "errors": errors,
            "export_dir": str(root),
            "export_dir_windows": upscale.to_windows_path(str(root))}


class SplitExportRequest(BaseModel):
    photo_id: int
    pw: float
    ph: float
    cols: int
    rows: int
    gutter: float = 0.5
    mode: str = "window"
    sx: float = 0.0
    sy: float = 0.0
    source_path: Optional[str] = None   # a prior Topaz export, when upscaled
    fmt: str = "jpg"
    quality: int = 95
    overwrite: bool = False


@router.post("/split-export")
def admin_split_export(req: SplitExportRequest):
    """Write one borderless panel file per sheet, plus a manifest.

    Synchronous: a 6-panel export off a 200 MP source takes a few seconds, and
    it is a deliberate one-at-a-time action rather than a batch job.
    """
    from . import split_export, web

    with web._get_db() as db:
        try:
            return split_export.export_panels(
                db, req.photo_id, pw=req.pw, ph=req.ph,
                cols=req.cols, rows=req.rows, gutter=req.gutter,
                mode=req.mode, sx=req.sx, sy=req.sy,
                source_path=req.source_path, fmt=req.fmt,
                quality=req.quality, overwrite=req.overwrite)
        except ValueError as e:
            raise HTTPException(404, str(e))
        except split_export.SplitError as e:
            raise HTTPException(400, str(e))


@router.get("/upscaled-list")
def admin_upscaled_list(photo_id: int):
    """Prior exports for one photo, so the modal can show them on load instead
    of only after a fresh run."""
    from . import upscale, web

    with web._get_db() as db:
        try:
            return {"photo_id": photo_id, "exports": upscale.list_exports(db, photo_id)}
        except ValueError as e:
            raise HTTPException(404, str(e))


@router.get("/upscaled-file")
def admin_upscaled_file(path: str):
    """Serve one exported file so the UI can link to it.

    Chrome refuses to navigate to a ``file://`` URL from an http page, so a
    plain link to the Windows path is inert. Serving the bytes from this origin
    is what actually makes "click to view the result" work.

    Confined to the export tree: ``path`` is fully resolved and must land under
    ``export_root()``, so symlinks and ``..`` cannot escape it.
    """
    from . import upscale

    root = upscale.export_root().resolve()
    try:
        target = Path(path).resolve()
    except OSError:
        raise HTTPException(400, "invalid path")
    if not (target == root or root in target.parents):
        raise HTTPException(403, "path is outside the export directory")
    if not target.is_file():
        raise HTTPException(404, "file not found")

    ext = target.suffix.lower()
    media = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
             ".tif": "image/tiff", ".tiff": "image/tiff",
             ".dng": "image/x-adobe-dng"}.get(ext, "application/octet-stream")
    return FileResponse(str(target), media_type=media,
                        headers={"Cache-Control": "no-cache"})


@router.post("/mirror-photos")
def admin_mirror_photos(req: MirrorRequest):
    """Pull authoritative fields for the given photos from the NAS into the
    local replica DB (used to refresh after a queued re-run completes)."""
    from . import rerun, web
    if not req.photo_ids:
        raise HTTPException(400, "photo_ids is required")
    with web._get_db() as db:
        return rerun.mirror_photos(db, req.photo_ids)


# ---------------------------------------------------------------------------
# Worker fleet control (M28) — launch/stop/inspect the native worker fleet from
# /status. Workers point at the authoritative server (NAS in replica mode) and
# compute locally; LM Studio role models are passed through from this process's
# env (with sensible defaults when an OpenAI-compatible backend is configured).
# ---------------------------------------------------------------------------

# Fleet name so /status-launched workers are managed as their own group, leaving
# any hand-launched fleet untouched.
_UI_FLEET_NAME = "ui"


class WorkersStartRequest(BaseModel):
    passes: list[str]
    count: int = 3  # workers per launch (owner's default since 2026-10-03)
    collection: int | None = None  # optional: scope the fleet to one collection
    # optional: scope the fleet to a structured filter set (date range, people,
    # location, quality/aesthetic, camera, tags) — mutually exclusive with
    # `collection`. Resolved server-side to a photo-id set.
    filters: dict | None = None
    # optional: scope the fleet to one directory, passed straight through as
    # run-workers.sh's `-d`. This is the batch case (M "ingest batch" Task 6).
    # It must be the absolute /photos/... form and never the photo root —
    # `-d /photos` 404s, because get_directory_photo_ids strips the root
    # prefix and the empty remainder matches no relative DB path.
    directory: str | None = None
    # Keep polling when every queue runs dry. Default False matches the CLI:
    # a pass retires when empty and the fleet exits, so it stops holding the
    # NAS write lock once the backlog is gone.
    stay_alive: bool = False
    # Drain each pass fully before the next, in the order given (the default),
    # instead of round-robining a batch at a time.
    sequential: bool = True

    # The three scope kinds (collection / filters / directory) are mutually
    # exclusive — `cli.py worker` enforces the same rule, and sending two
    # would silently pick whichever the shell script happened to read last,
    # which is the sort of thing that runs a whole-library pass when a
    # folder was meant. This used to be a `@model_validator`, but a pydantic
    # validator raises before the handler ever runs (FastAPI turns it into a
    # bare 422), which made `admin_workers_start`'s own explicit 400 check
    # below dead code. Enforced in the handler instead, so callers get the
    # clear 400 message.


# filters-dict key → run-workers.sh flag. `people` fans out to repeated
# --person; everything else is a single scalar flag.
_FILTER_FLAG = {
    "date_from": "--from",
    "date_to": "--to",
    "location": "--location",
    "min_quality": "--min-quality",
    "min_aesthetic": "--min-aesthetic",
    "camera": "--camera",
    "category": "--category",
    "visual_tag": "--visual-tag",
    "keyword": "--keyword",
    "style_tag": "--style-tag",
}


def _filters_to_worker_flags(filters: dict) -> list[str]:
    """Turn a structured filter dict into run-workers.sh CLI flags.

    A key this does not know maps to nothing — `admin_workers_start` refuses
    a non-empty filter dict that yields no flags, so an unknown key can never
    turn into a whole-library fleet."""
    flags: list[str] = []
    # Batch catch-up: every photo in an unfinished ingest batch. A boolean
    # flag, resolved server-side (worker_api._resolve_scope_ids).
    if filters.get("catchup"):
        flags.append("--catchup")
    for name in filters.get("people") or []:
        name = str(name).strip()
        if name:
            flags += ["--person", name]
    for key, flag in _FILTER_FLAG.items():
        val = filters.get(key)
        if val is None:
            continue
        val = str(val).strip()
        if val:
            flags += [flag, val]
    return flags


def _run_workers_script() -> str:
    return str(Path(_native_repo_dir()) / "run-workers.sh")


def _fleet_server_url() -> str:
    """Authoritative server the fleet submits to — the NAS in replica mode,
    else this host's own server."""
    nas = (os.environ.get("PHOTOSEARCH_NAS_URL") or "").rstrip("/")
    return nas or "http://localhost:8000"


def _fleet_env() -> dict:
    """Env for run-workers.sh — inherits ours, and on LM Studio sets EVERY role
    model explicitly from `rerun.FLEET_ROLE_MODELS` (per-role override:
    PHOTOSEARCH_FLEET_<ROLE>_MODEL).

    Set, not setdefault: this server's own PHOTOSEARCH_LLM_VISUAL_MODEL is for
    rerank_photos and the photobook hero picks, and the fleet used to inherit it
    — and fall back to it for describe/verify/aesthetics too — so every vision
    pass silently ran on whatever that was (qwen2.5-vl-7b, 2026-09-20..28)."""
    from .rerun import FLEET_REASONING_EFFORT, FLEET_ROLE_MODELS, fleet_role_model
    env = os.environ.copy()
    if env.get("PHOTOSEARCH_TEXT_LLM_URL"):
        for role in FLEET_ROLE_MODELS:
            env[f"PHOTOSEARCH_LLM_{role.upper()}_MODEL"] = fleet_role_model(role, env)
        # Same reasoning as the models: the fleet runs the configuration the
        # evals measured, not whatever this server's env happens to hold.
        env["PHOTOSEARCH_LLM_REASONING_EFFORT"] = (
            env.get("PHOTOSEARCH_FLEET_REASONING_EFFORT") or FLEET_REASONING_EFFORT)
    return env


@router.post("/workers/start")
def admin_workers_start_route(req: WorkersStartRequest):
    """HTTP face of `admin_workers_start`. A separate function so the internal
    `_catchup` keyword never becomes a query parameter: FastAPI would expose
    it, and `?_catchup=true` would skip the catch-up guard."""
    return admin_workers_start(req)


def admin_workers_start(req: WorkersStartRequest, *, _catchup: bool = False):
    """Launch a native worker fleet for the given passes (run-workers.sh).

    `_catchup` is for `admin_batch_catchup` only: every other caller is
    refused while a catch-up run is live, because relaunching the `ui` fleet
    kills the catch-up fleet mid-drain.
    """
    from . import rerun
    bad = [p for p in req.passes if p not in rerun.ALL_PASSES]
    if bad:
        raise HTTPException(400, f"unknown pass type(s): {', '.join(bad)}")
    if not req.passes:
        raise HTTPException(400, "passes is required")
    n = max(1, min(int(req.count), 8))
    script = _run_workers_script()
    if not Path(script).exists():
        raise HTTPException(404, f"run-workers.sh not found: {script}")
    # Dependency order regardless of how they were picked: a sequential fleet
    # drains in -p order, and verify after the text passes re-queues them.
    passes = [p for p in rerun.ALL_PASSES if p in req.passes]
    cmd = ["bash", script, "--native", "--name", _UI_FLEET_NAME,
           "-s", _fleet_server_url(), "-p", ",".join(passes), "-n", str(n)]
    filter_flags = _filters_to_worker_flags(req.filters) if req.filters else []
    # Filters that map to no flag would launch the fleet over the WHOLE
    # library — the opposite of what a scoped request asked for.
    if req.filters and not filter_flags:
        raise HTTPException(
            400, "filters given but none map to a worker flag — refusing an unscoped fleet")
    # A partly-known dict is the same hole one key at a time: the unknown key
    # would be dropped and the fleet would run wider than asked.
    unknown = sorted(k for k in (req.filters or {})
                     if k not in _FILTER_FLAG and k not in ("people", "catchup"))
    if unknown:
        raise HTTPException(400, f"unknown filter key(s): {', '.join(unknown)}")
    if "--catchup" in filter_flags and len(filter_flags) > 1:
        raise HTTPException(400, "catchup cannot be combined with other filters")
    # The three scope kinds are mutually exclusive (see WorkersStartRequest) —
    # checked here, not in a pydantic validator, so the response is a clear
    # 400 rather than a bare 422.
    if req.collection is not None and filter_flags:
        raise HTTPException(400, "collection and filters are mutually exclusive")
    if req.directory and filter_flags:
        raise HTTPException(400, "directory and filters are mutually exclusive")
    if req.directory and req.collection is not None:
        raise HTTPException(400, "directory and collection are mutually exclusive")
    if req.collection is not None:
        if req.collection <= 0:
            raise HTTPException(400, "collection must be a positive id")
        cmd += ["-c", str(req.collection)]
    if req.directory:
        cmd += ["-d", req.directory]
    cmd += filter_flags
    if req.stay_alive:
        cmd.append("--stay-alive")
    cmd.append("--sequential" if req.sequential else "--round-robin")
    if not _catchup and _catchup_run_live():
        raise HTTPException(409, "a catch-up fleet is running — stop it first")
    try:
        r = subprocess.run(cmd, cwd=_native_repo_dir(), env=_fleet_env(),
                           capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "worker launch timed out (still starting?)")
    if r.returncode != 0:
        raise HTTPException(500, f"worker launch failed: {(r.stderr or r.stdout)[-500:]}")
    return {"ok": True, "count": n, "passes": req.passes, "collection": req.collection,
            "directory": req.directory,
            "stay_alive": req.stay_alive, "sequential": req.sequential,
            "server": _fleet_server_url(), "output": (r.stdout or "")[-2000:]}


# ---------------------------------------------------------------------------
# Batch advance (M "ingest batch" Task 6) — the ONE action on /batches
# ---------------------------------------------------------------------------
#
# The system is asymmetric and both endpoints below are shaped by it: the NAS
# holds the DB and the photo files and is the sole writer, but has no GPU and
# cannot host a worker fleet. So:
#
#   /batch-advance       runs the NAS-side steps -> must execute against the
#                        NAS's DB. In replica mode it proxies the whole SSE
#                        stream to the NAS rather than writing locally (a
#                        replica write is destroyed by the next
#                        sync-replica.sh, which swaps PHOTOSEARCH_DB whole).
#   /batch-launch-fleet  launches run-workers.sh -> must execute on THIS host
#                        (the one with the GPU), but records its job intent on
#                        the authoritative DB.

class BatchAdvanceRequest(BaseModel):
    batch_id: int
    apply: bool = False


class BatchLaunchFleetRequest(BaseModel):
    batch_id: int
    count: int = 3  # workers per launch (owner's default since 2026-10-03)


def _nas_url() -> str:
    return (os.environ.get("PHOTOSEARCH_NAS_URL") or "").rstrip("/")


def _proxy_sse(url: str, payload: dict):
    """Forward a remote SSE stream verbatim.

    A plain (sync) generator: Starlette iterates those in a threadpool, which
    is what we want for a blocking `requests` stream. Terminal events come
    from the NAS; a transport failure emits our own `fatal` so the client is
    never left waiting on a stream that has already died.
    """
    import requests
    try:
        from .request_intent import outbound_headers
        with requests.post(url, json=payload, stream=True, timeout=(10, 3600),
                           headers=outbound_headers(
                               f"Run {url.split('/api/', 1)[-1]} on the NAS")) as resp:
            if resp.status_code >= 400:
                body = resp.text[:500]
                yield ("event: fatal\ndata: "
                       + json.dumps({"error": f"NAS returned {resp.status_code}: {body}"})
                       + "\n\n")
                return
            for chunk in resp.iter_content(chunk_size=None):
                if chunk:
                    yield chunk.decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001 — surfaced as a terminal event
        yield ("event: fatal\ndata: "
               + json.dumps({"error": f"could not reach authoritative server: {exc}"})
               + "\n\n")


def _load_batch(batch_id: int) -> dict:
    """The batch row from the **authoritative** DB.

    In replica mode that is the NAS: the desktop's DB is a periodically
    synced copy, so a batch registered since the last sync is simply absent
    and this would 404 on a batch that plainly exists. `batch_api` proxies
    the same route, so going through the local endpoint's logic is not an
    option — it would read the local file.
    """
    from . import batch_api, ingest_batches, web
    if _nas_url():
        return batch_api._proxy("GET", f"/api/batches/{batch_id}")["batch"]
    with web._get_db() as db:
        batch = ingest_batches.get_batch(db, batch_id)
    if batch is None:
        raise HTTPException(404, f"no such batch: {batch_id}")
    return batch


def _authoritative_batch_state(batch_id: int) -> dict:
    """Full derived state for a batch, read from whoever owns the DB.

    Replica mode goes to the NAS — which is also what makes the fleet-launch
    decision correct: the replica's worker-pass counts and job rows lag the
    NAS by up to a full sync, so a local read would keep offering a launch
    for passes the fleet is already draining.
    """
    from . import batch_api, web
    from .batch_state import batch_state
    if _nas_url():
        state = batch_api._proxy("GET", f"/api/batches/{batch_id}")
        if state.get("computing") or not state.get("steps"):
            # The NAS's non-blocking cache had nothing memoized and someone
            # else held its lock. Acting on an empty `steps` list would read
            # as "no pass needs queueing" — a wrong answer, not a slow one.
            raise HTTPException(
                503, "the authoritative server is still computing this batch's "
                     "state — try again in a moment")
        return state
    with web._get_db() as db:
        try:
            return batch_state(db, batch_id)
        except ValueError:
            raise HTTPException(404, f"no such batch: {batch_id}")


@router.post("/batch-advance")
async def admin_batch_advance(req: BatchAdvanceRequest):
    """`photosearch batch-advance --batch N [--apply]` — SSE.

    Runs in a throwaway sibling container on the NAS (like ingest-incoming and
    warm-face-crops), because the face-crop warming and stacking passes are
    exactly the kind of long decode loop that must not sit inside the web
    server's process. In native mode with no NAS configured (a dev box) the
    CLI runs as a plain subprocess instead.

    Shares `_ingest_lock` with the other long jobs: two advances of the same
    batch would fight over the same job rows and the same crop cache files.
    """
    nas = _nas_url()
    if nas:
        # Replica mode: the NAS is the sole writer, and sync-replica.sh swaps
        # PHOTOSEARCH_DB wholesale — a local apply would simply vanish.
        return StreamingResponse(
            _proxy_sse(f"{nas}/api/admin/batch-advance",
                       {"batch_id": req.batch_id, "apply": req.apply}),
            media_type="text/event-stream")

    _load_batch(req.batch_id)   # 404 before we take the lock

    if not _ingest_lock.acquire(blocking=False):
        raise HTTPException(409, "another long-running admin job is already active")

    if _deploy_mode() == "docker":
        cmd = [
            "docker", "compose", "-p", COMPOSE_PROJECT, "-f", COMPOSE_FILE,
            "run", "--rm", "--no-deps", COMPOSE_SERVICE,
            "batch-advance", "--batch", str(req.batch_id),
        ]
        cwd = REPO_DIR
    else:
        import sys
        from . import web
        cmd = [sys.executable, "cli.py", "batch-advance",
               "--batch", str(req.batch_id), "--db", web._db_path]
        cwd = _native_repo_dir()
    if req.apply:
        cmd.append("--apply")

    async def gen():
        try:
            async for chunk in _stream_subprocess(cmd, cwd=cwd, env=os.environ.copy()):
                yield chunk
        finally:
            _ingest_lock.release()
            # The run wrote job rows, so the cached /api/batches/{id} body is
            # now wrong for up to its full TTL unless we say so.
            try:
                from . import batch_api
                batch_api._invalidate(batch_api._key(req.batch_id))
            except Exception:  # noqa: BLE001 — never fail a finished stream
                logger.debug("batch memo invalidation failed", exc_info=True)

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.post("/batch-launch-fleet")
def admin_batch_launch_fleet(req: BatchLaunchFleetRequest):
    """Launch a worker fleet for exactly the passes this batch still needs.

    Runs where the GPU is — this host — but records the job intent on the
    **authoritative** DB, so the NAS's own /batches page stops showing those
    passes as `needs_queue` the moment the fleet starts.

    `sequential=True`: the passes have a dependency order (`describe` gates
    three others) and a round-robin fleet would burn claims on passes that
    cannot produce anything yet.
    """
    if _catchup_run_live():
        raise HTTPException(
            409, "a catch-up fleet is running — it already covers this batch")
    if _ui_fleet_alive():
        # A second `run-workers.sh --name ui` would kill the running fleet.
        raise HTTPException(409, "a worker fleet is already running on this machine")

    from . import batch_advance, web
    from .batch_state import WORKER_PASSES, fleet_launch_passes

    script = _run_workers_script()
    if not Path(script).exists():
        raise HTTPException(
            400,
            f"this host cannot launch a worker fleet: run-workers.sh not found "
            f"at {script}. Launch it from the machine with the GPU.")

    nas = _nas_url()
    state = _authoritative_batch_state(req.batch_id)   # 404/502/503 on failure
    batch = state["batch"]

    # `queued` (an unfinished pass with an open job row) or `running` (a live
    # claim) means a fleet is already on this batch. Refusing matters because
    # a second `run-workers.sh --name ui` KILLS the running fleet and starts
    # over, which a double-click or a second open tab would otherwise do
    # silently. A pass that has FINISHED now outranks its own open row and
    # reads `completed`, so a fleet that has exited no longer arms this.
    by_step = {s["step"]: s for s in state.get("steps", [])}
    already = [p for p in WORKER_PASSES
               if by_step.get(p, {}).get("state") in ("queued", "running")]
    if already:
        raise HTTPException(
            409, f"a fleet is already recorded as running for this batch "
                 f"({', '.join(already)}). Stop it first — relaunching would "
                 f"kill the running one.")

    # The whole worker pipeline in one click, not just what is actionable
    # right now: `sequential=True` drains the passes in dependency order, so
    # the description-gated ones ride along even though they are `waiting`.
    passes = fleet_launch_passes(state)
    if not passes:
        raise HTTPException(
            400, "no worker pass needs queueing for this batch — "
                 "the remaining work is NAS-side (use Advance batch) or it is done")

    # `-d` is resolved by the AUTHORITATIVE server's get_directory_photo_ids,
    # so in replica mode the local DB's photo_root is the wrong one to build
    # from (the desktop holds no photos and may have no root at all). Fall
    # back to $PHOTO_ROOT / the container's /photos mount there.
    photo_root = None
    if not nas:
        with web._get_db() as db:
            photo_root = db.photo_root
    try:
        directory = batch_advance.fleet_directory(photo_root, batch["directory"])
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    started = admin_workers_start(WorkersStartRequest(
        passes=passes, count=req.count, directory=directory, sequential=True))

    # Record intent on the authoritative DB. On the replica that is a POST to
    # the NAS; locally it is a direct write. Either way a failure here must
    # not read as "the fleet didn't start" — it did.
    from . import batch_api
    jobs = {"recorded": False, "error": None}
    try:
        if nas:
            batch_api._proxy(
                "POST", f"/api/batches/{req.batch_id}/jobs",
                json_body={"steps": passes,
                           "job_kind": batch_advance.JOB_KIND_FLEET})
        else:
            with web._get_db() as db:
                for p in passes:
                    batch_advance.open_step_job(
                        db, req.batch_id, p, batch_advance.JOB_KIND_FLEET)
        jobs["recorded"] = True
    except Exception as exc:  # noqa: BLE001 — reported, not fatal
        jobs["error"] = getattr(exc, "detail", None) or str(exc)
        logger.warning("batch %s: could not record fleet jobs: %s", req.batch_id, exc)

    try:
        batch_api._invalidate(batch_api._key(req.batch_id))
    except Exception:  # noqa: BLE001
        logger.debug("batch memo invalidation failed", exc_info=True)

    return {**started, "batch_id": req.batch_id, "passes": passes,
            "directory": directory, "jobs": jobs}


# ---------------------------------------------------------------------------
# Batch catch-up (batch catch-up Task 6) — one fleet over every unfinished
# batch, plus a kick of the NAS-side advance.
# ---------------------------------------------------------------------------
#
# The marker (`batch_catchup_runs`) lives on the authoritative DB; every read
# and write goes through batch_api's catch-up route functions, which proxy to
# the NAS in replica mode and touch the local DB otherwise. The fleet itself
# launches on THIS host (the GPU). A second `run-workers.sh --name ui` kills
# the running fleet, so the launch refuses on a live marker or a live `ui`
# pid, and writes the marker BEFORE launching so a double-click sees it.

class BatchCatchupRequest(BaseModel):
    count: int = 3  # workers per launch (owner's default since 2026-10-03)


def _catchup_summary() -> dict:
    """`GET /api/batches/catchup` from the authoritative DB."""
    from . import batch_api
    return batch_api.catchup_summary_endpoint()


def _catchup_run_live() -> dict | None:
    """The live catch-up run marker, or None."""
    from . import batch_api, ingest_batches
    if _nas_url():
        return batch_api._proxy("GET", "/api/batches/catchup").get("run")
    with batch_api._get_db() as db:
        return ingest_batches.live_catchup_run(db)


def _end_catchup_run(reason: str) -> dict | None:
    from . import batch_api
    return batch_api.catchup_end_endpoint(
        batch_api.CatchupEndRequest(reason=reason)).get("run")


def _ui_fleet_alive() -> bool:
    """Is any pid of this host's `ui` fleet alive? (`run-workers.sh --alive`)

    A timeout reads as alive: the answer only gates a launch that would kill
    a running fleet, so "unsure" must refuse."""
    script = _run_workers_script()
    if not Path(script).exists():
        return False
    cmd = ["bash", script, "--native", "--name", _UI_FLEET_NAME, "--alive"]
    try:
        r = subprocess.run(cmd, cwd=_native_repo_dir(), env=os.environ.copy(),
                           capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        logger.warning("run-workers.sh --alive timed out; treating the fleet as alive")
        return True
    return r.returncode == 0


def _kick_catchup_advance() -> dict:
    """Start `batch-catchup --apply` on the authoritative host, detached.

    Never raises: a failure is `{"started": False, "reason": ...}`, because
    the caller has usually already launched a fleet and must say so."""
    from . import batch_api
    try:
        if _nas_url():
            res = batch_api._proxy("POST", "/api/admin/batch-catchup-kick")
            return {"started": bool(res.get("started")), "reason": res.get("reason")}
        if _deploy_mode() == "docker":
            # `run -d`: the sibling container outlives this request.
            cmd = ["docker", "compose", "-p", COMPOSE_PROJECT, "-f", COMPOSE_FILE,
                   "run", "-d", "--rm", "--no-deps", COMPOSE_SERVICE,
                   "batch-catchup", "--apply"]
            r = subprocess.run(cmd, cwd=REPO_DIR, env=os.environ.copy(),
                               capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                return {"started": False,
                        "reason": f"docker compose run failed: "
                                  f"{(r.stderr or r.stdout or '').strip()[-500:]}"}
            return {"started": True, "reason": None}
        import sys
        from . import web
        subprocess.Popen(
            [sys.executable, "cli.py", "batch-catchup", "--apply", "--db", web._db_path],
            cwd=_native_repo_dir(), env=os.environ.copy(),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True)
        return {"started": True, "reason": None}
    except Exception as exc:  # noqa: BLE001 — reported, never raised
        reason = getattr(exc, "detail", None) or str(exc) or type(exc).__name__
        logger.warning("catch-up kick failed: %s", reason)
        return {"started": False, "reason": str(reason)}


@router.post("/batch-catchup")
def admin_batch_catchup(req: BatchCatchupRequest):
    """Launch one catch-up fleet over every unfinished batch, then kick the
    NAS-side advance. See the section comment for the ordering."""
    import socket
    from .batch_state import WORKER_PASSES

    script = _run_workers_script()
    if not Path(script).exists():
        raise HTTPException(
            400,
            f"this host cannot launch a worker fleet: run-workers.sh not found "
            f"at {script}. Launch it from the machine with the GPU.")

    s = _catchup_summary()
    if not s.get("candidates"):
        raise HTTPException(400, "nothing to catch up")
    if s.get("run"):
        raise HTTPException(
            409, f"a catch-up run is already live ({s['run'].get('run_id')}) — "
                 f"stop it first")
    if _ui_fleet_alive():
        raise HTTPException(409, "a worker fleet is already running on this machine")

    status = s.get("status")
    # A stale record (no status, a mid-loop yield, or a batch changed since
    # the check) under-reports: launch the whole pipeline instead.
    if not status or s.get("status_stale"):
        passes = list(WORKER_PASSES)
    else:
        passes = list(status.get("passes_needed") or [])

    fleet = run = None
    if passes:
        from . import batch_api
        run = batch_api.catchup_run_endpoint(batch_api.CatchupRunRequest(
            passes=passes, launched_from=socket.gethostname()))["run"]   # 409 passes through
        try:
            fleet = admin_workers_start(WorkersStartRequest(
                passes=passes, count=req.count, filters={"catchup": True},
                sequential=True), _catchup=True)
        except HTTPException as exc:
            if exc.status_code == 504:
                # "worker launch timed out (still starting?)": the fleet may
                # yet come up. Keep the marker; heartbeat/claim staleness
                # retires it if nothing ever claims.
                raise
            try:
                _end_catchup_run("launch failed")
            except Exception:  # noqa: BLE001 — the launch error is the one to raise
                logger.warning("could not end catch-up marker after a failed launch",
                               exc_info=True)
            raise
        except BaseException:
            try:
                _end_catchup_run("launch failed")
            except Exception:  # noqa: BLE001 — the launch error is the one to raise
                logger.warning("could not end catch-up marker after a failed launch",
                               exc_info=True)
            raise

    return {"fleet": fleet, "run": run, "passes": passes,
            "kick": _kick_catchup_advance()}


@router.post("/batch-catchup-kick")
def admin_batch_catchup_kick():
    """Run the catch-up advance now (replica: on the NAS). Never raises."""
    return _kick_catchup_advance()


@router.post("/workers/stop")
def admin_workers_stop():
    """Stop the /status-launched worker fleet, and end a live catch-up run
    marker (the fleet it described is gone)."""
    script = _run_workers_script()
    if not Path(script).exists():
        raise HTTPException(404, f"run-workers.sh not found: {script}")
    cmd = ["bash", script, "--native", "--name", _UI_FLEET_NAME, "--stop"]
    r = subprocess.run(cmd, cwd=_native_repo_dir(), env=os.environ.copy(),
                       capture_output=True, text=True, timeout=60)
    if r.returncode == 0:
        try:
            _end_catchup_run("stopped")
        except Exception:  # noqa: BLE001 — the stop succeeded; say so
            logger.warning("could not end the catch-up run marker after a stop",
                           exc_info=True)
    return {"ok": r.returncode == 0, "output": ((r.stdout or "") + (r.stderr or ""))[-2000:]}


@router.get("/workers/queue-status")
def admin_workers_queue_status():
    """Worker queue depth + active claims for the **authoritative** server.

    The Workers panel must show the queue the fleet actually pulls from. In
    replica mode that's the NAS (PHOTOSEARCH_NAS_URL) — the local replica DB is
    a fully-processed synced snapshot, so its own /api/worker/status reports ~0
    backlog even while the NAS has thousands of freshly-ingested photos awaiting
    clip/faces/etc. When no NAS is configured this host *is* authoritative, so
    fall through to the local queue.
    """
    nas = (os.environ.get("PHOTOSEARCH_NAS_URL") or "").rstrip("/")
    if nas:
        import requests
        try:
            # /api/worker/status runs per-pass count_unprocessed scans on the
            # NAS; on the N100 those spike past 8s under worker-fleet write load
            # (claim-batch/submit), surfacing a scary "could not reach
            # authoritative server" on the maintenance page for a box that's
            # actually up. This is a 5s background poll, so a generous read
            # timeout is harmless — prefer stale-but-shown over a false error.
            from .request_intent import outbound_headers
            r = requests.get(f"{nas}/api/worker/status", timeout=30,
                             headers=outbound_headers(
                                 "Read the worker queue from the NAS"))
            r.raise_for_status()
            data = r.json()
            data["source"] = nas
            return data
        except requests.RequestException as exc:
            # Surface the failure rather than silently showing local zeros.
            return {"active_claims": [], "queue_depth": {}, "source": nas,
                    "error": f"could not reach authoritative server: {exc}"}
    from .worker_api import worker_status
    data = worker_status()
    data["source"] = "local"
    return data


@router.get("/incoming-status")
def admin_incoming_status():
    """Disposition of everything sitting in /photos/_incoming/, per source.

    The pre-ingest half of the pipeline funnel — what the next `ingest-incoming`
    sweep will do with each file (staged / blocked / companion / other). Cheap:
    extension + a 12-byte magic-byte read, no hashing or EXIF (see
    ``ingest.scan_incoming``), so it's safe to poll from the maintenance page.

    In replica mode _incoming only physically exists on the NAS (the desktop has
    no photo files), so proxy to PHOTOSEARCH_NAS_URL exactly like
    /workers/queue-status.
    """
    nas = (os.environ.get("PHOTOSEARCH_NAS_URL") or "").rstrip("/")
    if nas:
        import requests
        try:
            from .request_intent import outbound_headers
            r = requests.get(f"{nas}/api/admin/incoming-status", timeout=30,
                             headers=outbound_headers(
                                 "Read incoming-file status from the NAS"))
            r.raise_for_status()
            data = r.json()
            data["source"] = nas
            return data
        except requests.RequestException as exc:
            return {"sources": {}, "totals": {}, "exists": False, "source": nas,
                    "error": f"could not reach authoritative server: {exc}"}
    from .ingest import scan_incoming
    root = os.path.join(os.environ.get("PHOTO_ROOT", "/photos"), "_incoming")
    data = scan_incoming(root)
    data["source"] = "local"
    return data


@router.get("/workers/fleet-status")
def admin_workers_fleet_status():
    """Process-level status of the /status-launched fleet (run-workers.sh --status).

    Distinct from /api/worker/status, which reports queue depth + active claims.
    """
    script = _run_workers_script()
    if not Path(script).exists():
        return {"available": False, "output": "run-workers.sh not found"}
    cmd = ["bash", script, "--native", "--name", _UI_FLEET_NAME, "--status"]
    try:
        r = subprocess.run(cmd, cwd=_native_repo_dir(), env=os.environ.copy(),
                           capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return {"available": True, "output": "(status timed out)"}
    return {"available": True, "server": _fleet_server_url(),
            "output": ((r.stdout or "") + (r.stderr or ""))[-4000:]}
