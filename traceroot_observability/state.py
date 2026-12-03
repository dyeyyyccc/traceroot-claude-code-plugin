import json
import os
import fcntl
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from pathlib import Path

STATE_ROOT = Path.home() / ".claude" / "state" / "traceroot"


@dataclass
class SessionState:
    emitted_ask_keys: list = field(default_factory=list)
    git_repo: str | None = None
    git_ref: str | None = None
    snapshots: dict = field(default_factory=dict)  # parent tool_use_id -> snapshot path


def _dir(session_id: str) -> Path:
    d = STATE_ROOT / session_id
    d.mkdir(parents=True, exist_ok=True)
    return d


@contextmanager
def session_lock(session_id: str):
    lock = _dir(session_id) / ".lock"
    fh = open(lock, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        fh.close()


def load_state(session_id: str) -> SessionState:
    f = _dir(session_id) / "state.json"
    if not f.exists():
        return SessionState()
    try:
        data = json.loads(f.read_text())
        # Legacy migration: emitted_turns -> emitted_asks (old name)
        if "emitted_turns" in data and "emitted_asks" not in data:
            data["emitted_asks"] = data.pop("emitted_turns")
        # Migration: emitted_asks (int) -> emitted_ask_keys (list)
        # We can't recover which keys were emitted; risk re-emitting once for
        # mid-flight sessions — acceptable (fail-safe = re-emit, not skip).
        if "emitted_asks" in data and "emitted_ask_keys" not in data:
            data.pop("emitted_asks")
            data["emitted_ask_keys"] = []
        return SessionState(**data)
    except Exception:
        return SessionState()


def save_state(session_id: str, st: SessionState) -> None:
    f = _dir(session_id) / "state.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(st)))
    os.replace(tmp, f)


# A session directory untouched for this long is removed at SessionEnd.
STATE_RETENTION_S = 30 * 24 * 60 * 60


def _last_used(d: Path) -> float:
    """Newest mtime among a session directory and the files directly in it."""
    newest = d.stat().st_mtime
    for child in d.iterdir():
        newest = max(newest, child.stat().st_mtime)
    return newest


def prune_stale_sessions(keep: str = "", max_age_s: float = STATE_RETENTION_S) -> int:
    """
    Delete session directories under STATE_ROOT that have not been touched for
    max_age_s. Nothing else removes them, so without this every session leaves
    its state file, lock and sub-agent transcript copies behind for good.

    Skipped: the `keep` session, anything that is not a directory holding a
    state.json or .lock (so a mis-set STATE_ROOT cannot delete unrelated
    folders), and any session whose lock is held by a running hook.

    A session resumed after its state was pruned has its asks emitted again.

    Fail-open: never raises. Returns the number of directories removed.
    """
    removed = 0
    try:
        cutoff = time.time() - max_age_s
        entries = list(STATE_ROOT.iterdir())
    except Exception:
        return 0
    for d in entries:
        try:
            if d.name == keep or d.is_symlink() or not d.is_dir():
                continue
            lock = d / ".lock"
            if not (lock.exists() or (d / "state.json").exists()):
                continue
            if _last_used(d) > cutoff:
                continue
            fh = open(lock, "a+")
            try:
                # Non-blocking: a hook running for this session right now holds
                # the lock, and its directory must be left alone.
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                shutil.rmtree(d)
                removed += 1
            finally:
                fh.close()
        except Exception:
            continue
    return removed
