import json
import os
import fcntl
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
    while True:
        lock = _dir(session_id) / ".lock"
        fh = open(lock, "a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            # prune_stale_sessions may have deleted the directory while this
            # call waited for the lock. The handle then points at an unlinked
            # file that no later hook would contend on, so start over.
            current = os.path.samestat(os.fstat(fh.fileno()), os.stat(lock))
        except FileNotFoundError:
            current = False
        except BaseException:
            fh.close()
            raise
        if current:
            break
        fh.close()
    try:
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


def _is_session_file(name: str) -> bool:
    """True for the files this plugin writes into a session directory."""
    return name in (".lock", "state.json", "state.tmp") or (
        name.startswith("subagent-") and name.endswith(".jsonl")
    )


def _last_used(d: Path) -> float:
    """Newest mtime among a session directory and the entries directly in it."""
    newest = d.lstat().st_mtime
    for child in d.iterdir():
        newest = max(newest, child.lstat().st_mtime)
    return newest


def prune_stale_sessions(keep: str = "", max_age_s: float = STATE_RETENTION_S) -> int:
    """
    Delete session directories under STATE_ROOT that have not been touched for
    max_age_s. Nothing else removes them, so without this every session leaves
    its state file, lock and sub-agent transcript copies behind for good.

    Only the files this plugin writes are deleted (.lock, state.json,
    state.tmp, subagent-*.jsonl), and the directory is then removed only if
    that left it empty. A directory holding anything else, including a
    subdirectory, is left completely untouched.

    Skipped: the `keep` session, symlinks, directories without a .lock or
    state.json, and any session whose lock is held by a running hook.

    Staleness is judged by file times alone, so a session that is still open
    but has run no hook for max_age_s is pruned too. When such a session, or
    one resumed later, next fires Stop, it starts from empty state and emits
    every complete ask in its transcript again.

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
                # Look again now that no hook can be writing: one may have
                # finished between the check above and taking the lock.
                children = list(d.iterdir())
                if _last_used(d) > cutoff:
                    continue
                if any(c.is_dir() and not c.is_symlink() or not _is_session_file(c.name)
                       for c in children):
                    continue
                # The lock file goes last, while still held. A hook that opened
                # it meanwhile notices it is gone and retries (session_lock).
                for c in sorted(children, key=lambda c: c.name == ".lock"):
                    c.unlink()
                d.rmdir()
                removed += 1
            finally:
                fh.close()
        except Exception:
            continue
    return removed
