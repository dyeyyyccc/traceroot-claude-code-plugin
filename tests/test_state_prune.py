"""Session state directories are removed once they have gone unused for long enough."""

import fcntl
import os
import time

import pytest

from traceroot_observability import emit, state

OLD = state.STATE_RETENTION_S + 3600


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path)
    return tmp_path


def _session(root, sid: str, age_s: float = 0.0):
    """Create a session dir with state, lock and a snapshot, last touched age_s ago."""
    with state.session_lock(sid):
        state.save_state(sid, state.SessionState(emitted_ask_keys=["k"]))
    d = root / sid
    (d / "subagent-toolu_1.jsonl").write_text("{}\n")
    when = time.time() - age_s
    for p in [*d.iterdir(), d]:
        os.utime(p, (when, when))
    return d


def test_removes_only_sessions_past_retention(root):
    old = _session(root, "old", OLD)
    recent = _session(root, "recent", 3600)
    assert state.prune_stale_sessions() == 1
    assert not old.exists()
    assert recent.exists()


def test_keeps_the_named_session_even_if_old(root):
    current = _session(root, "current", OLD)
    assert state.prune_stale_sessions(keep="current") == 0
    assert current.exists()


def test_one_recent_file_keeps_the_whole_session(root):
    d = _session(root, "resumed", OLD)
    (d / "state.json").touch()
    assert state.prune_stale_sessions() == 0
    assert d.exists()


def test_session_locked_by_a_running_hook_is_left_alone(root):
    d = _session(root, "busy", OLD)
    fh = open(d / ".lock", "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        assert state.prune_stale_sessions() == 0
        assert d.exists()
    finally:
        fh.close()
    assert state.prune_stale_sessions() == 1


def test_dangling_symlink_inside_a_session_does_not_block_pruning(root):
    """A link is judged by its own time, and is not a file the plugin wrote."""
    d = _session(root, "linked", OLD)
    (d / "subagent-toolu_2.jsonl").symlink_to(root / "gone.jsonl")
    when = time.time() - OLD
    os.utime(d / "subagent-toolu_2.jsonl", (when, when), follow_symlinks=False)
    os.utime(d, (when, when))
    assert state.prune_stale_sessions() == 1
    assert not d.exists()


def test_link_to_a_recent_file_does_not_reset_retention(root):
    d = _session(root, "linked", OLD)
    fresh = root / "fresh.jsonl"
    fresh.write_text("{}")
    (d / "subagent-toolu_2.jsonl").symlink_to(fresh)
    when = time.time() - OLD
    os.utime(d / "subagent-toolu_2.jsonl", (when, when), follow_symlinks=False)
    os.utime(d, (when, when))
    assert state.prune_stale_sessions() == 1
    assert fresh.exists(), "only the link is removed, never its target"


@pytest.mark.parametrize("extra", ["notes.txt", "nested-dir"])
def test_directory_holding_anything_else_is_left_untouched(root, extra):
    d = _session(root, "mixed", OLD)
    if extra == "nested-dir":
        (d / extra).mkdir()
        (d / extra / "deep.txt").write_text("keep me")
    else:
        (d / extra).write_text("keep me")
    before = sorted(p.name for p in d.iterdir())
    when = time.time() - OLD
    for p in [*d.iterdir(), d]:
        os.utime(p, (when, when))
    assert state.prune_stale_sessions() == 0
    assert sorted(p.name for p in d.iterdir()) == before, "nothing may be deleted from it"


def test_hook_that_opened_the_lock_before_a_prune_does_not_keep_a_dead_lock(root):
    """
    A hook can open .lock just before the pruner deletes the directory. It must
    not go on holding the unlinked file: a later hook would lock a new file and
    the two would run at once.
    """
    d = _session(root, "racy", OLD)
    assert state.prune_stale_sessions() == 1
    assert not d.exists()
    # Same outcome as losing the race: the path is gone, then comes back.
    with state.session_lock("racy"):
        held = os.stat(d / ".lock")
        other = open(d / ".lock", "a+")
        try:
            assert os.path.samestat(held, os.fstat(other.fileno()))
            with pytest.raises(BlockingIOError):
                fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            other.close()


def test_session_lock_retries_when_its_lock_file_was_replaced(root, monkeypatch):
    """Simulate the race itself: the directory is pruned between open and flock."""
    d = _session(root, "racy", OLD)
    real_flock = fcntl.flock
    calls = {"n": 0}

    def flock_after_prune(fd, op):
        calls["n"] += 1
        if calls["n"] == 1:
            assert state.prune_stale_sessions() == 1  # happens while we "wait"
        return real_flock(fd, op)

    monkeypatch.setattr(state.fcntl, "flock", flock_after_prune)
    with state.session_lock("racy"):
        monkeypatch.setattr(state.fcntl, "flock", real_flock)
        assert (d / ".lock").exists(), "the lock must be re-taken on the live path"
        other = open(d / ".lock", "a+")
        try:
            with pytest.raises(BlockingIOError):
                real_flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            other.close()


def test_leaves_files_and_unrelated_directories(root):
    log = root / "debug.log"
    log.write_text("x\n")
    other = root / "not-a-session"
    other.mkdir()
    (other / "notes.txt").write_text("keep me")
    when = time.time() - OLD
    for p in (log, other / "notes.txt", other):
        os.utime(p, (when, when))
    assert state.prune_stale_sessions() == 0
    assert log.exists() and (other / "notes.txt").exists()


def test_does_not_follow_a_symlinked_session(root, tmp_path_factory):
    target = tmp_path_factory.mktemp("elsewhere")
    (target / "state.json").write_text("{}")
    when = time.time() - OLD
    os.utime(target / "state.json", (when, when))
    os.utime(target, (when, when))
    (root / "link").symlink_to(target, target_is_directory=True)
    assert state.prune_stale_sessions() == 0
    assert (target / "state.json").exists()


def test_missing_state_root_is_a_no_op(tmp_path, monkeypatch):
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path / "absent")
    assert state.prune_stale_sessions() == 0


def test_session_end_prunes_and_keeps_its_own_session(root, monkeypatch):
    monkeypatch.delenv("TRACEROOT_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_PLUGIN_OPTION_TRACEROOT_API_KEY", raising=False)
    old = _session(root, "old", OLD)
    mine = _session(root, "mine", OLD)
    emit.dispatch({"hook_event_name": "SessionEnd", "session_id": "mine"})
    assert not old.exists()
    assert mine.exists()


def test_stop_does_not_prune(root, monkeypatch):
    monkeypatch.delenv("TRACEROOT_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_PLUGIN_OPTION_TRACEROOT_API_KEY", raising=False)
    old = _session(root, "old", OLD)
    emit.dispatch({"hook_event_name": "Stop", "session_id": "mine"})
    assert old.exists()
