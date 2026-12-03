"""
Stop hook orchestration: reads transcript, builds turns, groups into asks,
resolves git, emits one OTEL trace per new completed ask via traceroot-py.

Design constraints:
- No top-level `import traceroot` — traceroot is imported lazily inside
  _tracer() and _resolve_git() only. The smoke test runs under plain python3
  where traceroot may be absent; a top-level import would break it.
  The replay test (test_emit_replay.py) monkeypatches _tracer/_resolve_git
  so those lazy imports never execute during tests.
- Flush is capped at 5s on a daemon thread to avoid blocking Claude Code.
- Stop waits up to _SETTLE_TIMEOUT_S for the turn's final assistant rows,
  so that long is added to the time the hook keeps Claude Code waiting.
- Fail-open: missing api_key, session_id, or transcript_path → return quietly.
- emitted_ask_keys tracks which asks have been emitted by stable timestamp key;
  the whole transcript is re-parsed each Stop so cross-read-boundary splits
  never lose turns. Key-based tracking is out-of-order safe: asks complete
  in any order.
- An ask is CLAIMED (state.emit_claims) before it is sent and only recorded in
  emitted_ask_keys once its spans were built and the flush finished inside the
  cap. If the build raises, the flush fails or times out, or the hook process
  dies, the claim is left unconfirmed and a later Stop/SessionEnd sends the ask
  again, up to _MAX_EMIT_TRIES times. Delivery is therefore at-least-once: a
  flush that was cut off after the data had reached the server yields a
  duplicate trace on retry, which is preferred over losing the ask.
  Not covered: an export the server rejects outright (e.g. 401 for a bad key)
  is swallowed inside the traceroot transport and looks like a finished flush
  here. Refused connections, hangs and 5xx are covered: the transport keeps
  retrying those past the cap.

Ask grouping:
  A "task-notification" turn is one whose user text starts with <task-notification>.
  An "ask" = one human turn + any task-notification continuations.
  Notifications are id-matched to their launching ask via agent-<task-id>.meta.json
  → toolUseId → ask that issued that tool_use block. Falls back to positional
  attachment when subagents_dir is unavailable or the meta file is missing.
  Asks are emitted only when COMPLETE (launched = background sub-agents, plus
  any whose result row is not in the transcript yet; a foreground sub-agent
  finishes inside its turn and sends no notification):
    - launched == 0 (no pending sub-agents → done at its Stop), OR
    - notifs >= launched (all launched sub-agents have reported), OR
    - is_session_end (flush everything)
"""

import threading
import time
from .config import load_config
from . import state as _state
from . import transcript as _t
from . import spans as _s
from .debug import debug_log, debug_exc


# ---------------------------------------------------------------------------
# Lazy helpers (monkeypatched by tests)
# ---------------------------------------------------------------------------

def _tracer(cfg, git):
    """Initialise traceroot and return (tracer, flush_fn).

    Called at most once per handle_stop invocation.  The flush_fn runs
    traceroot.flush() + traceroot.shutdown() inside the capped thread.
    """
    import traceroot
    from opentelemetry import trace as _trace

    repo, ref = git
    traceroot.initialize(
        api_key=cfg.api_key,
        host_url=cfg.host_url,
        git_repo=repo,
        git_ref=ref,
    )
    tracer = _trace.get_tracer("traceroot.claude-code")

    def flush():
        # May raise: _capped_flush catches it and reports the flush as failed.
        traceroot.flush()
        traceroot.shutdown()

    return tracer, flush


def _resolve_git(payload, st):
    """Return (repo, ref) for the current session.

    Priority:
    1. Values already on the SessionState (cached from a prior Stop).
    2. git_context_from_files(cwd) — reads .git/config + .git/HEAD directly,
       no git subprocess needed (works in containers without a git binary).

    Note on real API: git_context_from_files returns {"git_repo": ..., "git_ref": ...}
    (not "repo"/"ref" as the brief sketched). Keys are adapted here accordingly.
    """
    if st.git_repo or st.git_ref:
        return st.git_repo, st.git_ref

    from traceroot import git_context  # transport-only reuse; never the instrumentor
    try:
        cwd = payload.get("cwd") or "."
        ctx = git_context.git_context_from_files(cwd)
        st.git_repo = ctx.get("git_repo")
        st.git_ref = ctx.get("git_ref")
    except Exception:
        pass

    return st.git_repo, st.git_ref


# ---------------------------------------------------------------------------
# Flush cap
# ---------------------------------------------------------------------------

_FLUSH_CAP_S = 5.0


def _capped_flush(flush) -> bool:
    """Run flush() on a daemon thread, joining with a _FLUSH_CAP_S cap.

    Returns True only if flush() returned inside the cap without raising.
    """
    failed = []

    def run():
        try:
            flush()
        except Exception:
            failed.append(True)
            debug_exc("flush failed")

    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(_FLUSH_CAP_S)
    return not th.is_alive() and not failed


# ---------------------------------------------------------------------------
# Emit claims
# ---------------------------------------------------------------------------

# A claim younger than this belongs to a hook run that may still be sending.
# One run holds a claim for the span build plus at most _FLUSH_CAP_S.
_CLAIM_TTL_S = 30.0
# Sends attempted per ask before giving up on it.
_MAX_EMIT_TRIES = 3


def _settle_claims(session_id: str, confirmed: list, released: list) -> None:
    """Record the outcome of a send: confirmed asks become emitted, released
    asks keep their try count and can be claimed again straight away."""
    with _state.session_lock(session_id):
        st = _state.load_state(session_id)
        emitted = set(st.emitted_ask_keys)
        for key in confirmed:
            emitted.add(key)
            st.emit_claims.pop(key, None)
        for key in released:
            claim = st.emit_claims.get(key)
            if isinstance(claim, dict):
                claim["at"] = 0
        st.emitted_ask_keys = sorted(emitted)
        _state.save_state(session_id, st)


# ---------------------------------------------------------------------------
# Transcript read
# ---------------------------------------------------------------------------

def _final_text_on_disk(records: list, want: str) -> bool:
    """Return True if the current turn's last assistant text row ends `want`."""
    for r in reversed(records):
        if r.get("type") == "user" and not r.get("isMeta") and not _t._is_tool_result(r):
            return False  # reached this turn's prompt: no assistant text on disk yet
        if r.get("type") == "assistant":
            text = _s._text(_t._content(r))
            if text.strip():
                # last_assistant_message is the final message's text blocks joined
                # with "\n", and each block is its own row: the last row is the
                # whole message or its last block. A bare suffix match would also
                # accept an earlier row that merely ends the same way.
                return text.strip() == want or want.endswith("\n" + text.rstrip())
    return False


_SETTLE_TIMEOUT_S = 2.0
_SETTLE_POLL_S = 0.1


def _read_settled(tpath: str, payload: dict) -> list:
    """Read the transcript, waiting briefly for the turn's final assistant rows.

    Claude Code can fire Stop before those rows are on disk. Emitting then drops
    the final answer for good, because the ask is marked emitted. The payload's
    last_assistant_message says what the last assistant text row must contain;
    without it (older Claude Code, SessionEnd) there is nothing to wait for.

    Call this with the session lock held. A SessionEnd that arrives during the
    wait must queue behind it; otherwise it reads the half-written transcript,
    emits the ask truncated and marks it emitted. The cost is that a concurrent
    SubagentStop can be delayed by up to _SETTLE_TIMEOUT_S. It loses nothing:
    the sub-agent transcript it copies stays on disk until its hook returns.
    """
    want = str(payload.get("last_assistant_message") or "").strip()
    deadline = time.monotonic() + _SETTLE_TIMEOUT_S
    while True:
        records = _t.read_all_records(tpath)
        if not want or _final_text_on_disk(records, want):
            return records
        if time.monotonic() >= deadline:
            # Give up: emit what is on disk, which may lack the final answer.
            debug_log(
                f"Stop: final assistant rows still missing after {_SETTLE_TIMEOUT_S:g}s, "
                f"emitting what is on disk: {tpath}"
            )
            return records
        time.sleep(_SETTLE_POLL_S)


# ---------------------------------------------------------------------------
# Ask completeness check
# ---------------------------------------------------------------------------

def _count_launched(ask_turns: list) -> int:
    """Count Task/Agent launches that may still send a <task-notification>.

    Only background launches are followed by one; a foreground sub-agent returns
    its result inline, so it must not hold the ask open. A launch with no result
    row yet is unclassified (Stop can read the transcript before the row lands),
    so it stays pending rather than being emitted early and skipped for good.
    """
    count = 0
    for turn in ask_turns:
        for msg in turn.assistant_msgs:
            content = (msg.get("message") or {}).get("content") or []
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use":
                        if block.get("name") in ("Task", "Agent"):
                            res = turn.tool_results.get(str(block.get("id") or ""))
                            if res is None or res.get("awaits_notification"):
                                count += 1
    return count


def _count_notifs(ask_turns: list) -> int:
    """Count task-notification turns in an ask."""
    return sum(1 for t in ask_turns if _t.is_task_notification(t))


def _ask_key(ask_turns: list) -> str:
    """
    Stable key for an ask: the first turn's user-message timestamp.

    Fallback (only if a record somehow lacks a timestamp) is a content hash —
    deterministic across re-parses, so the same ask keeps the same key and is
    never re-emitted. (Never id(), which differs each handle_stop.)
    """
    if not ask_turns:
        return "empty-ask"
    first = ask_turns[0]
    ts = first.user_msg.get("timestamp")
    if ts:
        return ts
    import hashlib
    import json
    content = (first.user_msg.get("message") or {}).get("content")
    digest = hashlib.sha1(
        json.dumps(content, default=str, sort_keys=True).encode("utf-8"),
        usedforsecurity=False,
    ).hexdigest()[:16]
    return f"ask-{digest}"


def _is_ask_complete(ask_turns: list, is_session_end: bool) -> bool:
    """Return True if ask is complete and safe to emit."""
    if is_session_end:
        return True
    launched = _count_launched(ask_turns)
    if launched == 0:
        return True  # no sub-agents → done at its Stop
    notifs = _count_notifs(ask_turns)
    return notifs >= launched


# ---------------------------------------------------------------------------
# Public hook handlers
# ---------------------------------------------------------------------------

def dispatch(payload: dict) -> None:
    event = payload.get("hook_event_name")
    if event == "Stop":
        handle_stop(payload)
    elif event == "SubagentStop":
        handle_subagent_stop(payload)
    elif event == "SessionEnd":
        handle_session_end(payload)


def handle_stop(payload: dict, is_session_end: bool = False) -> None:
    """Main Stop hook: emit one trace per new completed ask in the transcript."""
    cfg = load_config()
    if not cfg.api_key:
        return

    session_id = payload.get("session_id") or ""
    tpath = payload.get("transcript_path")
    if not session_id or not tpath:
        return

    # Derive subagents directory from transcript_path + session_id
    import os as _os
    subagents_dir = _os.path.join(_os.path.dirname(tpath), session_id, "subagents")

    with _state.session_lock(session_id):
        st = _state.load_state(session_id)
        records = _read_settled(tpath, payload)
        turns = _t.assemble_turns(records)
        asks = _t.group_turns_into_asks(turns, subagents_dir)
        git = _resolve_git(payload, st)

        # Determine which asks to emit using key-based tracking (out-of-order safe).
        # Each one is claimed here and confirmed after the send (_settle_claims).
        emitted = set(st.emitted_ask_keys)
        now = time.time()
        to_emit = []  # (key, ask_turns)
        for ask in asks:
            key = _ask_key(ask)
            if key in emitted:
                continue
            if not _is_ask_complete(ask, is_session_end):
                continue
            claim = st.emit_claims.get(key)
            if not isinstance(claim, dict):
                claim = {}
            try:
                tries = int(claim.get("tries") or 0)
                claimed_at = float(claim.get("at") or 0)
            except (TypeError, ValueError):
                tries, claimed_at = 0, 0.0
            if tries and 0 <= now - claimed_at < _CLAIM_TTL_S:
                continue  # another hook run is sending this ask right now
            if tries >= _MAX_EMIT_TRIES:
                debug_log(f"Stop: giving up on ask {key} after {tries} failed sends")
                emitted.add(key)
                st.emit_claims.pop(key, None)
                continue
            st.emit_claims[key] = {"at": now, "tries": tries + 1}
            to_emit.append((key, ask))

        st.emitted_ask_keys = sorted(emitted)
        _state.save_state(session_id, st)

    debug_log(
        f"Stop: {len(records)} records total, {len(turns)} complete turns,"
        f" {len(asks)} asks, {len(to_emit)} new complete asks, session={session_id}"
    )

    if not to_emit:
        return

    built: list = []
    flushed = False
    try:
        tracer, flush = _tracer(cfg, git)

        from .subagents import make_emitter
        emitter = make_emitter(session_id, tpath)

        for key, ask_turns in to_emit:
            try:
                _s.build_ask_spans(
                    tracer,
                    ask_turns,
                    session_id,
                    git,
                    ["claude-code"],
                    cfg.max_chars,
                    subagent_emitter=emitter,
                )
            except Exception:
                # One bad ask must not cost the others their send.
                debug_exc(f"Stop: building ask {key} failed")
                continue
            built.append(key)

        flushed = _capped_flush(flush)
    finally:
        confirmed = built if flushed else []
        released = [key for key, _ in to_emit if key not in confirmed]
        _settle_claims(session_id, confirmed, released)

    debug_log(
        f"Stop: built {len(built)} of {len(to_emit)} ask-traces,"
        f" flush {'finished' if flushed else 'did not finish'},"
        f" {len(released)} left for retry"
    )


def handle_subagent_stop(payload: dict) -> None:
    """SubagentStop hook: snapshot the sub-agent transcript and record the mapping."""
    from .subagents import handle_subagent_stop as _h, _parent_tool_use_id
    sid = payload.get("session_id") or ""
    if not sid:
        return
    tool_use_id = _parent_tool_use_id(payload)
    agent_path = payload.get("agent_transcript_path")
    debug_log(
        f"SubagentStop: session={sid}"
        f" tool_use_id={tool_use_id}"
        f" agent_transcript_path={agent_path}"
    )
    with _state.session_lock(sid):
        st_before = _state.load_state(sid)
        snapshot_existed = tool_use_id in st_before.snapshots if tool_use_id else False
        _h(payload)
        st_after = _state.load_state(sid)
        snapshot_now = st_after.snapshots.get(tool_use_id) if tool_use_id else None
    debug_log(
        f"SubagentStop: snapshot_existed={snapshot_existed}"
        f" snapshot_path={snapshot_now}"
    )


def handle_session_end(payload: dict) -> None:
    """SessionEnd hook: flush any trailing ask not yet emitted by a Stop."""
    cfg = load_config()
    if not cfg.api_key:
        return
    handle_stop({**payload, "hook_event_name": "Stop"}, is_session_end=True)
