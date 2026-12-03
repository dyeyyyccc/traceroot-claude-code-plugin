"""
An ask must only be recorded as emitted once its send is confirmed.

handle_stop used to add the ask to emitted_ask_keys before building and
flushing its spans, so a failed or cut-off send lost the ask for good.
"""

import json
import time

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from traceroot_observability import emit, spans, state

SID = "sess"
KEY1 = "2026-06-22T00:00:00Z"
KEY2 = "2026-06-22T00:01:00Z"


def _ask_rows(ts_user: str, ts_asst: str, rid: str, prompt: str) -> list:
    return [
        json.dumps({"type": "user", "message": {"role": "user", "content": prompt}, "timestamp": ts_user}),
        json.dumps({"type": "assistant", "requestId": rid, "timestamp": ts_asst,
                    "message": {"id": rid, "model": "claude-opus-4-8",
                                "content": [{"type": "text", "text": f"reply to {prompt}"}],
                                "usage": {"input_tokens": 5, "output_tokens": 9}}}),
    ]


@pytest.fixture
def env(tmp_path, monkeypatch):
    """One-ask transcript, in-memory exporter, and a flush whose behaviour tests set."""
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path / "state")
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")
    monkeypatch.setattr(emit, "_resolve_git", lambda payload, st: ("o/r", "abc"))

    tpath = tmp_path / "sess.jsonl"
    tpath.write_text("\n".join(_ask_rows(KEY1, "2026-06-22T00:00:01Z", "r1", "first")) + "\n")

    exp = InMemorySpanExporter()
    box = {"flush": lambda: None, "tpath": tpath, "exp": exp}

    def fake_tracer(cfg, git):
        prov = TracerProvider()
        prov.add_span_processor(SimpleSpanProcessor(exp))
        return prov.get_tracer("t"), (lambda: box["flush"]())

    monkeypatch.setattr(emit, "_tracer", fake_tracer)
    return box


def _stop(env, event="Stop"):
    payload = {"hook_event_name": "Stop", "session_id": SID, "transcript_path": str(env["tpath"])}
    emit.handle_stop(payload, is_session_end=(event == "SessionEnd"))


def _roots(env) -> int:
    return sum(1 for s in env["exp"].get_finished_spans()
               if s.attributes.get(spans.OI["KIND"]) == "AGENT")


def _raise():
    raise RuntimeError("network down")


def test_successful_send_is_confirmed_and_not_repeated(env):
    _stop(env)
    st = state.load_state(SID)
    assert st.emitted_ask_keys == [KEY1]
    assert st.emit_claims == {}
    _stop(env)
    assert _roots(env) == 1


def test_failed_flush_is_retried_on_the_next_stop(env):
    env["flush"] = _raise
    _stop(env)
    st = state.load_state(SID)
    assert st.emitted_ask_keys == [], "a failed flush must not mark the ask emitted"
    assert st.emit_claims[KEY1]["tries"] == 1

    env["flush"] = lambda: None
    _stop(env)
    assert _roots(env) == 2, "the ask must be sent again"
    st = state.load_state(SID)
    assert st.emitted_ask_keys == [KEY1]
    assert st.emit_claims == {}


def test_flush_that_outlives_the_cap_is_retried(env, monkeypatch):
    monkeypatch.setattr(emit, "_FLUSH_CAP_S", 0.05)
    env["flush"] = lambda: time.sleep(0.5)
    _stop(env)
    assert state.load_state(SID).emitted_ask_keys == []

    env["flush"] = lambda: None
    _stop(env)
    assert state.load_state(SID).emitted_ask_keys == [KEY1]


def test_tracer_init_failure_is_retried(env, monkeypatch):
    good = emit._tracer

    def broken(cfg, git):
        raise ImportError("traceroot missing")

    monkeypatch.setattr(emit, "_tracer", broken)
    with pytest.raises(ImportError):
        _stop(env)
    assert state.load_state(SID).emitted_ask_keys == []

    monkeypatch.setattr(emit, "_tracer", good)
    _stop(env)
    assert state.load_state(SID).emitted_ask_keys == [KEY1]
    assert _roots(env) == 1


def test_one_ask_failing_to_build_does_not_cost_the_other(env, monkeypatch):
    rows = _ask_rows(KEY1, "2026-06-22T00:00:01Z", "r1", "first") \
        + _ask_rows(KEY2, "2026-06-22T00:01:01Z", "r2", "second")
    env["tpath"].write_text("\n".join(rows) + "\n")

    real = spans.build_ask_spans

    def flaky(tracer, ask_turns, *a, **kw):
        if ask_turns[0].user_msg.get("timestamp") == KEY1:
            raise ValueError("bad ask")
        return real(tracer, ask_turns, *a, **kw)

    monkeypatch.setattr(spans, "build_ask_spans", flaky)
    _stop(env)
    st = state.load_state(SID)
    assert st.emitted_ask_keys == [KEY2]
    assert list(st.emit_claims) == [KEY1]

    monkeypatch.setattr(spans, "build_ask_spans", real)
    _stop(env)
    assert state.load_state(SID).emitted_ask_keys == [KEY1, KEY2]
    assert _roots(env) == 2


def test_gives_up_after_max_tries(env):
    env["flush"] = _raise
    for _ in range(emit._MAX_EMIT_TRIES):
        _stop(env)
    assert _roots(env) == emit._MAX_EMIT_TRIES
    assert state.load_state(SID).emitted_ask_keys == []

    _stop(env)  # out of tries: recorded as done, not sent again
    assert _roots(env) == emit._MAX_EMIT_TRIES
    st = state.load_state(SID)
    assert st.emitted_ask_keys == [KEY1]
    assert st.emit_claims == {}


def test_ask_claimed_by_a_live_run_is_skipped(env):
    with state.session_lock(SID):
        st = state.load_state(SID)
        st.emit_claims[KEY1] = {"at": time.time(), "tries": 1}
        state.save_state(SID, st)

    _stop(env)
    _stop(env, event="SessionEnd")
    assert _roots(env) == 0, "another run is still sending this ask"


def test_claim_left_by_a_dead_run_is_retried(env):
    with state.session_lock(SID):
        st = state.load_state(SID)
        st.emit_claims[KEY1] = {"at": time.time() - emit._CLAIM_TTL_S - 1, "tries": 1}
        state.save_state(SID, st)

    _stop(env)
    assert _roots(env) == 1
    assert state.load_state(SID).emitted_ask_keys == [KEY1]


def test_state_written_before_claims_existed_still_loads(env):
    d = state.STATE_ROOT / SID
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps(
        {"emitted_ask_keys": [KEY1], "git_repo": None, "git_ref": None, "snapshots": {}}
    ))
    st = state.load_state(SID)
    assert st.emitted_ask_keys == [KEY1] and st.emit_claims == {}
    _stop(env)
    assert _roots(env) == 0
