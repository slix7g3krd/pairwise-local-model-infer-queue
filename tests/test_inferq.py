import pytest
import ai.inferq as mod

CASES = [
    ("inf_priority_preempt", (1,)),
    ("inf_stream_heartbeat", (1,)),
    ("inf_switch_loaded", (1,)),
    ("inf_thread_isolation", (1,)),
    ("inf_cancel_decode", (1,)),
    ("inf_segment_emit", (1,)),
    ("load_inferq", (1,)),
    ("build_inferq", (1,)),
    ("render_inferq", (1,)),
    ("validate_inferq", (1,)),
    ("metrics_inferq", (1,)),
    ("audit_inferq", (1,)),
    ("fallback_inferq", (1,)),
    ("determinism_inferq", (1,)),
    ("replay_inferq", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
