"""pairwise-local-model-infer-queue 六项修复的端到端行为验证。

仓库自带的 ``tests/test_inferq.py`` 只验证 15 个入口能以 ``fn(1)`` 调用并
返回非 None。本文件从题目描述的实际故障出发，验证可观察的数值、状态机性质、
线程/取消/分段不变量，并覆盖可直接复用的真实状态类与子进程自检脚本。

运行：``python -m pytest tests -q`` 或 ``python tests/test_inferq_behavior.py``。
"""

import json
import queue
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import ai.inferq as mod  # noqa: E402

ENTRY_NAMES = list(mod.__all__[:15])


# ----------------------------------------------------------- 0. 入口契约增强

@pytest.mark.parametrize("name", ENTRY_NAMES)
def test_seed_entry_returns_jsonable_ok_dict(name):
    result = getattr(mod, name)(1)
    assert isinstance(result, dict)
    assert result["ok"] is True, (name, result.get("checks"), result.get("error"))
    json.dumps(result, ensure_ascii=False)  # 审计/评审链路要求可 JSON 序列化


@pytest.mark.parametrize("name", ENTRY_NAMES)
def test_entries_accept_no_args_and_dict_seed(name):
    assert getattr(mod, name)()["ok"] is True
    assert getattr(mod, name)({"seed": 2})["ok"] is True


# ----------------------------------------------------------- 1. 优先级抢占

def test_priority_preempt_seed_report_contrast():
    r = mod.inf_priority_preempt(1)
    assert r["ok"] is True
    assert all(r["checks"].values()), r["checks"]
    # 旧 FIFO：高优追问干等 30s 排队超时、零抢占、旧 turn 跑满 400 token
    assert r["legacy_queue_wait_ms"] == 30_000.0
    assert r["legacy_preemptions"] == 0
    assert r["legacy_old_turn_tokens"] == 400
    assert r["legacy"]["conversation"]["outcome"] == "queue_timeout"
    # 修复：2ms 调度；同会话旧 turn 在 50 token 处被解码中断并释放 2GB
    assert r["fixed_followup_wait_ms"] == 2.0
    assert r["fixed_superseded_turn_tokens"] == 50
    assert r["fixed"]["conversation"]["old_status"] == "cancelled"
    assert r["fixed"]["conversation"]["vram_released_mb"] == mod.REQUEST_VRAM_MB
    # 纯优先级对抗：抢占最低优先级 bg-1（90 token），受害者低优重排带偏移
    pc = r["fixed"]["priority_case"]
    assert pc["victim_id"] == "bg-1"
    assert pc["victim_priority"] == mod.PRIORITY_BACKGROUND == 0
    assert pc["new_priority"] == mod.PRIORITY_INTERACTIVE == 10
    assert pc["victim_tokens_at_preempt"] == 90
    assert pc["victim_requeued"] is True and pc["resume_offset"] == 90
    assert pc["queue_order_after"] == ["bg-1"]
    assert r["fixed_vram_released_total_mb"] == 4_096


def test_priority_queue_ordering_lazy_cancel_and_requeue():
    q = mod.PriorityPreemptiveQueue()
    q.submit(mod.InferRequest(id="low", priority=0))
    q.submit(mod.InferRequest(id="hi", priority=10))
    q.submit(mod.InferRequest(id="mid", priority=5))
    q.submit(mod.InferRequest(id="hi2", priority=10))
    assert q.ordered_ids() == ["hi", "hi2", "mid", "low"]
    assert q.head_id() == "hi"
    assert q.cancel_queued("mid") is True
    assert q.pop_next().id == "hi"
    assert q.pop_next().id == "hi2"
    assert q.pop_next().id == "low"  # 被取消的 mid 惰性跳过
    assert q.pop_next() is None

    q2 = mod.PriorityPreemptiveQueue()
    victim = q2.submit(mod.InferRequest(id="v", priority=1))
    assert q2.pop_next().id == "v"
    victim.decoded_tokens = 90
    q2.requeue(victim, priority=0)
    assert q2.ordered_ids() == ["v"]
    assert victim.resume_offset == 90
    assert victim.status == "queued"


def test_vram_pool_exact_full_then_preempt_release():
    pool = mod.VramPool()  # 权重 6144 + 每请求 2048，5 个恰好 16384
    assert pool.max_active == 5
    for i in range(5):
        assert pool.acquire(f"r{i}", now_ms=0)
    assert pool.used_mb == mod.VRAM_TOTAL_MB and pool.free_mb == 0
    assert pool.acquire("r5") is False
    assert pool.release("r0", now_ms=100) == mod.REQUEST_VRAM_MB
    assert pool.free_mb == mod.REQUEST_VRAM_MB
    assert pool.acquire("r5", now_ms=102) is True
    assert pool.peak_used_mb <= pool.total_mb


# ----------------------------------------------------------- 2. 流式心跳超时

def test_stream_heartbeat_seed_report():
    r = mod.inf_stream_heartbeat(1)
    assert r["ok"] and all(r["checks"].values()), r["checks"]
    assert r["long_answer_tokens"] == 400
    assert r["steady_total_ms"] == 40_000.0          # 超过旧 30s 硬超时仍完成
    assert r["steady_heartbeats"] == 400
    assert r["steady_max_gap_ms"] == 100.0
    assert r["legacy_stopped_tokens"] == 300
    assert r["legacy_truncated_tokens"] == 100
    assert r["legacy_reported_status"] == "completed"  # 故障：截断却报完成
    assert r["legacy_ui_shows"] == "已完成"
    assert r["fixed_stall_status"] == "timeout"
    assert r["stall_tokens_before_timeout"] == 50
    assert r["stall_detected_gap_ms"] == 12_000.0
    stall = r["fixed"]["stall"]
    assert stall["error"]["code"] == "heartbeat_idle_timeout"
    assert stall["error"]["truncated"] is True
    assert stall["status"] != "completed"  # UI 必须显示中断而非完成


def test_heartbeat_monitor_idle_gate():
    hb = mod.StreamHeartbeat(idle_timeout_ms=8000)
    hb.start(0)
    assert hb.beat(100) == 100.0
    assert hb.is_timeout(7900) is False
    assert hb.is_timeout(8100) is True


def test_legacy_fixed_timeout_truncates_and_falsely_completes():
    tokens = mod.scripted_tokens(400, 1)
    legacy = mod.legacy_fixed_timeout_run(tokens, step_ms=100, timeout_ms=30_000)
    assert legacy["tokens_emitted"] == 300
    assert legacy["truncated_tokens"] == 100
    assert legacy["timed_out"] is True
    assert legacy["reported_status"] == "completed"
    assert legacy["actually_truncated"] is True


# ----------------------------------------------------------- 3. 热切换加载完成

def test_switch_loaded_seed_report():
    r = mod.inf_switch_loaded(1)
    assert r["ok"] and all(r["checks"].values()), r["checks"]
    assert r["copy_done_ms"] == 400.0
    assert r["load_complete_ms"] == 3_400.0
    assert r["legacy_decision_point"] == "file_copy_completed"
    assert r["legacy_load_progress_at_inference"] == 0.0
    assert r["legacy_garbage_ratio"] == 1.0
    assert r["fixed_garbage_ratio"] == 0.0
    assert r["fixed_activation_ms"] == 3_400.0
    assert r["barrier_wait_ms_mid_switch"] == 2_400.0
    assert r["corrupt_bad_shard"] == "model-b-shard-5.safetensors"
    assert r["rollback_active"] == "local-model-a"
    assert r["unknown_model_error_code"] == "unknown_model"
    # 固定路径输出必须是连贯中文而非乱码
    assert r["fixed_output_preview"].startswith("这是本地模型B")


def test_switch_manager_success_barrier_then_corrupt_rollback():
    mgr = mod.ModelSwitchManager()
    assert mgr.active_id == "local-model-a" and mgr.ready.is_set()
    sw = mgr.switch("local-model-b", now_start_ms=0)
    assert sw["ok"] and sw["activated_at_ms"] == 3_400.0
    assert sw["checksum_verified"] and sw["load_progress_at_activation"] == 1.0
    assert mgr.active_id == "local-model-b" and mgr.phase == "active"
    kinds = {e["kind"] for e in mgr.events}
    assert {"switch_copy_started", "switch_copy_completed", "weights_loading_started",
            "weights_loaded", "model_verified", "model_activated"} <= kinds
    assert mgr.current().answer.startswith("这是本地模型B")

    bad_mgr = mod.ModelSwitchManager()
    bad = bad_mgr.switch("local-model-b", corrupt=True)
    assert bad["ok"] is False
    assert bad["rolled_back"] == "local-model-a"
    assert bad["bad_shards"] == ["model-b-shard-5.safetensors"]
    assert bad_mgr.active_id == "local-model-a"
    assert bad_mgr.rollback_count == 1
    assert bad_mgr.current().answer.startswith("这是本地模型A")

    unknown = mod.ModelSwitchManager().switch("ghost")
    assert unknown["ok"] is False and unknown["error"]["code"] == "unknown_model"


def test_legacy_copy_switch_produces_garbage_at_copy_complete():
    legacy = mod.LegacyCopySwitch()
    legacy.on_copy_complete("local-model-b")
    out = legacy.generate(n_tokens=24, seed=1)
    assert out["load_progress"] == 0.0 and out["logits_finite"] is False
    assert mod.garbage_ratio(out["tokens"]) >= 0.8


# ----------------------------------------------------------- 4. 线程独立调度

def test_thread_isolation_seed_report_virtual_schedule():
    r = mod.inf_thread_isolation(1)
    assert r["ok"] and all(r["checks"].values()), r["checks"]
    assert r["legacy_scroll_latency_ms"] == 880.0
    assert r["legacy_frames_during_generation"] == 0
    assert r["fixed_scroll_latency_ms"] == 8.0
    assert r["fixed_scroll_handled_at_ms"] == 128.0
    assert r["fixed_frames_rendered"] == 62
    assert r["fixed_segments_shown"] == 20


def test_virtual_ui_frame_pump_handles_scroll_at_next_frame():
    ui = mod.VirtualUIThread(frame_interval_ms=16)
    ev = ui.post_scroll(120, position=10)
    ui.pump(128)
    assert ev["handled_at_ms"] == 128.0
    assert ui.scroll_latencies_ms == [8.0]


def test_real_thread_isolation_demo_is_responsive():
    demo = mod.real_thread_isolation_demo()
    assert demo["ok"], demo
    assert demo["segments_shown"] == demo["segment_count"] == 12
    assert demo["frames_rendered"] >= 12
    assert demo["scroll_events_processed"] == 1
    assert demo["max_scroll_latency_ms"] < 1_000.0
    assert demo["worker_finished"] is True
    assert demo["ui_thread_alive_after_stop"] is False


# ----------------------------------------------------------- 5. 取消按解码中断

def test_cancel_decode_seed_report():
    r = mod.inf_cancel_decode(1)
    assert r["ok"] and all(r["checks"].values()), r["checks"]
    assert r["context_tokens"] == 64
    assert r["legacy_tokens_decoded"] == 64
    assert r["legacy_steps_wasted_after_cancel"] == 59
    assert r["legacy_cancel_effective"] is False
    assert r["fixed_tokens_decoded"] == 5
    assert r["fixed_steps_run"] == 6          # 5 次产出 + 1 次步顶取消检查
    assert r["fixed_steps_saved"] == 59
    assert r["fixed_interrupt_latency_steps"] == 1
    assert r["fixed_partial_text"] == "".join(mod.scripted_tokens(64, 1)[:5])
    assert r["fixed"]["segments"][-1]["status"] == "interrupted"


def test_cancellation_token_idempotent():
    token = mod.CancellationToken()
    assert token.cancel("x") is True
    assert token.cancel("y") is False
    assert token.is_cancelled and token.reason == "x"
    with pytest.raises(mod.DecodeCancelled):
        token.raise_if_cancelled()


def test_drive_decode_cancel_and_precancel_and_timeout():
    tokens = list("abcdefghij")
    cancelled = mod.drive_decode(tokens=tokens, step_ms=1, max_chars=10,
                                cancel_after_tokens=2)
    assert cancelled.status == "cancelled"
    assert cancelled.tokens_emitted == 2
    assert cancelled.text == "ab"  # 残余缓冲以 interrupted 分段保留
    assert cancelled.segments[-1]["status"] == "interrupted"

    pre = mod.CancellationToken()
    pre.cancel("before")
    pre_out = mod.drive_decode(tokens=tokens, cancel=pre, step_ms=1)
    assert pre_out.status == "cancelled" and pre_out.tokens_emitted == 0

    stalled = mod.drive_decode(tokens=mod.scripted_tokens(200, 3), step_ms=100,
                               stall_after=50, stall_ms=12_000)
    assert stalled.status == "timeout"
    assert stalled.error["code"] == "heartbeat_idle_timeout"


def test_legacy_flag_cancel_runs_full_context():
    legacy = mod.legacy_flag_cancel_run(n_tokens=64, cancel_after_tokens=5)
    assert legacy["tokens_decoded"] == 64
    assert legacy["cancel_effective"] is False
    assert legacy["flag_checked_every_step"] is False
    assert legacy["steps_after_cancel"] == 59


def test_real_cancel_decode_demo_stops_early():
    demo = mod.real_cancel_decode_demo()
    assert demo["ok"], demo
    assert demo["tokens_decoded"] == 5
    assert demo["steps_skipped"] == 59
    assert demo["thread_finished"] is True
    assert demo["interrupt_latency_ms"] < 500.0


# ----------------------------------------------------------- 6. 输出分段提交

def test_segment_emit_seed_report():
    r = mod.inf_segment_emit(1)
    assert r["ok"] and all(r["checks"].values()), r["checks"]
    assert r["source_chars"] == len(mod.SEGMENT_DEMO_TEXT) == 125
    assert r["segment_count"] == 7
    assert r["incremental_frame_count"] == 7
    assert r["sink_segment_count"] == 7
    assert r["first_segment_at_ms"] == 300.0
    assert r["cancel_retained_chars"] == 30
    assert r["cancel_retained_segments"] == 2
    assert r["legacy_blob_segments"] == 1
    assert r["legacy_first_visible_ms"] == 2_500.0
    seqs = [s["seq"] for s in r["segments"]]
    assert seqs == list(range(1, 8))
    assert "".join(s["text"] for s in r["segments"]) == mod.SEGMENT_DEMO_TEXT


def test_segment_committer_boundaries_cap_and_sink():
    sink: "queue.Queue" = queue.Queue()
    c = mod.SegmentCommitter(max_chars=4, request_id="t", sink=sink, clock=lambda: 1.0)
    assert c.add("a") is None
    assert c.add("b") is None
    assert c.add("c") is None
    seg = c.add("d")  # 第 4 字触发长度上限
    assert seg is not None and seg.seq == 1 and seg.text == "abcd"
    sentinel = c.add("。")  # 句界立即提交（标点随段）
    assert sentinel is not None and sentinel.seq == 2 and sentinel.text == "。"
    assert c.flush() is None  # 无残余
    assert sink.qsize() == 2  # 两个已提交分段都进了下游队列

    c2 = mod.SegmentCommitter(max_chars=10)
    for ch in "xyz":
        assert c2.add(ch) is None
    last = c2.flush()
    assert last is not None and last.text == "xyz"
    assert c2.text == "xyz" and c2.seq_contiguous
    assert [s.seq for s in c2.segments] == [1]


def test_segment_cancel_retains_emitted_text():
    out = mod.drive_decode(tokens=list(mod.SEGMENT_DEMO_TEXT), step_ms=20,
                           max_chars=24, cancel_after_tokens=30)
    assert out.status == "cancelled"
    assert out.text == mod.SEGMENT_DEMO_TEXT[:30]
    assert [s["seq"] for s in out.segments] == list(range(1, len(out.segments) + 1))


# ----------------------------------------------------------- 管线入口

def test_load_and_build_inferq():
    loaded = mod.load_inferq(1)
    assert loaded["ok"] is True
    assert loaded["model_count"] == 2
    assert loaded["workload_request_count"] == 7
    assert loaded["config_valid"] is True
    assert set(loaded["fixes"]) == set(mod.SIX_FIX_KEYS)
    assert {m["id"] for m in loaded["models"]} == {"local-model-a", "local-model-b"}

    built = mod.build_inferq(1)
    assert built["ok"] is True and built["built"] is True
    assert all(built["components_ok"].values()), built["components_ok"]
    assert built["vram"]["max_active"] == 5
    assert built["active_model"] == "local-model-a"


def test_render_inferq_length_preserved():
    r = mod.render_inferq(1)
    assert r["ok"] is True and r["length_preserved"] is True
    assert r["rendered_text"] == mod.SEGMENT_DEMO_TEXT
    assert r["segment_count"] == 7 and r["frame_count"] == 7
    assert r["frames"][-1]["text"] == mod.SEGMENT_DEMO_TEXT


def test_validate_inferq_good_and_bad_configs():
    v = mod.validate_inferq(1)
    assert v["ok"] is True and v["all_requirements_met"] is True
    assert all(v["checks"].values())
    assert v["valid_config"] is True and v["bad_config_rejected"] is True
    assert len(v["bad_config_errors"]) >= 8
    assert mod.validate_config(mod.DEFAULT_CONFIG)["valid"] is True
    bad = mod.validate_config(mod.BAD_CONFIG)
    assert bad["valid"] is False
    assert "heartbeat_idle_ms_out_of_range" in bad["errors"]
    assert "segment_max_chars_out_of_range" in bad["errors"]


def test_metrics_and_audit_cover_every_required_stage():
    m = mod.metrics_inferq(1)
    assert m["ok"] is True and m["all_requirements_met"] is True
    assert all(m["checks"].values())
    assert m["audit_missing_kinds"] == []
    assert m["audit_event_count"] >= 100
    assert m["priority"]["fixed_followup_wait_ms"] == 2.0
    assert m["heartbeat"]["legacy_truncated_tokens"] == 100
    assert m["switch"]["legacy_garbage_ratio"] == 1.0
    assert m["threads"]["fixed_scroll_latency_ms"] == 8.0
    assert m["cancel"]["fixed_steps_saved"] == 59
    assert m["segment"]["segment_count"] == 7

    a = mod.audit_inferq(1)
    assert a["ok"] is True and a["all_stages_ran"] is True
    assert a["missing_event_kinds"] == []
    kinds = {e["kind"] for e in a["events"]}
    assert set(mod.REQUIRED_EVENT_KINDS) <= kinds
    # 关键故障/修复事件都在轨迹里
    for kind in ("priority_reordered", "request_preempted", "decode_interrupted",
                 "heartbeat_timeout", "switch_copy_completed", "model_verified",
                 "model_activated", "switch_rolled_back", "scroll_handled",
                 "segment_committed", "replay_completed", "fallback_invoked"):
        assert kind in kinds, kind
    json.dumps(a["events"], ensure_ascii=False)


def test_script_execution_deterministic_counters():
    script = mod.build_action_script(1)
    assert len(script) == 19
    ex = mod.execute_script(script, seed=1)
    c = ex["final_state"]["counters"]
    assert c == {
        "enqueued": 7, "dispatched": 7, "completed": 3, "cancelled": 2,
        "preempted": 1, "timeouts": 1, "segments_committed": 63,
        "scrolls_handled": 3, "switch_activated": 2, "switch_rollbacks": 1,
        "fallback_invocations": 1,
    }
    assert ex["final_state"]["active_model"] == "local-model-a"
    assert ex["final_state"]["vram"]["holders"] == {}  # 所有槽位最终释放
    assert ex["final_state"]["ui"]["max_scroll_latency_ms"] == 8.0


def test_fallback_nine_safe_cases():
    fb = mod.fallback_inferq(1)
    assert fb["ok"] is True
    assert fb["all_safe"] is True and fb["all_errors_structured"] is True
    assert fb["case_count"] == 9 and fb["safe_count"] == 9
    assert all(c["safe"] for c in fb["cases"])
    json.dumps(fb, ensure_ascii=False)


def test_determinism_two_runs_identical_signature():
    d = mod.determinism_inferq(1)
    assert d["ok"] is True and d["deterministic"] is True and d["rerun_equal"] is True
    assert d["runs"] == 2 and len(d["signature"]) == 16
    assert mod.determinism_inferq(1)["signature"] == d["signature"]


def test_replay_matches_recorded_script_and_accepts_script():
    r = mod.replay_inferq(1)
    assert r["ok"] is True and r["state_matches"] is True
    assert r["divergences"] == []
    assert r["replayed_actions"] == 19
    assert r["segment_commits"] == 63
    assert r["final_active_model"] == "local-model-a"

    script = mod.build_action_script(1)
    custom = mod.replay_inferq({"script": script, "seed": 1})
    assert custom["state_matches"] is True and custom["divergences"] == []
    as_list = mod.replay_inferq(script)
    assert as_list["state_matches"] is True


def test_run_demo_assembles_all_reports_and_trace():
    demo = mod.run_demo(1)
    assert set(demo["reports"]) == set(mod.SIX_FIX_KEYS)
    assert all(r["ok"] for r in demo["reports"].values())
    assert len(demo["script"]) == 19
    assert demo["events"] and demo["trace"]


# ----------------------------------------------------------- 子进程自检

def test_module_main_self_check_exits_zero():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "ai" / "inferq.py")],
        cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert "ALL_OK" in proc.stdout


def test_smoke_script_all_pass():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "smoke_inferq.py")],
        cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "ALL PASS" in proc.stdout


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
