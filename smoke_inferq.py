#!/usr/bin/env python3
"""pairwise-local-model-infer-queue 六项修复行为自检。

用法：
    python3 smoke_inferq.py          # 15 入口契约 + 六组不变量 + 真线程演示
    python3 smoke_inferq.py --bench  # 额外跑队列 / 脚本规模基准

退出码 0 表示全部通过，非 0 表示有不变量失败。评测流水线的验证脚本会直接
运行本文件与 ``python3 -m pytest -q``。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ai.inferq as mod  # noqa: E402

ENTRIES = [
    "inf_priority_preempt",
    "inf_stream_heartbeat",
    "inf_switch_loaded",
    "inf_thread_isolation",
    "inf_cancel_decode",
    "inf_segment_emit",
    "load_inferq",
    "build_inferq",
    "render_inferq",
    "validate_inferq",
    "metrics_inferq",
    "audit_inferq",
    "fallback_inferq",
    "determinism_inferq",
    "replay_inferq",
]

SCENARIO_EVIDENCE = [
    ("1. 队列按优先级抢占", mod.demo_priority_preempt,
     lambda h: f"旧 FIFO 高优追问等待 {h['legacy_queue_wait_ms']:.0f}ms 后排队超时、"
               f"零抢占、旧 turn 跑满 {h['legacy_old_turn_tokens']} token；"
               f"修复后追问 {h['fixed_followup_wait_ms']:.0f}ms 调度，"
               f"中断旧 turn 于 {h['fixed_superseded_turn_tokens']} token，"
               f"抢占最低优先级受害者 {h['fixed_priority_victim']}"
               f"（{h['fixed_priority_victim_tokens']} token），"
               f"释放显存 {h['fixed_vram_released_total_mb']}MB"),
    ("2. 超时按流式心跳", mod.demo_stream_heartbeat,
     lambda h: f"400 token 长回答稳态 {h['steady_total_ms']:.0f}ms、最大心跳间隔 "
               f"{h['steady_max_gap_ms']:.0f}ms 全部完成；旧固定 {h['legacy_hard_timeout_ms']:.0f}ms "
               f"硬截断 {h['legacy_truncated_tokens']} token 且界面误报“{h['legacy_ui_shows']}”；"
               f"{h['stall_gap_ms']:.0f}ms 停顿在 {h['stall_tokens_before_timeout']} token 处被心跳判为 "
               f"{h['fixed_stall_status']}"),
    ("3. 热切换按加载完成", mod.demo_switch_loaded,
     lambda h: f"复制完成 @{h['copy_done_ms']:.0f}ms 被旧逻辑当成切换点，"
               f"推理时加载进度 {h['legacy_load_progress_at_inference']}、乱码率 "
               f"{h['legacy_garbage_ratio']:.2f}；修复加载+校验完成 @{h['load_complete_ms']:.0f}ms "
               f"才激活，乱码率 {h['fixed_garbage_ratio']:.2f}，"
               f"中途请求屏障等待 {h['barrier_wait_ms_mid_switch']:.0f}ms；"
               f"坏分片 {h['corrupt_bad_shard']} 回滚 {h['rollback_active']}"),
    ("4. 线程按独立调度", mod.demo_thread_isolation,
     lambda h: f"旧共享线程：滚动延迟 {h['legacy_scroll_latency_ms']:.0f}ms、"
               f"生成期间帧数 {h['legacy_frames_during_generation']}；"
               f"独立 UI 线程：滚动 {h['fixed_scroll_latency_ms']:.0f}ms（"
               f"@{h['fixed_scroll_handled_at_ms']:.0f}ms 处理）、"
               f"生成期间渲染 {h['fixed_frames_rendered']} 帧、"
               f"展示 {h['fixed_segments_shown']} 段"),
    ("5. 取消按解码中断", mod.demo_cancel_decode,
     lambda h: f"旧标志位取消后仍跑完 {h['legacy_tokens_decoded']} 步、"
               f"浪费 {h['legacy_steps_wasted_after_cancel']} 步；"
               f"修复每步检查令牌，{h['cancel_after_tokens']} token 后取消，"
               f"仅解码 {h['fixed_tokens_decoded']} 步（{h['fixed_steps_run']} 次循环）、"
               f"省 {h['fixed_steps_saved']} 步，部分输出保留 “{h['fixed_partial_text']}”"),
    ("6. 输出按分段提交", mod.demo_segment_emit,
     lambda h: f"{h['source_chars']} 字切成 {h['segment_count']} 个单调分段、"
               f"{h['incremental_frame_count']} 个增量帧，首段 @{h['first_segment_at_ms']:.0f}ms；"
               f"取消后保留 {h['cancel_retained_chars']} 字 / {h['cancel_retained_segments']} 段；"
               f"旧一次性输出直到 @{h['legacy_first_visible_ms']:.0f}ms 才可见 1 个块"),
]


def run_bench() -> int:
    print()
    print("=" * 78)
    print("规模基准（--bench）")
    print("=" * 78)
    failures = 0

    t0 = time.perf_counter()
    q = mod.PriorityPreemptiveQueue()
    reqs = [mod.InferRequest(id=f"r{i}", priority=(i % 3), created_at_ms=0)
            for i in range(2000)]
    for r in reqs:
        q.submit(r)
    order = q.ordered_ids()
    prio_ok = all(
        (q.get(order[i]).priority, -q.get(order[i]).seq)
        >= (q.get(order[i + 1]).priority, -q.get(order[i + 1]).seq)
        for i in range(len(order) - 1))
    dt = (time.perf_counter() - t0) * 1000
    ok = prio_ok and len(order) == 2000
    print(f"[{'PASS' if ok else 'FAIL'}] 2000 请求优先级堆排序：{dt:.1f}ms，顺序正确={prio_ok}")
    failures += 0 if ok else 1

    t0 = time.perf_counter()
    executed = mod.execute_script(mod.build_action_script(20261202), seed=20261202)
    dt = (time.perf_counter() - t0) * 1000
    missing = [k for k in mod.REQUIRED_EVENT_KINDS
               if k not in {e["kind"] for e in executed["events"]}]
    ok = not missing and executed["final_state"]["counters"]["segments_committed"] > 0
    print(f"[{'PASS' if ok else 'FAIL'}] 19 动作脚本重放：{dt:.1f}ms，"
          f"事件 {len(executed['events'])}，轨迹 {len(executed['trace'])}，缺失种类={missing}")
    failures += 0 if ok else 1

    t0 = time.perf_counter()
    demo = mod.run_demo(1)
    dt = (time.perf_counter() - t0) * 1000
    ok = all(r["ok"] for r in demo["reports"].values())
    print(f"[{'PASS' if ok else 'FAIL'}] run_demo 六场景+脚本：{dt:.1f}ms")
    failures += 0 if ok else 1
    return failures


def main() -> int:
    failures = 0
    print("=" * 78)
    print("入口契约：15 个 fn(1) 必须返回 ok=True 且可 JSON 序列化的 dict")
    print("=" * 78)
    for name in ENTRIES:
        t0 = time.perf_counter()
        try:
            result = getattr(mod, name)(1)
            json.dumps(result, ensure_ascii=False)
            ok = isinstance(result, dict) and result.get("ok") is True
            detail = "" if ok else str(result)[:300]
        except Exception as exc:  # noqa: BLE001
            ok = False
            detail = f"{type(exc).__name__}: {exc}"
        dt = (time.perf_counter() - t0) * 1000
        print(f"[{'PASS' if ok else 'FAIL'}] {name:24s} {dt:8.1f}ms")
        if not ok:
            failures += 1
            print("       ->", detail)

    print()
    print("=" * 78)
    print("六项修复的关键不变量（legacy 故障对照 vs fixed 机制证据）")
    print("=" * 78)
    for title, fn, evidence in SCENARIO_EVIDENCE:
        try:
            report = fn(1)
            checks = report.get("checks", {})
            bad = [key for key, value in checks.items() if not value]
            ok = report.get("ok") is True and not bad
            print(f"[{'PASS' if ok else 'FAIL'}] {title}  "
                  f"({len(checks) - len(bad)}/{len(checks)} 不变量)")
            for key in bad:
                print(f"        ✗ {key} = {checks[key]!r}")
                failures += 1
            if ok:
                try:
                    print(f"        {evidence(report.get('headline', {}))}")
                except Exception as exc:  # noqa: BLE001
                    print(f"        (证据行生成失败: {exc})")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {title}  场景抛异常: {type(exc).__name__}: {exc}")

    print()
    print("=" * 78)
    print("真实线程机制（独立调度 + 解码中断）")
    print("=" * 78)
    iso = mod.real_thread_isolation_demo()
    ok_iso = bool(iso.get("ok"))
    print(f"[{'PASS' if ok_iso else 'FAIL'}] 推理/UI 双线程：展示 {iso['segments_shown']}/{iso['segment_count']} 段，"
          f"UI 帧 {iso['frames_rendered']}，滚动最大延迟 {iso['max_scroll_latency_ms']}ms")
    if not ok_iso:
        failures += 1
        print("       ->", iso)
    cancel = mod.real_cancel_decode_demo()
    ok_cancel = bool(cancel.get("ok"))
    print(f"[{'PASS' if ok_cancel else 'FAIL'}] 真线程取消中断：解码 {cancel['tokens_decoded']}/"
          f"{cancel['total_context_steps']} 步，省 {cancel['steps_skipped']} 步，"
          f"中断延迟 {cancel['interrupt_latency_ms']}ms")
    if not ok_cancel:
        failures += 1
        print("       ->", cancel)

    if "--bench" in sys.argv:
        failures += run_bench()

    print()
    if failures == 0:
        print("ALL PASS —— 六项修复不变量、15 个入口契约与真实线程机制全部通过")
        return 0
    print(f"{failures} 项失败")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
