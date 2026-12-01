"""六项上下文窗口修复的行为回归（不替换仓库自带 15 契约用例）。

直接盯住题面的六个根因，每一项都用"新实现 vs 旧实现对照 + 精确不变量"断言，
避免只测到 ``fn(1) is not None``。
"""
import json

import pytest

import ai.inferq as mod


# ---------------------------------------------------------------------------
# 0. 15 个入口的契约：fn(1) 返回可 JSON 序列化的 dict 且 ok=True
# ---------------------------------------------------------------------------
ENTRIES = [
    "inf_priority_preempt", "inf_stream_heartbeat", "inf_switch_loaded",
    "inf_thread_isolation", "inf_cancel_decode", "inf_segment_emit",
    "load_inferq", "build_inferq", "render_inferq", "validate_inferq",
    "metrics_inferq", "audit_inferq", "fallback_inferq", "determinism_inferq",
    "replay_inferq",
]


@pytest.mark.parametrize("name", ENTRIES)
def test_entry_returns_ok_dict(name):
    out = getattr(mod, name)(1)
    assert isinstance(out, dict)
    assert out.get("ok") is True, out.get("error")
    json.dumps(out)  # 必须可序列化


@pytest.mark.parametrize("name", ENTRIES)
@pytest.mark.parametrize("cfg", [None, "bad", [1, 2], {"token_budget": -1}, 3.5])
def test_entry_never_raises_on_bad_input(name, cfg):
    out = getattr(mod, name)(cfg)
    assert isinstance(out, dict)
    json.dumps(out)


# ---------------------------------------------------------------------------
# 修复 1 / 2：预算按实际分词，而不是 len(text)//4
# ---------------------------------------------------------------------------
def test_tokenizer_cjk_costs_one_token_per_char():
    text = "早期设定被裁掉后回答前后矛盾"
    assert mod.estimate_tokens(text) == len(text)


def test_tokenizer_code_punctuation_counted():
    code = "def f(a,b):\n    return {'k':[x for x in a if x>0]}"
    # 旧的 len//4 只看长度；实际分词把每个标点都算进去
    assert mod.estimate_tokens(code) > mod.legacy_estimate_tokens(code)


@pytest.mark.parametrize("text", [
    "多轮对话按固定条数保留历史，早期设定被裁掉后回答前后矛盾",
    "foo.py 里的 parse_config 对空字符串会抛 IndexError，先判空 if not s: return None",
    "日志里出现 0x1F 控制字符，用 str.replace 清除",
])
def test_legacy_estimator_underestimates_mixed_cjk_code(text):
    actual = mod.estimate_tokens(text)
    legacy = mod.legacy_estimate_tokens(text)
    assert legacy < actual
    assert actual >= legacy * 1.5


def test_accounting_matches_rendered_prompt_exactly():
    conv = mod.build_fixture_conversation(3)
    for n in (1, 3, len(conv.active())):
        window = conv.active()[:n]
        assert mod.conversation_token_cost(window) == mod.estimate_tokens(
            mod.render_prompt(window))


def test_trim_respects_token_budget_not_message_count():
    conv = mod.build_fixture_conversation(7)
    # 预算设在锚点下限之上、全量之下：应放得进且裁掉部分历史
    anchors_cost = sum(mod.message_token_cost(m) for m in conv.active()
                       if m.id in mod.compute_anchor_ids(conv.active()))
    budget = anchors_cost + 40
    assert budget < mod.conversation_token_cost(conv.active())
    trim = mod.trim_messages(conv, budget)
    assert trim.used_tokens <= budget
    assert trim.dropped
    assert trim.policy == "token_budget_anchor"


def test_anchor_over_budget_is_reported_not_pretended():
    conv = mod.build_fixture_conversation(1)
    trim = mod.trim_messages(conv, 10)  # 远小于锚点开销
    assert trim.anchor_over_budget is True
    assert trim.over_by == trim.used_tokens - 10
    # 锚点仍然齐全，不因预算不足被悄悄丢掉
    assert all(any(m.id == aid for m in trim.kept) for aid in trim.anchors)


# ---------------------------------------------------------------------------
# 修复 2 的锚点机制：系统 / 首条设定 / 最新提问 / 被引用消息
# ---------------------------------------------------------------------------
def test_anchor_reasons_cover_system_first_latest():
    conv = mod.build_fixture_conversation(1)
    reasons = mod.compute_anchor_ids(conv.active())
    assert "system" in reasons["m000001"]
    assert "first_user_setting" in reasons["m000002"]
    latest_id = conv.active()[-1].id
    assert "latest_user" in reasons[latest_id]


def test_referenced_message_becomes_anchor():
    conv = mod.Conversation(0)
    conv.add("system", "系统设定")
    a = conv.add("user", "第一条普通提问")
    conv.add("assistant", "普通回答")
    conv.add("user", "请参考 #m0002 再回答一次")
    reasons = mod.compute_anchor_ids(conv.active())
    assert "referenced" in reasons[a.id]


def test_tight_budget_keeps_all_anchors_drops_non_anchors():
    conv = mod.build_fixture_conversation(5)
    trim = mod.trim_messages(conv, 60)
    kept = {m.id for m in trim.kept}
    for aid in trim.anchors:
        assert aid in kept
    assert trim.dropped, "紧预算下应裁掉非锚点"


# ---------------------------------------------------------------------------
# 修复 3：序号稳定——裁剪不重排、引用按稳定 id
# ---------------------------------------------------------------------------
def test_message_ids_and_seqs_are_stable_across_trim():
    conv = mod.build_fixture_conversation(2)
    before = [(m.id, m.seq) for m in conv.active()]
    mod.trim_messages(conv, 100)
    after = [(m.id, m.seq) for m in conv.active()]
    assert before == after


def test_reference_resolves_to_same_message_after_trim():
    conv = mod.build_fixture_conversation(2)
    full = mod.resolve_reference(conv, "#m0002", conv.active())
    trim = mod.trim_messages(conv, 90).kept
    after = mod.resolve_reference(conv, "#m0002", trim)
    assert full["id"] == after["id"] == "m000002"
    assert full["seq"] == after["seq"] == 2


def test_reference_to_dropped_message_is_flagged_not_misresolved():
    conv = mod.build_fixture_conversation(1)
    trim = mod.trim_messages(conv, 80)
    kept = {m.id for m in trim.kept}
    dropped = next(m for m in conv.active() if m.id not in kept)
    result = mod.resolve_reference(conv, dropped.id, trim.kept)
    assert result["ok"] is True and result["id"] == dropped.id
    assert result["in_window"] is False


def test_legacy_positional_reference_drifts_after_trim():
    conv = mod.build_fixture_conversation(1)
    full = list(conv.active())
    trim = mod.trim_messages(conv, 80).kept
    drift_at = next(i for i in range(min(len(full), len(trim)))
                    if full[i].id != trim[i].id)
    assert mod.legacy_resolve_positional(full, drift_at)["id"] != \
        mod.legacy_resolve_positional(trim, drift_at)["id"]


def test_edit_keeps_id_and_seq_but_bumps_version():
    conv = mod.build_fixture_conversation(1)
    msg = conv.active()[2]
    old_hash = mod.content_hash(msg)
    edited = conv.edit(msg.id, msg.content + "（修订）")
    assert edited.id == msg.id and edited.seq == msg.seq
    assert conv.version_of(msg.id) == 2
    assert mod.content_hash(edited) != old_hash


# ---------------------------------------------------------------------------
# 修复 4：前缀缓存按内容哈希，编辑后只复用公共前缀
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("edit_index", range(10))
def test_prefix_cache_reuses_exactly_up_to_edit_point(edit_index):
    conv = mod.build_fixture_conversation(3)
    messages = conv.active()
    cache = mod.PrefixCache()
    cache.store(conv, messages)
    target = messages[edit_index]
    conv.edit(target.id, target.content + "\nEDIT")
    lookup = cache.lookup(conv, conv.active())
    assert lookup["reusable_prefix"] == edit_index
    assert cache.verify_no_stale(conv, conv.active(), lookup) is True


def test_prefix_cache_key_includes_model_and_tokenizer():
    conv = mod.build_fixture_conversation(3)
    chain = conv.content_chain(conv.active())
    k1 = mod.PrefixCache("m1", "tok-a").key_for(chain)
    k2 = mod.PrefixCache("m2", "tok-a").key_for(chain)
    k3 = mod.PrefixCache("m1", "tok-b").key_for(chain)
    assert len({k1, k2, k3}) == 3


def test_legacy_turn_count_cache_stays_stale_after_edit():
    conv = mod.build_fixture_conversation(3)
    legacy = mod.LegacyTurnCountCache()
    legacy.store("c1", len(conv.active()), "kv-old")
    msg = conv.active()[1]
    conv.edit(msg.id, "完全改写")
    # 条数没变，旧缓存照样命中 —— 这就是题面说的"按旧内容复用"
    assert legacy.lookup("c1", len(conv.active()))["hit"] is True


# ---------------------------------------------------------------------------
# 修复 5：摘要就绪门控，绝不暴露半截
# ---------------------------------------------------------------------------
def test_summary_hidden_until_ready():
    conv = mod.build_fixture_conversation(1)
    h = conv.content_chain_hash(conv.active())
    gate = mod.SummaryGate()
    rec = gate.request(conv, conv.active(), required_ticks=3)
    assert gate.visible_text(rec.summary_id, h) is None
    gate.tick(rec.summary_id, "半截一")
    assert gate.visible_text(rec.summary_id, h) is None
    gate.tick(rec.summary_id, "半截一半截二")
    assert gate.visible_text(rec.summary_id, h) is None
    gate.tick(rec.summary_id, "完整摘要文本")
    assert gate.visible_text(rec.summary_id, h) == "完整摘要文本"


def test_summary_with_stale_source_not_used_as_current():
    conv = mod.build_fixture_conversation(1)
    gate = mod.SummaryGate()
    rec = gate.request(conv, conv.active(), required_ticks=1)
    gate.tick(rec.summary_id, "旧来源摘要")
    conv.add("user", "又追加了一条")
    new_hash = conv.content_chain_hash(conv.active())
    assert gate.visible_text(rec.summary_id, new_hash) is None
    # 允许旧摘要时，返回的是完整旧摘要且显式标记 stale
    stale = gate.select_for_request(new_hash, allow_stale=True)
    assert stale is not None and stale["stale"] is True
    assert stale["text"] == "旧来源摘要"


def test_failed_summary_never_visible():
    conv = mod.build_fixture_conversation(1)
    gate = mod.SummaryGate()
    rec = gate.request(conv, conv.active())
    gate.tick(rec.summary_id, "写到一半")
    gate.fail(rec.summary_id)
    assert gate.visible_text(rec.summary_id) is None


def test_legacy_async_summary_exposes_partial():
    legacy = mod.LegacyAsyncSummary()
    legacy.start()
    legacy.background_write("先说前半句：项目 Foo")
    # 旧实现不看状态，直接交出半截
    assert legacy.read_for_request() == "先说前半句：项目 Foo"


# ---------------------------------------------------------------------------
# 修复 6：服务端拒绝后按阶梯降级重试
# ---------------------------------------------------------------------------
def test_legacy_estimate_rejected_then_degraded_to_success():
    conv = mod.build_fixture_conversation(7)
    budget, hard_limit = mod._default_budgets(conv)
    server = mod.MockModelServer(hard_limit=hard_limit)
    result = mod.send_with_degrade(
        conv, server, budget=hard_limit, summary_text="摘要",
        start_legacy=True, max_retries=2,
    )
    statuses = [a["status"] for a in result["attempts"]]
    rungs = [a["rung"] for a in result["attempts"]]
    assert statuses[0] == 413, "旧估算应被真实分词的服务端拒绝"
    assert result["ok"] is True
    assert result["within_limit"] is True
    assert result["tokens"] <= hard_limit
    assert len(rungs) >= 2
    assert all(r in mod.DEGRADE_LADDER for r in rungs)


def test_degrade_survives_impossibly_tiny_hard_limit():
    conv = mod.build_fixture_conversation(3)
    for hard in (1, 5, 10, 20):
        server = mod.MockModelServer(hard_limit=hard)
        result = mod.send_with_degrade(conv, server, budget=hard)
        assert result["ok"] is True
        assert result["tokens"] <= hard


def test_transient_error_retried_within_cap():
    conv = mod.build_fixture_conversation(3)
    server = mod.MockModelServer(hard_limit=100000, transient_failures=2)
    result = mod.send_with_degrade(conv, server, budget=100000, max_retries=2)
    assert [a["status"] for a in result["attempts"]] == [503, 503, 200]
    assert result["ok"] is True


def test_no_degrade_when_request_fits():
    conv = mod.build_fixture_conversation(3)
    server = mod.MockModelServer(hard_limit=100000)
    result = mod.send_with_degrade(conv, server, budget=100000)
    assert result["ok"] is True
    assert result["degraded"] is False
    assert len(result["attempts"]) == 1


def test_send_drops_stale_summary_unless_allowed():
    conv = mod.build_fixture_conversation(1)
    current = conv.content_chain_hash(conv.active())

    r_current = mod.send_with_degrade(
        conv, mod.MockModelServer(100000), budget=100000,
        summary_text="当前摘要", summary_chain_hash=current)
    assert r_current["summary_used"] is True

    r_stale = mod.send_with_degrade(
        conv, mod.MockModelServer(100000), budget=100000,
        summary_text="旧摘要", summary_chain_hash="deadbeef")
    assert r_stale["summary_used"] is False
    assert r_stale["summary_dropped_stale"] is True

    r_allowed = mod.send_with_degrade(
        conv, mod.MockModelServer(100000), budget=100000,
        summary_text="旧摘要", summary_chain_hash="deadbeef",
        allow_stale_summary=True)
    assert r_allowed["summary_used"] is True


# ---------------------------------------------------------------------------
# 管线入口的实质断言（不是只看 ok）
# ---------------------------------------------------------------------------
def test_validate_rejects_bad_configs():
    out = mod.validate_inferq(1)
    assert out["valid_config"] is True
    assert out["bad_config_rejected"] is True
    assert all(out["invariants"].values())


@pytest.mark.parametrize("bad_cfg", [
    {"token_budget": -1},
    {"token_budget": 10 ** 9, "hard_limit": 50},
    {"summary_ticks": -3},
    {"max_retries": -1},
])
def test_validate_reports_invalid_config_but_still_ok(bad_cfg):
    # 非法配置应被诚实判为 invalid，但校验流程本身成功（ok=True）
    out = mod.validate_inferq(bad_cfg)
    assert out["ok"] is True
    assert out["valid_config"] is False
    assert all(out["invariants"].values())


@pytest.mark.parametrize("cfg", [
    {"summary_ticks": 0}, {"summary_ticks": 1}, {"hard_limit": 10},
    {"hard_limit": 1}, {"token_budget": 50, "hard_limit": 40},
])
def test_pipeline_entries_robust_to_edge_configs(cfg):
    for name in ("build_inferq", "render_inferq", "metrics_inferq",
                 "audit_inferq", "determinism_inferq", "replay_inferq"):
        out = getattr(mod, name)(cfg)
        assert out.get("ok") is True, (name, cfg, out.get("checks"))


def test_metrics_quantities_consistent():
    out = mod.metrics_inferq(1)
    assert out["actual_tokens"] > out["legacy_char_tokens"]
    assert out["used_tokens"] <= out["budget"]
    assert out["cache_reuse_after_edit"] <= 3
    assert out["all_requirements_met"] is True


def test_audit_reports_all_stages_no_violation():
    out = mod.audit_inferq(1)
    assert out["all_stages_ran"] is True
    assert out["violations"] == []
    stages = {e["stage"] for e in out["events"]}
    assert {"load", "build", "render", "validate", "metrics",
            "summary_gate", "prefix_cache"} <= stages


def test_fallback_never_raises():
    out = mod.fallback_inferq(1)
    assert out["all_safe"] is True
    assert out["all_errors_structured"] is True
    assert out["bad_config_rejected"] is True


def test_determinism_builds_identical():
    out = mod.determinism_inferq(1)
    assert out["deterministic"] is True
    assert len(set(out["hashes"])) == 1


def test_replay_has_stable_transitions():
    out = mod.replay_inferq(1)
    assert out["ok"] is True
    assert out["step_count"] == len(out["transitions"])
    assert out["final"]["last_send_ok"] is True
    # 回放里摘要先不可见、ready 后才可见
    vis = [t for t in out["transitions"] if t["op"] == "summary_visible"]
    assert [v["visible"] for v in vis] == [False, True]
    # 编辑后 cache_lookup 的可复用前缀被截断
    lookups = [t for t in out["transitions"] if t["op"] == "cache_lookup"]
    assert lookups[1]["reusable_prefix"] < lookups[0]["reusable_prefix"] if len(lookups) > 1 else True
