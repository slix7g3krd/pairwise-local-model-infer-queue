"""inferq 六项上下文窗口修复的独立自检（不依赖 pytest）。

运行：python3 smoke_inferq.py        或       python3 -I smoke_inferq.py
输出 ALL PASS 并以 0 退出；任一断言失败输出明细并以 1 退出。
"""
import json
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import ai.inferq as mod  # noqa: E402

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    if not cond:
        failures.append(name)
    print(f"[{status}] {name} {detail}")


ENTRIES = [
    "inf_priority_preempt", "inf_stream_heartbeat", "inf_switch_loaded",
    "inf_thread_isolation", "inf_cancel_decode", "inf_segment_emit",
    "load_inferq", "build_inferq", "render_inferq", "validate_inferq",
    "metrics_inferq", "audit_inferq", "fallback_inferq", "determinism_inferq",
    "replay_inferq",
]

# 0. 契约
for name in ENTRIES:
    out = getattr(mod, name)(1)
    check(f"{name}(1) ok-dict", isinstance(out, dict) and out.get("ok") is True,
          str(out.get("error", "")))
    json.dumps(out, ensure_ascii=False)

# 1/2. 预算按实际分词
cjk = "多轮对话按固定条数保留历史，早期设定被裁掉后回答前后矛盾"
code = "def f(a,b):\n    return {'k':[x for x in a if x>0]}"
check("cjk 1 token/char", mod.estimate_tokens(cjk) == len(cjk))
check("code punct counted", mod.estimate_tokens(code) > mod.legacy_estimate_tokens(code))
mixed = "foo.py 里的 parse_config 对空字符串会抛 IndexError，先判空 if not s: return None"
check("mixed underestimated by legacy",
      mod.legacy_estimate_tokens(mixed) < mod.estimate_tokens(mixed),
      f"actual={mod.estimate_tokens(mixed)} legacy={mod.legacy_estimate_tokens(mixed)}")
check("mixed underestimation >= 1.5x",
      mod.estimate_tokens(mixed) >= mod.legacy_estimate_tokens(mixed) * 1.5,
      f"actual={mod.estimate_tokens(mixed)} legacy={mod.legacy_estimate_tokens(mixed)}")

# 1. 锚点
conv = mod.build_fixture_conversation(1)
reasons = mod.compute_anchor_ids(conv.active())
first_user = next(m for m in conv.active() if m.role == "user")
latest_user = next(m for m in reversed(conv.active()) if m.role == "user")
check("system anchor", "system" in reasons["m000001"])
check("first setting anchor", "first_user_setting" in reasons[first_user.id])
check("latest user anchor", "latest_user" in reasons[latest_user.id])
check("referenced anchor", any("referenced" in r for r in reasons.values()))

# 1. 裁剪预算与锚点
tight = mod.trim_messages(conv, 80)
kept_ids = {m.id for m in tight.kept}
check("anchors survive tight budget", all(a in kept_ids for a in tight.anchors))
check("anchor overage reported", tight.anchor_over_budget is True and tight.over_by > 0)
check("legacy fixed count loses first setting",
      first_user.id not in {m.id for m in mod.fixed_window(conv.active(), 3)})

# 2. 记账与渲染一致
w = conv.active()[:4]
check("accounting == rendered tokens",
      mod.conversation_token_cost(w) == mod.estimate_tokens(mod.render_prompt(w)))

# 3. 稳定序号 / 引用
trim = mod.trim_messages(conv, 80)
check("trim is subsequence, no reorder",
      [m.id for m in trim.kept] == [m.id for m in conv.active()
                                    if m.id in {x.id for x in trim.kept}])
full_ref = mod.resolve_reference(conv, "#m0002", conv.active())
trim_ref = mod.resolve_reference(conv, "#m0002", trim.kept)
check("reference stable across trim",
      full_ref["id"] == trim_ref["id"] == "m000002" and full_ref["seq"] == trim_ref["seq"] == 2)

# 4. 前缀缓存按内容哈希
conv4 = mod.build_fixture_conversation(3)
msgs = conv4.active()
cache = mod.PrefixCache()
cache.store(conv4, msgs)
conv4.edit(msgs[3].id, msgs[3].content + "\nEDIT")
lk = cache.lookup(conv4, conv4.active())
check("prefix cut exactly at edit point", lk["reusable_prefix"] == 3, str(lk["reusable_prefix"]))
check("no stale prefix reused", cache.verify_no_stale(conv4, conv4.active(), lk))

# 5. 摘要门控
g = mod.SummaryGate()
c5 = mod.build_fixture_conversation(1)
h5 = c5.content_chain_hash(c5.active())
rec = g.request(c5, c5.active(), required_ticks=2)
check("summary hidden before ready", g.visible_text(rec.summary_id, h5) is None)
g.tick(rec.summary_id, "半截")
check("summary hidden mid-generation", g.visible_text(rec.summary_id, h5) is None)
g.tick(rec.summary_id, "完整摘要")
check("summary visible when ready", g.visible_text(rec.summary_id, h5) == "完整摘要")

# 6. 拒绝后降级重试
c6 = mod.build_fixture_conversation(7)
_, hard = mod._default_budgets(c6)
srv = mod.MockModelServer(hard_limit=hard)
res = mod.send_with_degrade(c6, srv, budget=hard, summary_text="摘要", start_legacy=True)
statuses = [a["status"] for a in res["attempts"]]
check("legacy estimate rejected first", statuses[0] == 413, str(statuses))
check("degraded to success", res["ok"] is True and res["within_limit"] is True)
check("multiple rungs tried", len(res["attempts"]) >= 2, str([a["rung"] for a in res["attempts"]]))

# 管线实质断言
v = mod.validate_inferq(1)
check("validate good/bad", v["valid_config"] and v["bad_config_rejected"]
      and all(v["invariants"].values()))
mt = mod.metrics_inferq(1)
check("metrics consistent", mt["actual_tokens"] > mt["legacy_char_tokens"]
      and mt["used_tokens"] <= mt["budget"] and mt["all_requirements_met"])
au = mod.audit_inferq(1)
check("audit clean", au["all_stages_ran"] and au["violations"] == [])
fb = mod.fallback_inferq(1)
check("fallback safe", fb["all_safe"] and fb["all_errors_structured"])
dt = mod.determinism_inferq(1)
check("deterministic", dt["deterministic"] and len(set(dt["hashes"])) == 1)
rp = mod.replay_inferq(1)
vis = [t["visible"] for t in rp["transitions"] if t["op"] == "summary_visible"]
check("replay summary gated", vis == [False, True], str(vis))
check("replay final send ok", rp["final"]["last_send_ok"] is True)

print()
if failures:
    print(f"{len(failures)} 项失败: {failures}")
    sys.exit(1)
print("ALL PASS")
sys.exit(0)
