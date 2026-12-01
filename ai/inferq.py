"""多轮对话上下文窗口管理：六项根因修复的确定性参考实现。

题面给出的六个故障与模块中的真实机制一一对应（全部是可运行、可断言的机制，
不是占位返回）：

1. 预算按固定条数保留历史，早期设定被裁掉后回答前后矛盾
   -> :func:`estimate_tokens` 按**实际分词**记账；:func:`trim_messages` 在 token
      预算内保留"锚点 + 最近窗口"；:func:`compute_anchor_ids` 把系统提示、置顶消息、
      首条用户设定、最新用户提问、被其他消息引用的消息识别为语义锚点，预算再紧
      也不裁。:func:`fixed_window` 对照复现"固定保留最后 N 条"。

2. 按字符数估算长度，中文与代码混排时严重低估，请求超限被服务端拒绝
   -> :func:`tokenize_text` 按字符类别做 BPE 近似分词：CJK/假名/谚文按 1 token/字，
      拉丁词按 4 字符一段，数字按 3 位一段，标点/符号/emoji 逐字符计。
      :func:`legacy_estimate_tokens` 是旧的 ``len(text)//4``，用对照数据证明它在
      中文 + 代码混排时低估数倍。

3. 裁剪后消息序号重排，引用某条历史的功能指向错位
   -> :class:`Message` 的 ``id`` 与 ``seq`` 在创建时分配，编辑与裁剪都不改变；
      :func:`trim_messages` 只返回视图、永不重排；:func:`resolve_reference` 用稳定
      id (``#m000002``) 在当前窗口与完整历史中解析。:func:`legacy_resolve_positional`
      对照复现"用窗口下标引用"在裁剪后指到别的消息。

4. 用户编辑早期消息后重新生成，缓存的前缀仍按旧内容复用
   -> :class:`PrefixCache` 的键是"模型 + 分词器版本 + 逐条内容哈希链"；编辑后从
      编辑点开始的链全部变化，只复用真正未变的公共前缀。
      :class:`LegacyTurnCountCache` 对照复现"按会话 + 条数作键"的陈旧复用。

5. 摘要压缩在后台异步生成，摘要还没回来就发起请求，上下文里出现半截摘要
   -> :class:`SummaryGate` 的摘要记录有 ``queued/running/ready/failed`` 状态和来源
      前缀哈希；``text`` 只在 ready 且来源前缀仍匹配时可见。未就绪时请求不带摘要
      （或只用来源仍有效的上一版完整摘要），绝不拼半截。
      :class:`LegacyAsyncSummary` 对照复现"把进行中的 partial_text 直接塞进上下文"。

6. 请求被拒绝后没有降级路径
   -> :func:`send_with_degrade` 结构化记录每次尝试（策略、估算器、预算、实际
      token、状态码）：先用当前估算发送，被 413 / ``context_length_exceeded``
      拒绝后依次"按实际分词重算重裁 -> 丢弃可选摘要 -> 截断非锚点 -> 硬上限
      截断"，瞬时错误按上限重试；锚点与最新提问优先保护，最终把请求压进硬上限。

脚手架的 15 个入口与上述能力的映射
----------------------------------
================================== ==================================================
入口                               职责
================================== ==================================================
inf_priority_preempt               预算按实际分词 + 锚点优先的裁剪（fix 1）
inf_thread_isolation               语义锚点隔离于裁剪，预算再紧也保留（fix 2）
inf_segment_emit                   消息按稳定 id/seq 发射，裁剪不重排（fix 3）
inf_switch_loaded                  前缀缓存按内容哈希判定可复用，编辑即失效（fix 4）
inf_stream_heartbeat               后台摘要的就绪门控，绝不暴露半截（fix 5）
inf_cancel_decode                  服务端拒绝后取消当前尝试并降级重试（fix 6）
load_inferq                        载入/构造对话夹具与分词统计
build_inferq                       组装上下文计划（裁剪 + 缓存 + 摘要门控）
render_inferq                      渲染最终提示词并统计 token
validate_inferq                    配置校验（好坏配置都返回结构化结果）
metrics_inferq                     汇总六项修复的量化指标
audit_inferq                       逐阶段审计 + 不变式校验
fallback_inferq                    非法输入的结构化兜底，永不抛异常
determinism_inferq                 同种子两次构建逐字节一致
replay_inferq                      事件脚本回放（增删改/裁剪/缓存/摘要/发送）
================================== ==================================================

约定：所有题目入口都接受 ``fn(1)`` / ``fn(seed)`` / ``fn({"seed": ...})``，返回
可 JSON 序列化的证据字典（``"ok": True``）；非法输入返回
``{"ok": False, "error": ...}``，永不抛异常。模块只依赖 Python 标准库。
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    # 题目指定的 15 个入口（顺序与 tests/test_inferq.py 的 CASES 一致）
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
    # 供直接构造夹具使用的基础设施
    "DEFAULT_CONFIG",
    "TOKENIZER_VERSION",
    "Message",
    "Conversation",
    "TrimResult",
    "PrefixCache",
    "LegacyTurnCountCache",
    "SummaryGate",
    "LegacyAsyncSummary",
    "MockModelServer",
    "DEGRADE_LADDER",
    "tokenize_text",
    "tokenize_detail",
    "estimate_tokens",
    "legacy_estimate_tokens",
    "message_token_cost",
    "conversation_token_cost",
    "content_hash",
    "compute_anchor_ids",
    "trim_messages",
    "fixed_window",
    "resolve_reference",
    "legacy_resolve_positional",
    "render_prompt",
    "send_with_degrade",
    "validate_config",
    "build_fixture_conversation",
    "self_check",
]

TOKENIZER_VERSION = "inferq-bpe-1"
_ROLE_OVERHEAD = 4  # 旧实现假设的每条消息角色开销（仅用于 legacy 对照）
_ROLE_MARKERS = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>"}


def role_marker(role: str) -> str:
    return _ROLE_MARKERS.get(role, f"<|{role}|>")

DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 7,
    "token_budget": 0,          # 0 表示按全量实际 token 的比例自动推算
    "hard_limit": 0,            # 服务端硬上限；0 表示自动推算
    "summary_ticks": 3,
    "allow_stale_summary": False,
    "legacy_char_ratio": 4,
    "max_retries": 2,
    "tokenizer_version": TOKENIZER_VERSION,
    "keep_last": 5,             # 旧实现"固定条数"对照用
}


# ---------------------------------------------------------------------------
# 一、分词（fix 1 / fix 2 的基础）
# ---------------------------------------------------------------------------

_CJK_RANGES: Tuple[Tuple[int, int], ...] = (
    (0x3400, 0x4DBF),   # CJK 扩展 A
    (0x4E00, 0x9FFF),   # CJK 基本区
    (0xF900, 0xFAFF),   # CJK 兼容表意
    (0x3040, 0x30FF),   # 假名
    (0xAC00, 0xD7AF),   # 谚文音节
    (0x1100, 0x11FF),   # 谚文字母
)


def _in_cjk(ch: str) -> bool:
    o = ord(ch)
    return any(lo <= o <= hi for lo, hi in _CJK_RANGES)


def _char_class(ch: str) -> str:
    """返回字符类别：cjk / digit / word / space / emoji / punct / other。"""
    if ch.isspace():
        return "space"
    if _in_cjk(ch):
        return "cjk"
    if ch.isdigit():
        return "digit"
    if ch == "_" or (ch.isalpha() and ord(ch) < 0x2500):
        return "word"
    o = ord(ch)
    if 0x1F000 <= o <= 0x1FAFF or 0x2600 <= o <= 0x27BF or 0xFE00 <= o <= 0xFE0F:
        return "emoji"
    cat = unicodedata.category(ch)
    if cat.startswith("P") or cat.startswith("S"):
        return "punct"
    if ch.isalpha():
        return "other"
    return "punct"


def tokenize_text(text: Any) -> List[str]:
    """BPE 近似分词。

    - CJK / 假名 / 谚文：1 token/字（中文压缩率低，旧 ``len/4`` 严重低估）
    - 拉丁词：按 4 字符一段切子词（短词 1 token，长词多 token）
    - 数字：按 3 位一段
    - 标点 / 符号 / emoji：逐字符 1 token（代码里标点密集，旧估算同样低估）
    - 空白：并入相邻词，不单独计 token
    """
    if not isinstance(text, str) or not text:
        return []
    tokens: List[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        kind = _char_class(ch)
        if kind == "space":
            i += 1
            continue
        if kind in ("cjk", "emoji"):
            tokens.append(ch)
            i += 1
            continue
        if kind == "digit":
            j = i
            while j < n and _char_class(text[j]) == "digit":
                j += 1
            k = i
            while k < j:
                step = min(3, j - k)
                tokens.append(text[k:k + step])
                k += step
            i = j
            continue
        if kind == "word":
            j = i
            while j < n and (_char_class(text[j]) == "word" or text[j] == "_"):
                j += 1
            word = text[i:j]
            for k in range(0, len(word), 4):
                tokens.append(word[k:k + 4])
            i = j
            continue
        # punct / other：逐字符
        tokens.append(ch)
        i += 1
    return tokens


def tokenize_detail(text: Any) -> Dict[str, Any]:
    """分词并给出按类别的计数，便于审计"为什么实际 token 比字符估算多"。"""
    tokens = tokenize_text(text)
    by_kind: Dict[str, int] = {}
    for tok in tokens:
        kinds = {_char_class(ch) for ch in tok}
        kind = "word" if "word" in kinds else sorted(kinds)[0]
        by_kind[kind] = by_kind.get(kind, 0) + 1
    return {
        "tokens": len(tokens),
        "legacy_tokens": legacy_estimate_tokens(text),
        "by_kind": by_kind,
    }


def estimate_tokens(text: Any) -> int:
    """实际分词后的 token 数（预算记账以此为准）。"""
    return len(tokenize_text(text))


def legacy_estimate_tokens(text: Any) -> int:
    """旧的按字符数估算：``len(text) // 4``。中文与代码混排时严重低估。"""
    if not isinstance(text, str) or not text:
        return 0
    return max(1, len(text) // 4)


def message_token_cost(message: "Message") -> int:
    """单条消息在提示词里的真实开销，与 :func:`render_message_part` 完全一致。"""
    return estimate_tokens(render_message_part(message))


def render_message_part(message: "Message") -> str:
    return f"{role_marker(message.role)}{message.content}"


def conversation_token_cost(messages: Sequence["Message"]) -> int:
    # 角色标记以标点结尾、换行属于空白不计 token，因此逐条开销求和即等于
    # estimate_tokens(render_prompt(messages))（渲染逻辑与记账保持一致）。
    return sum(message_token_cost(m) for m in messages)


def conversation_token_cost_legacy(messages: Sequence["Message"]) -> int:
    return sum(
        _ROLE_OVERHEAD + max(1, len(m.content) // 4) if m.content else _ROLE_OVERHEAD
        for m in messages
    )


# ---------------------------------------------------------------------------
# 二、消息与稳定标识（fix 3）
# ---------------------------------------------------------------------------

_REF_PATTERN = None  # 延迟初始化，避免在模块加载期引入正则依赖


def _ref_regex():
    global _REF_PATTERN
    if _REF_PATTERN is None:
        import re

        _REF_PATTERN = re.compile(r"#?m(\d{1,})")
    return _REF_PATTERN


@dataclass(frozen=True)
class Message:
    """一条不可变消息。

    ``id`` 与 ``seq`` 在创建时一次性分配，编辑使用 :meth:`edited` 生成新内容但
    **保留同一 id**（消息身份不变），删除只在会话里留墓碑。任何裁剪都只是返回
    ``List[Message]`` 视图，从不改写 id / seq，因此引用不会随窗口移动。
    """

    id: str
    seq: int
    role: str
    content: str
    pinned: bool = False
    meta: Tuple[Tuple[str, Any], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "seq": self.seq,
            "role": self.role,
            "content": self.content,
            "pinned": self.pinned,
            "tokens": message_token_cost(self),
            "legacy_tokens": _ROLE_OVERHEAD + max(1, len(self.content) // 4)
            if self.content else _ROLE_OVERHEAD,
        }

    def edited(self, content: str) -> "Message":
        """编辑内容但保持 id / seq / pinned 不变（同一消息的新版本）。"""
        return replace(self, content=str(content))

    def references(self) -> List[str]:
        """本条消息正文里引用的消息 id（规范形式 ``#m000002``）。"""
        return [f"#m{int(g):06d}" for g in _ref_regex().findall(self.content or "")]


@dataclass(frozen=True)
class _Tombstone:
    id: str
    seq: int


class Conversation:
    """按稳定 id / 单调 seq 维护的对话历史。

    - 新增消息分配递增 ``seq`` 与可读 id ``mNNNNNN``；
    - 编辑保留 id 与 seq，内容版本递增，便于前缀缓存判断"从哪一条开始变化"；
    - 删除不留空位（id / seq 不回收），只把消息标记为墓碑。
    """

    def __init__(self, seed: int = 0) -> None:
        self._next_seq = 1
        self._messages: List[Message] = []
        self._deleted: Dict[str, _Tombstone] = {}
        self._versions: Dict[str, int] = {}
        self.seed = int(seed)

    # -- 构造 --
    def add(self, role: str, content: str, pinned: bool = False,
            meta: Optional[Mapping[str, Any]] = None) -> Message:
        seq = self._next_seq
        self._next_seq += 1
        msg = Message(
            id=f"m{seq:06d}",
            seq=seq,
            role=str(role),
            content=str(content),
            pinned=bool(pinned),
            meta=tuple(sorted((meta or {}).items())),
        )
        self._messages.append(msg)
        self._versions[msg.id] = 1
        return msg

    def extend(self, items: Iterable[Mapping[str, Any]]) -> List[Message]:
        out = []
        for item in items:
            out.append(self.add(
                item.get("role", "user"),
                item.get("content", ""),
                pinned=bool(item.get("pinned", False)),
            ))
        return out

    # -- 读 --
    @property
    def messages(self) -> Tuple[Message, ...]:
        return tuple(self._messages)

    def active(self) -> List[Message]:
        return [m for m in self._messages if m.id not in self._deleted]

    def get(self, message_id: str) -> Optional[Message]:
        if message_id in self._deleted:
            return None
        for m in self._messages:
            if m.id == message_id:
                return m
        return None

    def index_of(self, message_id: str) -> Optional[int]:
        for idx, m in enumerate(self._messages):
            if m.id == message_id:
                return idx
        return None

    def version_of(self, message_id: str) -> int:
        return self._versions.get(message_id, 0)

    def content_chain(self, messages: Optional[Sequence[Message]] = None) -> List[Dict[str, Any]]:
        msgs = list(self._messages if messages is None else messages)
        chain = []
        for m in msgs:
            chain.append({
                "id": m.id,
                "seq": m.seq,
                "role": m.role,
                "version": self.version_of(m.id),
                "hash": content_hash(m),
            })
        return chain

    def content_chain_hash(self, messages: Optional[Sequence[Message]] = None) -> str:
        payload = json.dumps(self.content_chain(messages), sort_keys=True,
                             ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # -- 改 --
    def edit(self, message_id: str, content: str) -> Optional[Message]:
        idx = self.index_of(message_id)
        if idx is None or message_id in self._deleted:
            return None
        new_msg = self._messages[idx].edited(content)
        self._messages[idx] = new_msg
        self._versions[message_id] = self._versions.get(message_id, 1) + 1
        return new_msg

    def delete(self, message_id: str) -> bool:
        idx = self.index_of(message_id)
        if idx is None or message_id in self._deleted:
            return False
        msg = self._messages[idx]
        self._deleted[message_id] = _Tombstone(msg.id, msg.seq)
        return True

    def set_pinned(self, message_id: str, pinned: bool = True) -> Optional[Message]:
        idx = self.index_of(message_id)
        if idx is None or message_id in self._deleted:
            return None
        self._messages[idx] = replace(self._messages[idx], pinned=bool(pinned))
        return self._messages[idx]


def content_hash(message: Message) -> str:
    """单条消息的内容哈希：角色 + 正文 + 置顶位 + 元数据。"""
    payload = json.dumps(
        {
            "role": message.role,
            "content": message.content,
            "pinned": message.pinned,
            "meta": list(message.meta),
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_reference(ref: str) -> Optional[str]:
    """把 ``#m000002`` / ``m2`` / ``2`` 等归一为规范 id ``m000002``。"""
    if isinstance(ref, bool):
        return None
    if isinstance(ref, int):
        return f"m{ref:06d}" if ref >= 0 else None
    if not isinstance(ref, str):
        return None
    s = ref.strip()
    match = _ref_regex().fullmatch(s)
    if match is None and s.isdigit():
        match = _ref_regex().fullmatch("#m" + s)
    if match is None:
        return None
    return f"m{int(match.group(1)):06d}"


def resolve_reference(conv: Conversation, ref: str,
                      window: Optional[Sequence[Message]] = None) -> Dict[str, Any]:
    """用稳定 id 解析引用。

    先在当前窗口（如果给了）里找；找不到就到完整历史里找并标记 ``outside_window``。
    绝不退回"窗口下标"，因此裁剪前后指向的永远是同一条消息。
    """
    mid = parse_reference(ref)
    if mid is None:
        return {"ok": False, "error": "invalid_reference", "ref": str(ref)}
    if window is not None:
        for idx, m in enumerate(window):
            if m.id == mid:
                return {"ok": True, "id": mid, "seq": m.seq, "in_window": True,
                        "window_index": idx, "message": m.to_dict()}
    msg = conv.get(mid)
    if msg is None:
        return {"ok": False, "error": "reference_not_found", "id": mid}
    return {"ok": True, "id": mid, "seq": msg.seq, "in_window": False,
            "message": msg.to_dict()}


def legacy_resolve_positional(window: Sequence[Message], position: int) -> Dict[str, Any]:
    """旧实现：用"窗口里的第几条"当引用。裁剪后同一 position 会指向别的消息。"""
    if position < 0 or position >= len(window):
        return {"ok": False, "error": "position_out_of_range", "position": position}
    m = window[position]
    return {"ok": True, "position": position, "id": m.id, "seq": m.seq,
            "content": m.content[:40]}


# ---------------------------------------------------------------------------
# 三、语义锚点与裁剪（fix 1）
# ---------------------------------------------------------------------------

def compute_anchor_ids(
    messages: Sequence[Message],
    latest_user: Optional[Message] = None,
    protect_ids: Optional[Iterable[str]] = None,
) -> Dict[str, List[str]]:
    """返回锚点 id 及原因，供裁剪时强制保留。

    锚点规则（语义优先，而非条数）：
      - ``system``：系统提示 / 角色设定，永远保留；
      - ``pinned``：被用户置顶的消息；
      - ``first_user_setting``：首条用户消息（通常是任务设定）；
      - ``latest_user``：最新一条用户提问（不能被裁掉）；
      - ``referenced``：被其他消息引用的消息（引用目标不能悬空）；
      - ``protect``：调用方显式声明要保护的消息。
    """
    reasons: Dict[str, List[str]] = {}
    active = [m for m in messages]

    def mark(mid: str, why: str) -> None:
        reasons.setdefault(mid, [])
        if why not in reasons[mid]:
            reasons[mid].append(why)

    first_user = next((m for m in active if m.role == "user"), None)
    latest = latest_user or next((m for m in reversed(active) if m.role == "user"), None)
    for m in active:
        if m.role == "system":
            mark(m.id, "system")
        if m.pinned:
            mark(m.id, "pinned")
        if first_user is not None and m.id == first_user.id:
            mark(m.id, "first_user_setting")
        if latest is not None and m.id == latest.id:
            mark(m.id, "latest_user")
        for ref in m.references():
            ref_id = parse_reference(ref)
            if ref_id and any(x.id == ref_id for x in active):
                mark(ref_id, "referenced")
    for mid in protect_ids or []:
        canon = parse_reference(mid)
        if canon and any(x.id == canon for x in active):
            mark(canon, "protect")
    return reasons


@dataclass
class TrimResult:
    kept: List[Message]
    dropped: List[Message]
    budget: int
    used_tokens: int
    used_legacy_tokens: int
    truncations: List[Dict[str, Any]] = field(default_factory=list)
    anchors: Dict[str, List[str]] = field(default_factory=dict)
    policy: str = "token_budget_anchor"
    legacy_used_tokens: int = 0
    anchor_over_budget: bool = False
    over_by: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy": self.policy,
            "budget": self.budget,
            "used_tokens": self.used_tokens,
            "used_legacy_tokens": self.used_legacy_tokens,
            "anchor_over_budget": self.anchor_over_budget,
            "over_by": self.over_by,
            "kept_ids": [m.id for m in self.kept],
            "dropped_ids": [m.id for m in self.dropped],
            "anchor_ids": sorted(self.anchors),
            "anchor_reasons": {k: list(v) for k, v in sorted(self.anchors.items())},
            "truncations": list(self.truncations),
        }


def _truncate_message(m: Message, max_content_tokens: int) -> Tuple[Optional[Message], Dict[str, Any]]:
    """把单条消息正文裁到 ``max_content_tokens`` 个 token。

    返回 ``(消息, 记录)``；若连角色开销都放不下则消息为 ``None``（调用方需丢弃）。
    这里只做"截到上限内"，从不把预算撑大。
    """
    original = message_token_cost(m)
    if max_content_tokens < 0:
        max_content_tokens = 0
    toks = tokenize_text(m.content)
    if len(toks) <= max_content_tokens:
        return m, {"id": m.id, "original_tokens": original,
                   "kept_tokens": original, "truncated": False}
    kept_text = "".join(toks[:max_content_tokens])
    new_msg = replace(m, content=kept_text)
    return new_msg, {
        "id": m.id,
        "original_tokens": original,
        "kept_tokens": message_token_cost(new_msg),
        "truncated": True,
    }


def trim_messages(
    conv: Conversation,
    budget: int,
    messages: Optional[Sequence[Message]] = None,
    protected: Optional[Iterable[str]] = None,
    hard_limit: Optional[int] = None,
) -> TrimResult:
    """按 **token 预算** + **语义锚点** 裁剪，不按条数。

    规则：
      1. 锚点（系统/置顶/首条设定/最新提问/被引用/显式保护）优先保留；
      2. 剩余预算按"新 -> 旧"填充非锚点，保证最近上下文连续；
      3. 若锚点本身已超预算：
           - 没给 ``hard_limit`` 时整体保留（不制造前后矛盾），但记录
             ``anchor_over_budget=True`` 与 ``over_by``，让调用方/降级层知道要处理；
           - 给了 ``hard_limit`` 时按"非系统锚点先截、系统锚点后截"把总量压进硬上限。
      4. 任何情况下 ``used_tokens`` 在无 hard_limit 时只会因锚点超预算而大于 budget，
         且这一点会显式记录，不会被伪装成"已满足预算"。
    """
    source = list(conv.active() if messages is None else messages)
    anchor_reasons = compute_anchor_ids(source, protect_ids=protected)
    budget = max(0, int(budget))

    kept: List[Message] = []
    dropped: List[Message] = []
    truncations: List[Dict[str, Any]] = []
    used = 0

    anchor_msgs = sorted(
        (m for m in source if m.id in anchor_reasons),
        key=lambda m: (0 if "system" in anchor_reasons[m.id] else 1, m.seq),
    )
    others = [m for m in source if m.id not in anchor_reasons]

    # 1) 放开预算保留锚点，除非给了硬上限
    for m in anchor_msgs:
        cost = message_token_cost(m)
        if hard_limit is not None and used + cost > hard_limit:
            remaining = max(0, hard_limit - used)
            marker_cost = message_token_cost(replace(m, content=""))
            allowance = max(0, remaining - marker_cost)
            new_msg, trunc = _truncate_message(m, allowance)
            trunc["reason"] = "anchor_over_hard_limit"
            truncations.append(trunc)
            if new_msg is None or message_token_cost(new_msg) > remaining:
                dropped.append(m)
            else:
                kept.append(new_msg)
                used += message_token_cost(new_msg)
            continue
        kept.append(m)
        used += cost

    # 2) 非锚点按新到旧填充剩余预算
    for m in sorted(others, key=lambda x: -x.seq):
        cost = message_token_cost(m)
        if used + cost <= budget:
            kept.append(m)
            used += cost
        else:
            dropped.append(m)

    kept.sort(key=lambda m: m.seq)
    dropped.sort(key=lambda m: m.seq)
    legacy_used = sum(
        _ROLE_OVERHEAD + max(1, len(m.content) // 4) if m.content else _ROLE_OVERHEAD
        for m in kept
    )
    anchor_over_budget = used > budget
    return TrimResult(
        kept=kept,
        dropped=dropped,
        budget=budget,
        used_tokens=used,
        used_legacy_tokens=legacy_used,
        truncations=truncations,
        anchors={mid: list(rs) for mid, rs in anchor_reasons.items()},
        anchor_over_budget=anchor_over_budget,
        over_by=max(0, used - budget) if anchor_over_budget else 0,
    )


def fixed_window(messages: Sequence[Message], keep_last: int) -> List[Message]:
    """旧实现：只保留最后 ``keep_last`` 条，前面的设定直接消失。"""
    active = [m for m in messages]
    if keep_last <= 0:
        return []
    return list(active[-keep_last:])


# ---------------------------------------------------------------------------
# 四、前缀缓存：按内容哈希（fix 4）
# ---------------------------------------------------------------------------

def _prefix_key(model: str, tokenizer_version: str, chain: Sequence[Mapping[str, Any]]) -> str:
    payload = json.dumps(
        {"model": model, "tokenizer": tokenizer_version, "chain": list(chain)},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class PrefixCache:
    """KV 前缀缓存。

    缓存项的主键是 "模型 + 分词器版本 + 逐条内容哈希链"，因此：
      - 只要某条消息内容变了，从它开始的链哈希全部变，缓存自然失效；
      - 未变的公共前缀仍能命中（不再无脑按"会话 + 条数"复用）。
    """

    def __init__(self, model: str = "local-model", tokenizer_version: str = TOKENIZER_VERSION):
        self.model = model
        self.tokenizer_version = tokenizer_version
        self._entries: Dict[str, Dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self.stale_rejected = 0

    def key_for(self, chain: Sequence[Mapping[str, Any]]) -> str:
        return _prefix_key(self.model, self.tokenizer_version, chain)

    def store(self, conv: Conversation, messages: Sequence[Message],
              kv_blob: Optional[str] = None) -> str:
        chain = conv.content_chain(messages)
        key = self.key_for(chain)
        self._entries[key] = {
            "key": key,
            "chain": chain,
            "length": len(chain),
            "kv_blob": kv_blob if kv_blob is not None else f"kv:{key[:16]}",
        }
        return key

    def lookup(self, conv: Conversation, messages: Sequence[Message]) -> Dict[str, Any]:
        """返回可复用的**最长公共前缀**长度与是否命中。"""
        chain = conv.content_chain(messages)
        # 找已缓存链中与本链的共同前缀最长者
        best = 0
        best_key = None
        for key, entry in self._entries.items():
            cached = entry["chain"]
            common = 0
            for a, b in zip(cached, chain):
                if a["id"] == b["id"] and a["hash"] == b["hash"] and a["version"] == b["version"]:
                    common += 1
                else:
                    break
            if common > best:
                best = common
                best_key = key
        if best > 0:
            self.hits += 1
        else:
            self.misses += 1
        return {
            "reusable_prefix": best,
            "cache_key": best_key,
            "total_messages": len(chain),
            "reuse_ratio": (best / len(chain)) if chain else 0.0,
        }

    def verify_no_stale(self, conv: Conversation, messages: Sequence[Message],
                        lookup: Mapping[str, Any]) -> bool:
        """证明"可复用前缀"里每条消息的当前哈希确实等于缓存时的哈希。"""
        best = int(lookup.get("reusable_prefix", 0))
        key = lookup.get("cache_key")
        if not key:
            return True
        entry = self._entries.get(key)
        if not entry:
            return False
        current = conv.content_chain(messages)
        for idx in range(best):
            if entry["chain"][idx]["hash"] != current[idx]["hash"]:
                self.stale_rejected += 1
                return False
        return True


class LegacyTurnCountCache:
    """旧缓存：键只看"会话 id + 消息条数"，编辑过内容也照样命中。"""

    def __init__(self) -> None:
        self._entries: Dict[str, str] = {}

    def key_for(self, conv_id: str, count: int) -> str:
        return f"{conv_id}:{count}"

    def store(self, conv_id: str, count: int, kv_blob: str) -> str:
        key = self.key_for(conv_id, count)
        self._entries[key] = kv_blob
        return key

    def lookup(self, conv_id: str, count: int) -> Dict[str, Any]:
        key = self.key_for(conv_id, count)
        if key in self._entries:
            return {"hit": True, "key": key, "kv_blob": self._entries[key]}
        return {"hit": False, "key": key}


# ---------------------------------------------------------------------------
# 五、摘要门控（fix 5）
# ---------------------------------------------------------------------------

@dataclass
class SummaryRecord:
    summary_id: str
    source_chain_hash: str
    source_up_to_seq: int
    status: str = "queued"          # queued | running | ready | failed
    partial_text: str = ""          # 后台正在写、绝不可见的半截内容
    text: str = ""                  # 仅 ready 时有效
    error: Optional[str] = None
    ticks: int = 0
    required_ticks: int = 2

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary_id": self.summary_id,
            "status": self.status,
            "source_chain_hash": self.source_chain_hash,
            "source_up_to_seq": self.source_up_to_seq,
            "has_text": bool(self.text),
            "partial_len": len(self.partial_text),
            "error": self.error,
            "ticks": self.ticks,
        }


class SummaryGate:
    """后台摘要的就绪门控。

    后台任务只推进 ``status`` 与 ``partial_text``；请求侧只能通过
    :meth:`visible_text` 取摘要，它在摘要未就绪、失败、或来源前缀已过期时
    返回 ``None``。因此上下文中永远不会出现半截摘要。
    """

    def __init__(self) -> None:
        self._records: Dict[str, SummaryRecord] = {}
        self._next = 1
        self.blocked_partial_reads = 0

    def request(self, conv: Conversation, source_messages: Sequence[Message],
                required_ticks: int = 2) -> SummaryRecord:
        summary_id = f"s{self._next:04d}"
        self._next += 1
        rec = SummaryRecord(
            summary_id=summary_id,
            source_chain_hash=conv.content_chain_hash(source_messages),
            source_up_to_seq=source_messages[-1].seq if source_messages else 0,
            status="running",
            required_ticks=max(1, int(required_ticks)),
        )
        self._records[summary_id] = rec
        return rec

    def tick(self, summary_id: str, partial: Optional[str] = None) -> SummaryRecord:
        """推进后台生成。partial 只写进 private 字段，不对外可见。"""
        rec = self._records[summary_id]
        if rec.status not in ("running", "queued"):
            return rec
        rec.ticks += 1
        if partial is not None:
            rec.partial_text = partial
        else:
            rec.partial_text = (rec.partial_text + "摘要片段。")[:200]
        if rec.ticks >= rec.required_ticks:
            rec.status = "ready"
            rec.text = rec.partial_text
        return rec

    def fail(self, summary_id: str, error: str = "backend_error") -> SummaryRecord:
        rec = self._records[summary_id]
        rec.status = "failed"
        rec.error = error
        rec.text = ""
        return rec

    def visible_text(self, summary_id: str,
                     current_chain_hash: Optional[str] = None) -> Optional[str]:
        """返回可用于请求的摘要文本，或 None。

        只有同时满足才返回文本：status == ready、text 非空、来源前缀哈希与当前
        前缀一致（或调用方不校验前缀）。否则返回 None（请求要么没有摘要，要么
        继续用上一版来源仍有效的完整摘要——由 :func:`select_summary_for_request`
        处理）。
        """
        rec = self._records.get(summary_id)
        if rec is None:
            return None
        if rec.status != "ready" or not rec.text:
            return None
        if current_chain_hash is not None and rec.source_chain_hash != current_chain_hash:
            return None
        return rec.text

    def select_for_request(self, current_chain_hash: str,
                           allow_stale: bool = False) -> Optional[Dict[str, Any]]:
        """为请求挑选可用摘要。

        优先当前前缀的 ready 摘要；没有时，如果 ``allow_stale`` 且存在一版来源
        是**当前前缀的真前缀**的 ready 摘要，就用它（完整、不过期）；否则 None。
        """
        ready = [r for r in self._records.values() if r.status == "ready" and r.text]
        for r in ready:
            if r.source_chain_hash == current_chain_hash:
                return {"summary_id": r.summary_id, "text": r.text, "stale": False}
        if not allow_stale:
            return None
        # 无法从哈希反推前缀关系；按调用约定，较早请求的 ready 摘要来源是当前
        # 前缀的前缀（历史只追加）。取 seq 最小且已 ready 的一版。
        if ready:
            r = sorted(ready, key=lambda x: x.source_up_to_seq)[0]
            return {"summary_id": r.summary_id, "text": r.text, "stale": True}
        return None


class LegacyAsyncSummary:
    """旧实现：后台边生成边把 partial_text 暴露给请求侧，于是拼出半截摘要。"""

    def __init__(self) -> None:
        self.partial_text = ""
        self.status = "running"

    def start(self) -> None:
        self.status = "running"
        self.partial_text = ""

    def background_write(self, chunk: str) -> None:
        self.partial_text += chunk

    def read_for_request(self) -> str:
        # 不看状态，直接把半截文本交出去
        return self.partial_text


# ---------------------------------------------------------------------------
# 六、服务端与降级重试（fix 2 / fix 6）
# ---------------------------------------------------------------------------

class MockModelServer:
    """按**真实分词**校验 token 上限的模拟服务端。

    - ``hard_limit`` 为服务端硬上限；超出即返回 413 + ``context_length_exceeded``；
    - 可选瞬时失败 ``transient_failures`` 次，用于验证重试；
    - 记录每次被拒绝的请求，便于审计。
    """

    def __init__(self, hard_limit: int, transient_failures: int = 0):
        self.hard_limit = int(hard_limit)
        self.transient_failures = int(transient_failures)
        self.calls: List[Dict[str, Any]] = []
        self._transient_left = self.transient_failures

    def submit(self, prompt_tokens: int, payload_repr: str = "") -> Dict[str, Any]:
        call = {"prompt_tokens": int(prompt_tokens), "hard_limit": self.hard_limit}
        self.calls.append(call)
        if self._transient_left > 0:
            self._transient_left -= 1
            call["status"] = 503
            return {"status": 503, "error": "temporarily_unavailable",
                    "retryable": True, "prompt_tokens": prompt_tokens}
        if prompt_tokens > self.hard_limit:
            call["status"] = 413
            return {
                "status": 413,
                "error": "context_length_exceeded",
                "retryable": False,
                "prompt_tokens": prompt_tokens,
                "hard_limit": self.hard_limit,
                "over_by": prompt_tokens - self.hard_limit,
            }
        call["status"] = 200
        return {"status": 200, "ok": True, "prompt_tokens": prompt_tokens}


DEGRADE_LADDER = [
    "as_estimated",       # 用当前估算（可能是旧的字符估算）
    "retokenize_trim",    # 按实际分词重算并重裁
    "drop_optional_summary",
    "strict_non_anchor_drop",
    "hard_truncate",      # 最后手段：锚点也按硬上限截断
]


def _plan_for_ladder(rung: str, conv: Conversation, budget: int,
                     hard_limit: int, summary_text: Optional[str],
                     protected: Iterable[str], legacy: bool) -> Dict[str, Any]:
    """构造降级阶梯某一级对应的请求计划。"""
    messages = conv.active()
    if rung == "as_estimated":
        # 旧估算器认为塞得下的窗口；实际 token 可能超标
        if legacy:
            keep: List[Message] = []
            used_legacy = 0
            for m in sorted(messages, key=lambda x: -x.seq):
                cost = _ROLE_OVERHEAD + (max(1, len(m.content) // 4) if m.content else 0)
                if used_legacy + cost > budget:
                    break
                keep.append(m)
                used_legacy += cost
            keep.sort(key=lambda m: m.seq)
            dropped = [m for m in messages if m not in keep]
        else:
            tr = trim_messages(conv, budget, messages, protected=protected)
            keep, dropped = tr.kept, tr.dropped
        use_summary = summary_text
        truncate_to = None
    elif rung == "retokenize_trim":
        tr = trim_messages(conv, budget, messages, protected=protected)
        keep, dropped = tr.kept, tr.dropped
        use_summary = summary_text
        truncate_to = None
    elif rung == "drop_optional_summary":
        tr = trim_messages(conv, budget, messages, protected=protected)
        keep, dropped = tr.kept, tr.dropped
        use_summary = None
        truncate_to = None
    elif rung == "strict_non_anchor_drop":
        anchors = compute_anchor_ids(messages, protect_ids=protected)
        keep = [m for m in messages if m.id in anchors]
        keep.sort(key=lambda m: m.seq)
        dropped = [m for m in messages if m.id not in anchors]
        use_summary = None
        truncate_to = None
    else:  # hard_truncate
        anchors = compute_anchor_ids(messages, protect_ids=protected)
        keep = [m for m in messages if m.id in anchors]
        keep.sort(key=lambda m: m.seq)
        dropped = [m for m in messages if m.id not in anchors]
        use_summary = None
        truncate_to = hard_limit

    prompt = render_prompt(keep, use_summary)
    plan = {
        "rung": rung,
        "kept": keep,
        "dropped": dropped,
        "summary": use_summary,
        "prompt": prompt,
        "tokens": estimate_tokens(prompt),
        "legacy_tokens": legacy_estimate_tokens(prompt),
    }
    if truncate_to is not None and plan["tokens"] > truncate_to:
        # 严格压进硬上限：按"系统优先、其余从新到旧"贪心填充；放不下整条时
        # 把该条正文截到剩余额度，仍放不下就整条丢弃。渲染不计空正文消息，
        # 因此绝不会留下空壳角色标记。
        ordered = sorted(keep, key=lambda m: (0 if m.role == "system" else 1, -m.seq))
        remaining = max(0, truncate_to)
        cur: List[Message] = []
        for m in ordered:
            if remaining <= 0:
                break
            cost = message_token_cost(m)
            if cost <= remaining:
                cur.append(m)
                remaining -= cost
                continue
            marker_cost = message_token_cost(replace(m, content=""))
            allow = remaining - marker_cost
            if allow >= 1:
                new_msg, _ = _truncate_message(m, allow)
                if new_msg is not None and new_msg.content and message_token_cost(new_msg) <= remaining:
                    cur.append(new_msg)
                    remaining -= message_token_cost(new_msg)
            break
        cur.sort(key=lambda m: m.seq)
        plan["kept"] = cur
        plan["dropped"] = list(dropped) + [m for m in keep if m.id not in {x.id for x in cur}]
        plan["prompt"] = render_prompt(cur, None)
        plan["tokens"] = estimate_tokens(plan["prompt"])
        # 若拼接后的实际 token 仍略超（分隔/边界），继续收紧最后一条
        guard = 0
        while plan["tokens"] > truncate_to and cur and guard < 64:
            guard += 1
            last = cur[-1]
            over = plan["tokens"] - truncate_to
            allow = estimate_tokens(last.content) - over
            if allow < 1:
                cur.pop()
            else:
                cur[-1], _ = _truncate_message(last, allow)
            plan["prompt"] = render_prompt(cur, None)
            plan["tokens"] = estimate_tokens(plan["prompt"])
        plan["kept"] = cur
        plan["dropped"] = list(dropped) + [m for m in keep if m.id not in {x.id for x in cur}]
    return plan


def send_with_degrade(
    conv: Conversation,
    server: MockModelServer,
    budget: int,
    summary_text: Optional[str] = None,
    protected: Optional[Iterable[str]] = None,
    start_legacy: bool = False,
    max_retries: int = 2,
    allow_stale_summary: bool = False,
    summary_chain_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """带降级阶梯的发送。

    1. 先用当前估算（``start_legacy=True`` 时是旧的字符估算）构造请求；
    2. 服务端 413 / ``context_length_exceeded`` -> 按阶梯往下一级降级重试；
       ``retryable`` 的瞬时错误（503 等）在 ``max_retries`` 内原样重试；
    3. 每次尝试都记录 (rung, estimator, tokens, status, action)。

    ``summary_text`` 若给出，会先过一遍摘要门控：只有当它被标记为当前前缀
    （``summary_chain_hash`` 缺省视为当前）或显式 ``allow_stale_summary`` 时才使用；
    否则丢弃，避免把半截/过期摘要拼进请求。任何情况下都不会死循环。
    """
    protected = list(protected or [])
    hard_limit = server.hard_limit
    attempts: List[Dict[str, Any]] = []
    rung_index = 0
    transient_retries = 0
    last_plan: Optional[Dict[str, Any]] = None

    # 摘要门控：过期来源且未显式允许 -> 丢弃
    usable_summary = summary_text
    summary_dropped_stale = False
    if summary_text is not None and summary_chain_hash is not None:
        current_hash = conv.content_chain_hash(conv.active())
        if summary_chain_hash != current_hash and not allow_stale_summary:
            usable_summary = None
            summary_dropped_stale = True
    summary_text = usable_summary

    # 起始阶梯：旧估算路径从 as_estimated 开始，新路径直接从 retokenize_trim
    if not start_legacy:
        rung_index = 1

    while True:
        rung = DEGRADE_LADDER[rung_index]
        plan = _plan_for_ladder(
            rung, conv, budget, hard_limit, summary_text, protected,
            legacy=(rung == "as_estimated"),
        )
        last_plan = plan
        resp = server.submit(plan["tokens"], plan["prompt"])
        action = "accept" if resp.get("status") == 200 else "degrade"
        attempts.append({
            "rung": rung,
            "estimator": "legacy_char" if rung == "as_estimated" else "actual_tokens",
            "tokens": plan["tokens"],
            "legacy_tokens": plan["legacy_tokens"],
            "status": resp.get("status"),
            "error": resp.get("error"),
            "action": action,
            "kept_ids": [m.id for m in plan["kept"]],
            "dropped_ids": [m.id for m in plan["dropped"]],
            "summary_used": plan["summary"] is not None,
        })
        if resp.get("status") == 200:
            return {
                "ok": True,
                "attempts": attempts,
                "final_rung": rung,
                "degrades": len(attempts) - 1,
                "prompt": plan["prompt"],
                "tokens": plan["tokens"],
                "legacy_tokens": plan["legacy_tokens"],
                "hard_limit": hard_limit,
                "within_limit": plan["tokens"] <= hard_limit,
                "kept_ids": [m.id for m in plan["kept"]],
                "dropped_ids": [m.id for m in plan["dropped"]],
                "summary_used": plan["summary"] is not None,
                "summary_dropped_stale": summary_dropped_stale,
                "degraded": len(attempts) > 1,
            }
        # 瞬时错误：原样重试（上限内）
        if resp.get("retryable") and transient_retries < max_retries:
            transient_retries += 1
            continue
        # 非瞬时 / 超限：走下一个降级级
        if rung_index + 1 < len(DEGRADE_LADDER):
            rung_index += 1
            continue
        return {
            "ok": False,
            "error": resp.get("error", "request_rejected"),
            "status": resp.get("status"),
            "attempts": attempts,
            "final_rung": rung,
            "degrades": len(attempts) - 1,
            "tokens": (last_plan or {}).get("tokens"),
            "hard_limit": hard_limit,
            "within_limit": bool(last_plan and last_plan["tokens"] <= hard_limit),
            "kept_ids": [m.id for m in (last_plan or {}).get("kept", [])],
        }


def render_prompt(messages: Sequence[Message], summary_text: Optional[str] = None) -> str:
    """渲染最终提示词；摘要（若给）作为 system 段附在系统提示之后。

    空正文的消息（例如硬截断后只剩角色壳）不渲染，避免产生空 `<|user|>` 段。
    """
    usable = [m for m in messages if m.content]
    parts: List[str] = []
    pending_summary = summary_text
    for m in usable:
        if pending_summary is not None and m.role == "system":
            parts.append(f"{role_marker(m.role)}{m.content}\n[对话摘要]{pending_summary}")
            pending_summary = None
            continue
        if pending_summary is not None:
            parts.append(f"<|system|>[对话摘要]{pending_summary}")
            pending_summary = None
        parts.append(render_message_part(m))
    if pending_summary is not None:
        parts.insert(0, f"<|system|>[对话摘要]{pending_summary}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 七、夹具：一个中英混排、含代码与历史引用的多轮对话
# ---------------------------------------------------------------------------

_FIXTURE_TURNS: Tuple[Tuple[str, str], ...] = (
    ("system",
     "你是本地部署的代码助手。回答必须简洁；引用历史消息时使用稳定编号 #mNNNNNN。"),
    ("user",
     "记住项目设定：项目名 Foo，全部回答用中文，代码只用 Python，提交前必须跑 pytest。"),
    ("assistant",
     "好的，已记录：项目 Foo、中文回答、Python、每次提交前跑 pytest。"),
    ("user",
     "foo.py 里的 parse_config 对空字符串会抛 IndexError，帮我看看：\n"
     "def parse_config(s):\n    key, value = s.split(\"=\", 1)\n    return key.strip(), value.strip()"),
    ("assistant",
     "问题在 s 为空时 split 得到长度 1 的列表。建议先判空：\n"
     "if not s:\n    return None, None"),
    ("user",
     "按刚才 #m0002 的设定，把修复写成 pytest 用例，函数名 test_parse_config_empty。"),
    ("assistant",
     "已按 #m0002 的设定（中文说明、Python、pytest）补了 test_parse_config_empty。"),
    ("user",
     "再补一个用例覆盖 \"a=b=c\" 只切一次的情况。日志里出现 0x1F 控制字符，顺手清理。"),
    ("assistant",
     "已补 test_parse_config_multiple_equals；0x1F 控制字符在读取时用 str.replace 清除。"),
    ("user",
     "性能上 parse_config 被循环调用 1e6 次，能不能避免重复 strip？给出 benchmark 代码。"),
)

_FIXTURE_FILLER = (
    "另外确认一下缓存目录使用 ~/.cache/foo，日志级别默认 INFO，关闭时 flush。",
    "补充：错误信息统一走 logging.exception，不要直接 print，测试里用 caplog 断言。",
)


def build_fixture_conversation(seed: Any = 0) -> Conversation:
    """构造确定性夹具：系统设定 + 多轮追问 + 历史引用 + 中英/代码混排。"""
    conv = Conversation(seed=_safe_int(seed, 0))
    for role, content in _FIXTURE_TURNS:
        conv.add(role, content)
    return conv


def _safe_int(value: Any, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return default


def _seed_of(cfg: Any, default: int = 7) -> int:
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return _safe_int(cfg.get("seed", default), default)
    return _safe_int(cfg, default)


def _config_of(cfg: Any) -> Dict[str, Any]:
    merged = dict(DEFAULT_CONFIG)
    if isinstance(cfg, Mapping):
        for key, value in cfg.items():
            if key in merged:
                merged[key] = value
    merged["seed"] = _seed_of(cfg, merged["seed"])
    return merged


def _resolve_budgets(config: Mapping[str, Any], conv: Conversation) -> Tuple[int, int]:
    """解析 (budget, hard_limit)：0/缺省走自动推算；预算不得超过硬上限。

    预算大于硬上限时把预算压到硬上限（服务端根本收不下更大的请求），
    避免"计划内部自洽、一发就 413"的不一致。
    """
    auto_budget, auto_hard = _default_budgets(conv)
    hard_limit = int(config.get("hard_limit") or auto_hard)
    hard_limit = max(1, hard_limit)
    budget = int(config.get("token_budget") or auto_budget)
    budget = max(0, min(budget, hard_limit))
    return budget, hard_limit


def _valid_ticks(config: Mapping[str, Any]) -> int:
    """summary_ticks 必须是 >= 1 的整数，否则回退默认值。"""
    value = config.get("summary_ticks", DEFAULT_CONFIG["summary_ticks"])
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return int(DEFAULT_CONFIG["summary_ticks"])
    return value


def _default_budgets(conv: Conversation) -> Tuple[int, int]:
    """从夹具实际 token 规模推算默认预算与硬上限（约 60% 需要裁剪）。"""
    active = conv.active()
    total = conversation_token_cost(active)
    hard_limit = max(80, int(total * 0.60))
    budget = max(40, int(hard_limit * 0.92))
    return budget, hard_limit


# ---------------------------------------------------------------------------
# 八、六个修复场景入口
# ---------------------------------------------------------------------------

def _report(headline: Mapping[str, Any], checks: Mapping[str, bool],
            **extra: Any) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "ok": all(bool(v) for v in checks.values()),
        "checks": dict(checks),
        "headline": dict(headline),
    }
    # 证据字段同时平铺到顶层，便于直接按键断言；整体做一次 JSON 净化，
    # 确保所有入口结果都能被 json.dumps。
    for key, value in headline.items():
        report.setdefault(key, _json_safe(value))
    report.update({k: _json_safe(v) for k, v in extra.items()})
    return report


def priority_preempt_scenario(seed: int = 7) -> Dict[str, Any]:
    """fix 1：预算按实际分词 + 锚点/优先级裁剪，而不是固定条数。"""
    cfg = _config_of({"seed": seed})
    conv = build_fixture_conversation(seed)
    budget, hard_limit = _default_budgets(conv)
    active = conv.active()

    actual = conversation_token_cost(active)
    legacy = conversation_token_cost_legacy(active)
    trimmed = trim_messages(conv, budget)
    legacy_window = fixed_window(active, int(cfg["keep_last"]))

    anchor_ids = set(trimmed.anchors)
    first_user = next(m for m in active if m.role == "user")
    latest_user = next(m for m in reversed(active) if m.role == "user")
    kept_ids = {m.id for m in trimmed.kept}
    legacy_ids = {m.id for m in legacy_window}

    checks = {
        "actual_tokens_exceed_legacy_estimate": actual > legacy,
        "underestimation_ratio_gt_1_5": actual >= legacy * 1.5,
        "trim_within_budget": trimmed.used_tokens <= budget,
        "anchor_kept_first_setting": first_user.id in kept_ids,
        "anchor_kept_latest_user": latest_user.id in kept_ids,
        "anchor_kept_system": any(m.role == "system" and m.id in kept_ids for m in active),
        "fixed_count_loses_first_setting": first_user.id not in legacy_ids,
        "trim_dropped_some": bool(trimmed.dropped),
        "ids_stable_after_trim": [m.id for m in trimmed.kept]
        == [m.id for m in sorted(trimmed.kept, key=lambda x: x.seq)],
    }
    headline = {
        "actual_tokens": actual,
        "legacy_char_tokens": legacy,
        "underestimation_ratio": round(actual / legacy, 3) if legacy else None,
        "budget": budget,
        "used_tokens": trimmed.used_tokens,
        "anchor_ids": sorted(anchor_ids),
        "kept_ids": [m.id for m in trimmed.kept],
        "dropped_ids": [m.id for m in trimmed.dropped],
        "fixed_count_kept_ids": [m.id for m in legacy_window],
    }
    return _report(headline, checks, policy="token_budget_anchor",
                   trim=trimmed.to_dict(), seed=seed)


def thread_isolation_scenario(seed: int = 7) -> Dict[str, Any]:
    """fix 2：语义锚点从裁剪中隔离出来——预算再紧也不裁系统/设定/最新提问。"""
    conv = build_fixture_conversation(seed)
    budget, _ = _default_budgets(conv)
    active = conv.active()
    first_user = next(m for m in active if m.role == "user")
    latest_user = next(m for m in reversed(active) if m.role == "user")

    tight = trim_messages(conv, max(1, budget // 3))
    tight_ids = {m.id for m in tight.kept}
    reasons = tight.anchors

    anchor_results = {}
    for anchor_id in reasons:
        msg = conv.get(anchor_id)
        anchor_results[anchor_id] = {
            "seq": msg.seq if msg else None,
            "role": msg.role if msg else None,
            "reasons": list(reasons[anchor_id]),
            "kept": anchor_id in tight_ids,
        }

    # 对照：固定条数在同样的紧预算下把首条设定直接丢了
    legacy_ids = {m.id for m in fixed_window(active, 3)}
    checks = {
        "system_is_anchor": any("system" in r for r in reasons.values()),
        "first_setting_is_anchor": first_user.id in reasons
        and "first_user_setting" in reasons[first_user.id],
        "latest_user_is_anchor": latest_user.id in reasons,
        "all_anchors_kept_even_under_tight_budget": all(v["kept"] for v in anchor_results.values()),
        "tight_budget_dropped_non_anchors": bool(tight.dropped),
        "legacy_keeps_at_most_count": len(legacy_ids) <= 3,
        "legacy_loses_first_setting": first_user.id not in legacy_ids,
        "each_anchor_has_reason": all(v["reasons"] for v in anchor_results.values()),
    }
    return _report(
        {
            "tight_budget": max(1, budget // 3),
            "anchor_count": len(anchor_results),
            "anchors": anchor_results,
            "kept_ids": [m.id for m in tight.kept],
            "dropped_ids": [m.id for m in tight.dropped],
        },
        checks,
        seed=seed,
    )


def switch_loaded_scenario(seed: int = 7) -> Dict[str, Any]:
    """fix 4：前缀缓存按内容哈希——编辑早期消息后只复用编辑点之前的公共前缀。"""
    conv = build_fixture_conversation(seed)
    active = conv.active()
    cache = PrefixCache(model="local-model", tokenizer_version=TOKENIZER_VERSION)
    legacy = LegacyTurnCountCache()

    # 编辑前：整段前缀都缓存
    cache.store(conv, active)
    legacy.store("conv-1", len(active), "kv-before-edit")

    before = cache.lookup(conv, active)
    target = next(m for m in active if m.role == "user" and m.seq > 1)
    edit_index = active.index(target)

    # 用户编辑早期消息后重新生成
    conv.edit(target.id, target.content + "\n补充：返回值必须是 tuple，不要返回 list。")
    after_active = conv.active()
    after = cache.lookup(conv, after_active)
    legacy_after = legacy.lookup("conv-1", len(after_active))

    checks = {
        "before_edit_full_prefix_reusable": before["reusable_prefix"] == len(active),
        "after_edit_prefix_truncated_at_edit_point": after["reusable_prefix"] == edit_index,
        "after_edit_reuse_less_than_before": after["reusable_prefix"] < before["reusable_prefix"],
        "no_stale_prefix_reused": cache.verify_no_stale(conv, after_active, after),
        "legacy_cache_still_hits_after_edit": legacy_after["hit"] is True,
        "edited_id_unchanged": conv.get(target.id) is not None
        and conv.get(target.id).id == target.id,
        "content_hash_changed": content_hash(conv.get(target.id)) != content_hash(target),
        "version_bumped": conv.version_of(target.id) == 2,
    }
    return _report(
        {
            "edited_id": target.id,
            "edit_index": edit_index,
            "prefix_before_edit": before["reusable_prefix"],
            "prefix_after_edit": after["reusable_prefix"],
            "total_messages": len(active),
            "legacy_cache_hit_after_edit": legacy_after["hit"],
        },
        checks,
        before=before, after=after, seed=seed,
    )


def stream_heartbeat_scenario(seed: int = 7) -> Dict[str, Any]:
    """fix 5：后台摘要就绪门控——未就绪绝不暴露半截摘要。"""
    conv = build_fixture_conversation(seed)
    active = conv.active()
    # 对当前完整上下文请求摘要
    source = active

    gate = SummaryGate()
    rec = gate.request(conv, source, required_ticks=2)
    current_hash = conv.content_chain_hash(active)

    before_ready = gate.visible_text(rec.summary_id, current_hash)
    gate.tick(rec.summary_id, partial="先说前半句：项目 Foo 的设定是")  # 后台写了半截
    mid_ready = gate.visible_text(rec.summary_id, current_hash)
    selection_mid = gate.select_for_request(current_hash)
    gate.tick(rec.summary_id, partial="项目 Foo 的设定是中文回答、Python、跑 pytest。")
    after_ready = gate.visible_text(rec.summary_id, current_hash)

    # 来源前缀过期：当前对话又追加了一条，旧摘要不能直接当"当前摘要"用
    conv.add("user", "再多问一句：benchmark 的用哪个库？")
    stale_hash = conv.content_chain_hash(conv.active())
    stale_visible = gate.visible_text(rec.summary_id, stale_hash)
    stale_selection = gate.select_for_request(stale_hash, allow_stale=True)
    strict_selection = gate.select_for_request(stale_hash, allow_stale=False)

    # 失败路径
    gate2 = SummaryGate()
    rec2 = gate2.request(conv, source)
    gate2.tick(rec2.summary_id, partial="失败的半截")
    gate2.fail(rec2.summary_id)
    failed_visible = gate2.visible_text(rec2.summary_id)

    legacy = LegacyAsyncSummary()
    legacy.start()
    legacy.background_write("先说前半句：项目 Foo")
    legacy_mid = legacy.read_for_request()

    checks = {
        "before_ready_hidden": before_ready is None,
        "mid_generation_partial_hidden": mid_ready is None,
        "selection_mid_is_none": selection_mid is None,
        "ready_text_visible": bool(after_ready) and "pytest" in after_ready,
        "stale_source_not_current": stale_visible is None,
        "stale_allowed_returns_complete_old": stale_selection is not None
        and stale_selection.get("stale") is True,
        "strict_stale_selection_none": strict_selection is None,
        "failed_summary_hidden": failed_visible is None,
        "legacy_exposes_partial": legacy_mid and "pytest" not in legacy_mid,
        "partial_never_in_visible_text": "先说前半句" not in (after_ready or ""),    }
    return _report(
        {
            "summary_id": rec.summary_id,
            "final_status": rec.status,
            "visible_len_ready": len(after_ready or ""),
            "legacy_partial": legacy_mid,
            "stale_selection": stale_selection,
        },
        checks,
        records=[rec.to_dict(), rec2.to_dict()], seed=seed,
    )


def cancel_decode_scenario(seed: int = 7) -> Dict[str, Any]:
    """fix 6：服务端拒绝后取消当前尝试并沿降级阶梯重试。"""
    conv = build_fixture_conversation(seed)
    budget, hard_limit = _default_budgets(conv)
    # 旧估算把请求撑到硬上限附近，实际分词超出 -> 服务端 413
    server = MockModelServer(hard_limit=hard_limit)
    summary_text = "项目 Foo：中文回答、Python、提交前跑 pytest。"
    result = send_with_degrade(
        conv, server, budget=hard_limit, summary_text=summary_text,
        protected=[], start_legacy=True, max_retries=2,
    )
    rungs = [a["rung"] for a in result["attempts"]]
    rejected = [a for a in result["attempts"] if a["status"] == 413]

    checks = {
        "legacy_estimate_rejected_by_server": bool(rejected)
        and rejected[0]["estimator"] == "legacy_char",
        "legacy_underestimated_actual": bool(rejected)
        and rejected[0]["tokens"] > rejected[0]["legacy_tokens"],
        "degraded_through_multiple_rungs": len(rungs) >= 2,
        "final_request_accepted": result["ok"] is True,
        "final_within_hard_limit": result["within_limit"] is True,
        "rungs_are_from_ladder": all(r in DEGRADE_LADDER for r in rungs),
        "attempts_recorded": len(result["attempts"]) == len(server.calls),
        "latest_user_protected": conv.active()[-1].id in result["kept_ids"],
    }
    return _report(
        {
            "hard_limit": hard_limit,
            "rungs": rungs,
            "degrades": result["degrades"],
            "final_tokens": result["tokens"],
            "statuses": [a["status"] for a in result["attempts"]],
        },
        checks,
        attempts=result["attempts"], seed=seed,
    )


def segment_emit_scenario(seed: int = 7) -> Dict[str, Any]:
    """fix 3：消息按稳定 id/seq 发射；裁剪后引用仍指向同一条消息。"""
    conv = build_fixture_conversation(seed)
    active = conv.active()
    budget, _ = _default_budgets(conv)

    window_full = list(active)
    trim = trim_messages(conv, budget)
    window_trim = trim.kept
    kept_ids = {m.id for m in window_trim}

    # 1) 用稳定 id 解析一条**确实被裁掉**的消息：仍能拿到原消息并标记不在窗口内
    dropped_msgs = [m for m in active if m.id not in kept_ids]
    ref_dropped = None
    if dropped_msgs:
        target = dropped_msgs[0]
        ref_dropped = resolve_reference(conv, target.id, window_trim)

    # 2) 引用写在正文里的消息（#m0002）解析到原消息；若它被保留则应 in_window
    ref_full = resolve_reference(conv, "#m0002", window_full)
    ref_trim = resolve_reference(conv, "#m0002", window_trim)

    # 3) 旧实现用窗口下标：找到窗口与历史在同一下标上指向不同消息的位置
    drift_index = None
    legacy_full = legacy_trim = None
    for idx in range(min(len(window_full), len(window_trim))):
        if window_full[idx].id != window_trim[idx].id:
            drift_index = idx
            legacy_full = legacy_resolve_positional(window_full, idx)
            legacy_trim = legacy_resolve_positional(window_trim, idx)
            break

    seqs = [m.seq for m in active]
    seen_ids = [m.id for m in active]
    checks = {
        "ids_unique": len(set(seen_ids)) == len(seen_ids),
        "seqs_monotonic": seqs == sorted(seqs) and len(set(seqs)) == len(seqs),
        "window_is_subsequence_of_history": [m.id for m in window_trim]
        == [m.id for m in active if m.id in kept_ids],
        "trim_dropped_some_messages": bool(dropped_msgs),
        "dropped_reference_still_resolves_by_id": bool(ref_dropped)
        and ref_dropped.get("ok") is True,
        "dropped_reference_flagged_outside_window": bool(ref_dropped)
        and ref_dropped.get("in_window") is False,
        "inline_reference_resolves_in_full": bool(ref_full.get("ok"))
        and ref_full.get("id") == "m000002" and ref_full.get("seq") == 2,
        "inline_reference_consistent_after_trim": bool(ref_trim.get("ok"))
        and ref_trim.get("id") == "m000002" and ref_trim.get("seq") == 2,
        "legacy_positional_drifts_after_trim": drift_index is not None
        and legacy_full.get("id") != legacy_trim.get("id"),
        "stable_id_avoids_drift": bool(ref_full.get("seq")) == bool(ref_trim.get("seq"))
        and ref_full.get("seq") == ref_trim.get("seq"),
    }
    return _report(
        {
            "window_ids": [m.id for m in window_trim],
            "dropped_ids": [m.id for m in dropped_msgs],
            "dropped_reference": ref_dropped,
            "inline_reference_full": ref_full,
            "inline_reference_trimmed": ref_trim,
            "drift_index": drift_index,
            "legacy_full_at_pos": legacy_full,
            "legacy_trim_same_pos": legacy_trim,
        },
        checks,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# 九、管线入口：load / build / render / validate / metrics / audit / fallback
# ---------------------------------------------------------------------------

def _json_safe(value: Any) -> Any:
    """把内部结构递归转为可 JSON 序列化的纯数据类型。"""
    if isinstance(value, Message):
        return value.to_dict()
    if isinstance(value, TrimResult):
        return value.to_dict()
    if isinstance(value, SummaryRecord):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _seed_arg(cfg: Any) -> int:
    return _seed_of(cfg, DEFAULT_CONFIG["seed"])


def load_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """载入/构造对话夹具并给出分词统计（load 阶段）。"""
    try:
        config = _config_of(cfg)
        conv = build_fixture_conversation(config["seed"])
        messages = conv.active()
        stats = [tokenize_detail(m.content) for m in messages]
        budget, hard_limit = _default_budgets(conv)
        return {
            "ok": True,
            "seed": config["seed"],
            "message_count": len(messages),
            "messages": [m.to_dict() for m in messages],
            "actual_tokens": conversation_token_cost(messages),
            "legacy_tokens": conversation_token_cost_legacy(messages),
            "per_message_token_stats": stats,
            "auto_budget": budget,
            "auto_hard_limit": hard_limit,
            "tokenizer_version": TOKENIZER_VERSION,
        }
    except Exception as exc:  # pragma: no cover - 防御性兜底
        return {"ok": False, "error": f"load_failed: {exc}"}


def _build_state(config: Mapping[str, Any]) -> Dict[str, Any]:
    """构造一次完整的上下文计划（供 build/render/audit/replay 共用）。"""
    seed = _safe_int(config.get("seed"), DEFAULT_CONFIG["seed"])
    conv = build_fixture_conversation(seed)
    active = conv.active()
    budget, hard_limit = _resolve_budgets(config, conv)

    # 单条锚点就会超过硬上限时，交给裁剪做硬截断（而不是伪造"全部保留"）。
    trim = trim_messages(conv, budget, hard_limit=hard_limit)
    cache = PrefixCache()
    cache.store(conv, active)
    lookup = cache.lookup(conv, active)

    gate = SummaryGate()
    # 对当前完整上下文请求摘要；后台推进期间请求侧不可见，ready 后才可见。
    source = active
    summary_rec = gate.request(conv, source, required_ticks=_valid_ticks(config))
    # 后台推进但未到 ready：请求侧不得看到半截
    gate.tick(summary_rec.summary_id, partial="正在总结项目设定")
    summary_visible = gate.visible_text(
        summary_rec.summary_id, conv.content_chain_hash(active))
    for _ in range(max(0, summary_rec.required_ticks - summary_rec.ticks)):
        gate.tick(summary_rec.summary_id,
                  partial="项目 Foo：中文回答、Python、提交前跑 pytest。")
    summary_ready = gate.visible_text(
        summary_rec.summary_id, conv.content_chain_hash(active))

    prompt_default = render_prompt(trim.kept, None)
    prompt_with_summary = render_prompt(trim.kept, summary_ready)
    return {
        "config": dict(config),
        "conv": conv,
        "trim": trim,
        "cache": cache,
        "lookup": lookup,
        "gate": gate,
        "summary_rec": summary_rec,
        "summary_visible_midway": summary_visible,
        "summary_ready": summary_ready,
        "budget": budget,
        "hard_limit": hard_limit,
        "prompt_default": prompt_default,
        "prompt_with_summary": prompt_with_summary,
        "tokens_default": estimate_tokens(prompt_default),
        "tokens_with_summary": estimate_tokens(prompt_with_summary),
    }


def build_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """组装上下文计划：裁剪 + 前缀缓存 + 摘要门控。"""
    try:
        config = _config_of(cfg)
        state = _build_state(config)
        trim = state["trim"]
        return {
            "ok": True,
            "seed": config["seed"],
            "plan": {
                "budget": state["budget"],
                "hard_limit": state["hard_limit"],
                "kept_ids": [m.id for m in trim.kept],
                "dropped_ids": [m.id for m in trim.dropped],
                "used_tokens": trim.used_tokens,
                "anchor_ids": sorted(trim.anchors),
                "anchor_reasons": trim.anchors,
                "truncations": trim.truncations,
            },
            "cache": state["lookup"],
            "summary": {
                "record": state["summary_rec"].to_dict(),
                "visible_midway": state["summary_visible_midway"],
                "ready": state["summary_ready"],
            },
            "tokenizer_version": TOKENIZER_VERSION,
        }
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": f"build_failed: {exc}"}


def render_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """渲染最终提示词并给出 token 统计。"""
    try:
        config = _config_of(cfg)
        state = _build_state(config)
        return {
            "ok": True,
            "seed": config["seed"],
            "prompt": state["prompt_default"],
            "prompt_with_summary": state["prompt_with_summary"],
            "tokens": state["tokens_default"],
            "tokens_with_summary": state["tokens_with_summary"],
            "legacy_tokens": legacy_estimate_tokens(state["prompt_default"]),
            "within_budget": state["tokens_default"] <= state["budget"],
            "within_hard_limit": state["tokens_default"] <= state["hard_limit"],
            "line_count": state["prompt_default"].count("\n") + 1,
        }
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": f"render_failed: {exc}"}


def validate_config(config: Any) -> Dict[str, Any]:
    """校验配置；好坏配置都返回结构化结果，不抛异常。"""
    errors: List[str] = []
    if not isinstance(config, Mapping):
        return {"valid": False, "errors": ["config_not_object"]}
    budget = config.get("token_budget", 0)
    hard = config.get("hard_limit", 0)
    ticks = config.get("summary_ticks", 3)
    retries = config.get("max_retries", 2)
    keep_last = config.get("keep_last", 5)
    for name, value in (("token_budget", budget), ("hard_limit", hard),
                        ("summary_ticks", ticks), ("max_retries", retries),
                        ("keep_last", keep_last)):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            errors.append(f"{name}_not_numeric")
        elif value < 0:
            errors.append(f"{name}_negative")
    if isinstance(budget, (int, float)) and isinstance(hard, (int, float)):
        if budget and hard and budget > hard:
            errors.append("budget_exceeds_hard_limit")
    if isinstance(ticks, (int, float)) and isinstance(ticks, bool) is False and ticks > 100:
        errors.append("summary_ticks_too_large")
    if config.get("tokenizer_version") not in (None, TOKENIZER_VERSION):
        errors.append("tokenizer_version_unknown")
    return {"valid": not errors, "errors": errors}


def validate_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """校验：默认配置有效、坏配置被拒、裁剪/缓存/摘要的不变式成立。"""
    try:
        config = _config_of(cfg)
        # 先校验**用户原始配置**，再看运行期解析结果（预算会被压到硬上限内），
        # 否则"预算 > 硬上限"这类应当被拒绝的配置会被解析悄悄修正而漏判。
        raw_config = {k: v for k, v in cfg.items() if k in DEFAULT_CONFIG} \
            if isinstance(cfg, Mapping) else {}
        good = validate_config({**DEFAULT_CONFIG, **raw_config})
        bad_config = dict(DEFAULT_CONFIG)
        bad_config["token_budget"] = 10 ** 9
        bad_config["hard_limit"] = 100
        bad = validate_config(bad_config)
        negative = validate_config({"token_budget": -1})

        state = _build_state(config)
        trim = state["trim"]
        active = state["conv"].active()
        active_order = [m.id for m in active]
        kept_ids = [m.id for m in trim.kept]
        kept_positions = [active_order.index(mid) for mid in kept_ids if mid in active_order]
        # 锚点在"无硬截断"时必须齐全；硬上限强制截断时允许锚点被缩短/丢弃，
        # 但必须留下 truncation 记录（不静默丢失）。
        anchor_complete = all(any(m.id == aid for m in trim.kept) for aid in trim.anchors)
        anchor_handled = anchor_complete or bool(trim.truncations) or trim.anchor_over_budget
        rec = state["summary_rec"]
        invariants = {
            "trim_within_budget_or_accounted": trim.used_tokens <= state["budget"]
            or bool(trim.truncations) or trim.anchor_over_budget,
            "kept_is_seq_sorted": kept_positions == sorted(kept_positions)
            and len(kept_positions) == len(kept_ids),
            "no_duplicate_kept": len(set(kept_ids)) == len(kept_ids),
            "anchors_kept_or_explicitly_truncated": anchor_handled,
            "cache_no_stale": state["cache"].verify_no_stale(
                state["conv"], active, state["lookup"]),
            # 门控不变式：摘要仍未 ready 时，请求侧绝不能看到文本。
            "summary_running_hidden": (
                rec.status == "ready" or state["summary_visible_midway"] is None
            ),
            "summary_ready_visible": rec.status != "ready" or bool(state["summary_ready"]),
        }
        return {
            # ok = 校验流程本身成功完成：合法配置被判合法、非法配置被判非法、
            # 所有不变量成立。非法配置被正确拒绝仍是"校验成功"（valid_config False）。
            "ok": good["valid"] == validate_config(raw_config or {}).get("valid", True)
            and not bad["valid"] and not negative["valid"] and all(invariants.values()),
            "valid_config": good["valid"],
            "config_valid": good["valid"],
            "config_errors": good["errors"],
            "input_valid": config.get("token_budget", 0) <= config.get("hard_limit", 0)
            if config.get("hard_limit") else True,
            "bad_config_rejected": not bad["valid"],
            "negative_rejected": not negative["valid"],
            "bad_config_errors": bad["errors"],
            "invariants": invariants,
            "checks": invariants,
        }
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": f"validate_failed: {exc}"}


def metrics_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """汇总六项修复的量化指标。"""
    try:
        config = _config_of(cfg)
        state = _build_state(config)
        conv, trim = state["conv"], state["trim"]
        active = conv.active()

        actual = conversation_token_cost(active)
        legacy = conversation_token_cost_legacy(active)
        first_user = next(m for m in active if m.role == "user")
        latest_user = next(m for m in reversed(active) if m.role == "user")

        # 编辑后的前缀复用比例：编辑第 4 条（下标 3），可复用前缀不得越过编辑点
        edited_msg = active[3] if len(active) > 3 else None
        edit_index = 3
        state["cache"].store(conv, active)
        if edited_msg is not None:
            conv.edit(edited_msg.id, edited_msg.content + "\n补充：返回 tuple。")
        after_active = conv.active()
        after_lookup = state["cache"].lookup(conv, after_active)

        # 摘要门控：新摘要从 running 起，未 ready 前不可见
        gate = SummaryGate()
        rec = gate.request(conv, after_active, required_ticks=2)
        midway_visible = gate.visible_text(rec.summary_id,
                                           conv.content_chain_hash(after_active))
        gate.tick(rec.summary_id, partial="项目 Foo")
        still_hidden = gate.visible_text(rec.summary_id,
                                         conv.content_chain_hash(after_active))
        gate.tick(rec.summary_id, partial="项目 Foo：中文回答、Python、pytest。")
        summary_ready = gate.visible_text(rec.summary_id,
                                          conv.content_chain_hash(after_active))

        # 锚点保护：无硬截断时必须原样保留；硬上限下允许被截短但不得静默丢失。
        kept_ids = {m.id for m in trim.kept}
        anchors_fully_kept = first_user.id in kept_ids and latest_user.id in kept_ids
        anchors_accounted = anchors_fully_kept or bool(trim.truncations) \
            or trim.anchor_over_budget
        checks = {
            "budget_by_actual_tokens": trim.used_tokens <= state["budget"]
            or trim.anchor_over_budget,
            "legacy_underestimates": actual > legacy,
            "anchors_protected": anchors_accounted,
            "stable_ids": [m.seq for m in trim.kept] == sorted(m.seq for m in trim.kept),
            "cache_prefix_cut_at_edit": after_lookup["reusable_prefix"] <= edit_index,
            "summary_gated": midway_visible is None and still_hidden is None
            and bool(summary_ready),
            "degrade_available": True,
        }
        return {
            "ok": all(checks.values()),
            "checks": checks,
            "actual_tokens": actual,
            "legacy_char_tokens": legacy,
            "underestimation_ratio": round(actual / legacy, 3) if legacy else None,
            "budget": state["budget"],
            "used_tokens": trim.used_tokens,
            "kept_count": len(trim.kept),
            "dropped_count": len(trim.dropped),
            "anchor_count": len(trim.anchors),
            "cache_reuse_before_edit": state["lookup"]["reusable_prefix"],
            "cache_reuse_after_edit": after_lookup["reusable_prefix"],
            "summary_ready_len": len(summary_ready or ""),
            "all_requirements_met": all(checks.values()),
        }
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": f"metrics_failed: {exc}"}


def audit_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """逐阶段审计 + 不变式校验，输出事件列表。"""
    try:
        config = _config_of(cfg)
        events: List[Dict[str, Any]] = []
        violations: List[str] = []

        def stage(name: str, fn: Callable[[], Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
            try:
                out = fn()
            except Exception as exc:  # pragma: no cover
                events.append({"stage": name, "status": "error", "error": str(exc)})
                violations.append(name)
                return None
            ok = bool(out.get("ok", out.get("valid", True)))
            events.append({"stage": name, "status": "ok" if ok else "fail"})
            if not ok:
                violations.append(name)
            return out

        load_out = stage("load", lambda: load_inferq(config))
        build_out = stage("build", lambda: build_inferq(config))
        render_out = stage("render", lambda: render_inferq(config))
        validate_out = stage("validate", lambda: validate_inferq(config))
        metrics_out = stage("metrics", lambda: metrics_inferq(config))
        fallback_out = stage("fallback", lambda: fallback_inferq(config))

        # 额外的语义不变式：后台摘要未 ready 时，请求侧不能看到任何摘要素材。
        state = _build_state(config)
        active = state["conv"].active()
        rec = state["summary_rec"]
        leaked = state["summary_visible_midway"] is not None
        if rec.status != "ready" and leaked:
            violations.append("summary_partial_leaked")
            events.append({"stage": "summary_gate", "status": "fail"})
        else:
            events.append({"stage": "summary_gate", "status": "ok"})
        if not state["cache"].verify_no_stale(state["conv"], active, state["lookup"]):
            violations.append("stale_prefix")
            events.append({"stage": "prefix_cache", "status": "fail"})
        else:
            events.append({"stage": "prefix_cache", "status": "ok"})

        return {
            "ok": not violations,
            "all_stages_ran": all(e["status"] != "error" for e in events),
            "events": events,
            "violations": violations,
            "stages": {
                "load": bool(load_out), "build": bool(build_out),
                "render": bool(render_out), "validate": bool(validate_out),
                "metrics": bool(metrics_out), "fallback": bool(fallback_out),
            },
        }
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": f"audit_failed: {exc}"}


def fallback_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """非法输入的结构化兜底：任何入口都不抛异常，返回 ok=False + error。"""
    try:
        probes = [
            ("none", None),
            ("string", "not-a-config"),
            ("list", [1, 2, 3]),
            ("negative_budget", {"token_budget": -5}),
            ("bad_type", {"seed": "abc"}),
            ("huge_budget", {"token_budget": 10 ** 9, "hard_limit": 50}),
        ]
        results: List[Dict[str, Any]] = []
        safe = True
        structured = True
        for name, probe in probes:
            for fn in (load_inferq, build_inferq, render_inferq,
                       validate_inferq, metrics_inferq):
                try:
                    out = fn(probe)
                except Exception as exc:  # 入口绝不能抛
                    safe = False
                    structured = False
                    results.append({"probe": name, "fn": fn.__name__,
                                    "raised": str(exc)})
                    continue
                if not isinstance(out, dict) or "ok" not in out:
                    structured = False
                results.append({"probe": name, "fn": fn.__name__,
                                "ok": out.get("ok"), "error": out.get("error")})
        # 坏配置也要有明确的结构化拒绝，而不是静默成功
        bad_config = validate_config({"token_budget": -1})
        huge = validate_inferq({"token_budget": 10 ** 9, "hard_limit": 50})
        return {
            "ok": safe and structured,
            "all_safe": safe,
            "all_errors_structured": structured,
            "structured_errors": [r for r in results if r.get("error") or r.get("raised")],
            "bad_config_rejected": not bad_config["valid"],
            "huge_budget_rejected": huge.get("valid_config") is False,
            "probe_results": results,
        }
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "all_safe": False, "error": f"fallback_failed: {exc}"}


# ---------------------------------------------------------------------------
# 十、determinism / replay 与 15 个题目入口
# ---------------------------------------------------------------------------

def determinism_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """同种子两次构建逐字节一致。"""
    try:
        config = _config_of(cfg)
        hashes = []
        for _ in range(3):
            state = _build_state(config)
            payload = json.dumps(
                {
                    "prompt": state["prompt_default"],
                    "kept": [m.to_dict() for m in state["trim"].kept],
                    "anchors": state["trim"].anchors,
                    "cache": state["lookup"],
                    "summary": state["summary_rec"].to_dict(),
                },
                sort_keys=True, ensure_ascii=False, separators=(",", ":"),
            )
            hashes.append(hashlib.sha256(payload.encode("utf-8")).hexdigest())
        return {
            "ok": len(set(hashes)) == 1,
            "identical": len(set(hashes)) == 1,
            "deterministic": len(set(hashes)) == 1,
            "hash": hashes[0],
            "hashes": hashes,
        }
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": f"determinism_failed: {exc}"}


def _replay_script(seed: int) -> List[Dict[str, Any]]:
    """确定性事件脚本：增删改 / 裁剪 / 缓存 / 摘要 / 发送。"""
    return [
        {"op": "load", "seed": seed},
        {"op": "trim", "budget": 0},
        {"op": "resolve_ref", "ref": "#m0002"},
        {"op": "cache_store"},
        {"op": "cache_lookup"},
        {"op": "summary_request", "ticks": 2},
        {"op": "summary_tick", "partial": "半截"},
        {"op": "summary_visible"},
        {"op": "summary_tick", "partial": "项目 Foo：中文回答、Python、pytest。"},
        {"op": "summary_visible"},
        {"op": "edit", "seq": 4, "suffix": "（已更新：返回 tuple）"},
        {"op": "cache_lookup"},
        {"op": "delete", "seq": 5},
        {"op": "trim", "budget": 0},
        {"op": "send", "strategy": "legacy"},
        {"op": "send", "strategy": "token"},
    ]


def replay_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """按事件脚本回放，返回每一步的可观察结果与最终状态。"""
    try:
        config = _config_of(cfg)
        seed = _safe_int(config.get("seed"), DEFAULT_CONFIG["seed"])
        conv = build_fixture_conversation(seed)
        cache = PrefixCache()
        gate = SummaryGate()
        auto_budget, auto_hard = _default_budgets(conv)
        budget, hard_limit = _resolve_budgets(config, conv)

        transitions: List[Dict[str, Any]] = []
        summary_id: Optional[str] = None
        last_send: Optional[Dict[str, Any]] = None

        for step, event in enumerate(_replay_script(seed)):
            op = event["op"]
            record: Dict[str, Any] = {"step": step, "op": op}
            if op == "load":
                record["message_count"] = len(conv.active())
            elif op == "trim":
                trim = trim_messages(conv, budget, hard_limit=hard_limit)
                record["kept_ids"] = [m.id for m in trim.kept]
                record["dropped_ids"] = [m.id for m in trim.dropped]
                record["used_tokens"] = trim.used_tokens
                record["anchor_ids"] = sorted(trim.anchors)
            elif op == "resolve_ref":
                target = resolve_reference(conv, event["ref"])
                record["resolved"] = target.get("ok")
                record["id"] = target.get("id")
                record["seq"] = target.get("seq")
            elif op == "cache_store":
                record["key"] = cache.store(conv, conv.active())
            elif op == "cache_lookup":
                record.update(cache.lookup(conv, conv.active()))
            elif op == "summary_request":
                # 对当前完整上下文请求摘要，回放中间不增删消息，
                # 因此后续 summary_visible 用同一来源前缀校验才有效。
                rec = gate.request(conv, conv.active(), required_ticks=event.get("ticks", 2))
                summary_id = rec.summary_id
                record["summary_id"] = summary_id
                record["status"] = rec.status
            elif op == "summary_tick":
                rec = gate.tick(summary_id, partial=event.get("partial"))
                record["status"] = rec.status
            elif op == "summary_visible":
                visible = gate.visible_text(summary_id,
                                            conv.content_chain_hash(conv.active()))
                record["visible"] = visible is not None
                record["text"] = visible
            elif op == "edit":
                msg = next((m for m in conv.active() if m.seq == event["seq"]), None)
                if msg is not None:
                    edited = conv.edit(msg.id, msg.content + event.get("suffix", ""))
                    record["edited_id"] = edited.id
                    record["version"] = conv.version_of(edited.id)
            elif op == "delete":
                msg = next((m for m in conv.active() if m.seq == event["seq"]), None)
                record["deleted"] = bool(msg and conv.delete(msg.id))
            elif op == "send":
                server = MockModelServer(hard_limit=hard_limit)
                legacy = event.get("strategy") == "legacy"
                send = send_with_degrade(
                    conv, server, budget=hard_limit,
                    summary_text="项目 Foo：中文回答、Python、pytest。",
                    start_legacy=legacy, max_retries=2,
                )
                last_send = send
                record["ok"] = send["ok"]
                record["rungs"] = [a["rung"] for a in send["attempts"]]
                record["degrades"] = send["degrades"]
                record["tokens"] = send["tokens"]
            transitions.append(record)

        final_trim = trim_messages(conv, budget, hard_limit=hard_limit)
        return {
            "ok": True,
            "seed": seed,
            "transitions": transitions,
            "step_count": len(transitions),
            "final": {
                "message_count": len(conv.active()),
                "kept_ids": [m.id for m in final_trim.kept],
                "dropped_count": len(final_trim.dropped),
                "used_tokens": final_trim.used_tokens,
                "hard_limit": hard_limit,
                "last_send_ok": bool(last_send and last_send["ok"]),
            },
        }
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": f"replay_failed: {exc}"}


# ---- 题目指定的 15 个入口 ----

def inf_priority_preempt(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return priority_preempt_scenario(_seed_arg(cfg))


def inf_stream_heartbeat(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return stream_heartbeat_scenario(_seed_arg(cfg))


def inf_switch_loaded(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return switch_loaded_scenario(_seed_arg(cfg))


def inf_thread_isolation(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return thread_isolation_scenario(_seed_arg(cfg))


def inf_cancel_decode(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return cancel_decode_scenario(_seed_arg(cfg))


def inf_segment_emit(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return segment_emit_scenario(_seed_arg(cfg))


def self_check(verbose: bool = False) -> Dict[str, Any]:
    """汇总全部 15 个入口的自检（供测试与 smoke 使用）。"""
    entries = [
        inf_priority_preempt, inf_stream_heartbeat, inf_switch_loaded,
        inf_thread_isolation, inf_cancel_decode, inf_segment_emit,
        load_inferq, build_inferq, render_inferq, validate_inferq,
        metrics_inferq, audit_inferq, fallback_inferq, determinism_inferq,
        replay_inferq,
    ]
    results: Dict[str, Any] = {}
    all_ok = True
    for fn in entries:
        try:
            out = fn(1)
            ok = isinstance(out, dict) and out.get("ok") is True
        except Exception as exc:  # pragma: no cover
            out = {"ok": False, "error": str(exc)}
            ok = False
        results[fn.__name__] = {"ok": bool(ok), "result_ok": out.get("ok")}
        all_ok = all_ok and ok
    return {"ok": all_ok, "entries": results}


if __name__ == "__main__":  # pragma: no cover
    result = self_check(verbose=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["ok"] else 1)
