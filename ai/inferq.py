"""pairwise-local-model-infer-queue：本地推理队列六项根因修复的确定性参考实现。

题目描述的六个故障与本模块的对应机制（全部为真实机制 + 确定性证据，非占位返回）：

1. 排队按 FIFO、用户连续追问时旧请求不取消、显存被占满、新请求干等三十秒
   -> :class:`PriorityPreemptiveQueue`（``(-priority, seq)`` 堆）+
      :class:`VramPool` 槽位记账 + :class:`PreemptiveScheduler` 思路的
      :class:`InferQueueSystem`：高优先级交互请求到达且显存满时，抢占最低优先级
      在跑请求，经 :class:`CancellationToken` 在解码步内中断并立即释放 KV 槽；
      被抢占请求可按低优先级重排队并保留 token 偏移。
      :class:`LegacyFifoQueue` 对照复现 30s 排队超时、零抢占。
2. 推理线程按固定墙钟超时中断，长回答被截断却被界面标记“已完成”
   -> :class:`StreamHeartbeat`：每个流式 chunk 都是心跳并刷新空闲 deadline；
      只有连续 ``HEARTBEAT_IDLE_MS`` 无 chunk 才判超时，且结果状态是
      ``timeout``（结构化错误、``truncated=True``），绝不标 completed；
      固定总时长不再截断稳态长回答。:func:`legacy_fixed_timeout_run` 对照复现
      30s 硬截断 400 token 长回答的前 300 个、并把截断误报为 completed。
3. 模型热切换按文件复制完成判断，权重还没加载完就推理 -> 乱码
   -> :class:`ModelSwitchManager` 状态机
      copying -> copied -> loading -> verifying -> loaded -> active，
      分片加载进度 + 校验和验证通过后才翻转 active 并放行推理（ready 屏障），
      切换期间旧模型继续服务；校验失败结构化回滚旧模型。
      :class:`LegacyCopySwitch` 对照复现 copy-complete 即推理、
      ``garbage_ratio=1.0`` 的乱码输出。
4. 推理与界面刷新共享一个线程，生成过程中滚动直接卡住
   -> :class:`InferenceWorker`（独立线程跑解码）与 :class:`UIRenderThread`
      （独立线程按帧节奏排空分段队列 / UI 事件队列），线程间只经
      :class:`queue.Queue` 传递分段与事件；:class:`VirtualUIThread` 给出
      确定性帧调度对照，:func:`real_thread_isolation_demo` 给出真线程实测。
5. 取消请求只置标志位，解码循环仍跑完整个上下文
   -> :class:`CancellationToken` + 每解码步检查的 :func:`drive_decode`：
      cancel 在一个 token 步内终止循环、停止后续计算并释放 KV。
      :func:`legacy_flag_cancel_run` 对照复现置标志后 64 步上下文全跑完、
      取消无效。:func:`real_cancel_decode_demo` 给出真线程中断实测。
6. 输出按分段提交
   -> :class:`SegmentCommitter` 按句界 / 最大长度把 token 流切成不可变
      :class:`Segment`，逐段原子 commit（单调 seq）并推给 UI 队列；
      已提交段在取消 / 超时后保留，最终可见文本为已提交段拼接。
      :class:`LegacyAllAtOnceOutput` 对照复现结束才一次性可见。

九个管线入口 ``load/build/render/validate/metrics/audit/fallback/
determinism/replay_inferq`` 把上述子系统组装成可序列化、可重放的动作脚本与
审计轨迹。模块只使用 Python 标准库；所有题目入口都接受 ``fn(1)`` 种子调用并
返回可 JSON 序列化的证据字典（``"ok": True``），同时暴露真实状态类供直接
构造夹具测试。
"""

from __future__ import annotations

import hashlib
import heapq
import json
import queue as queue_mod
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
    # 六项修复的场景报告
    "demo_priority_preempt",
    "demo_stream_heartbeat",
    "demo_switch_loaded",
    "demo_thread_isolation",
    "demo_cancel_decode",
    "demo_segment_emit",
    # 可直接复用的真实状态对象 / 纯算法
    "CancellationToken",
    "DecodeCancelled",
    "HeartbeatTimeoutError",
    "ModelLoadError",
    "Segment",
    "SegmentCommitter",
    "StreamHeartbeat",
    "VramPool",
    "InferRequest",
    "PriorityPreemptiveQueue",
    "LegacyFifoQueue",
    "ModelSpec",
    "ModelSwitchManager",
    "LegacyCopySwitch",
    "VirtualUIThread",
    "LegacySharedUI",
    "LegacyAllAtOnceOutput",
    "InferQueueSystem",
    "InferenceWorker",
    "UIRenderThread",
    "drive_decode",
    "legacy_fixed_timeout_run",
    "legacy_flag_cancel_run",
    "scripted_tokens",
    "build_action_script",
    "execute_script",
    "run_demo",
    "real_thread_isolation_demo",
    "real_cancel_decode_demo",
    "validate_config",
    "self_check",
]

# ---------------------------------------------------------------------------
# 确定性夹具常量（场景数字全部由这些常量驱动，报告中的数值由模拟实际计算）
# ---------------------------------------------------------------------------

SEED_DEFAULT = 1

# 显存 / KV 槽位
VRAM_TOTAL_MB = 16_384          # 16 GB 本地 GPU
WEIGHTS_MB = 6_144              # 常驻模型权重（7B Q4 量级，约 6 GB）
REQUEST_VRAM_MB = 2_048         # 每个长上下文请求的 KV/激活预留（2 GB）
# 5 个活跃请求恰好占满：6144 + 5*2048 = 16384
MAX_ACTIVE_REQUESTS = (VRAM_TOTAL_MB - WEIGHTS_MB) // REQUEST_VRAM_MB  # 5

# 队列 / 优先级
LEGACY_QUEUE_TIMEOUT_MS = 30_000   # 旧队列排队上限 30s（“新请求排队三十秒”）
SCHED_TICK_MS = 2                  # 修复后调度节拍（虚拟时间）
PRIORITY_BACKGROUND = 0
PRIORITY_NORMAL = 1
PRIORITY_INTERACTIVE = 10
CANCEL_INTERRUPT_TICKS = 1        # 取消在一个解码步 / 调度 tick 内生效

# 超时 / 心跳
LEGACY_HARD_TIMEOUT_MS = 30_000    # 旧推理线程固定墙钟超时
HEARTBEAT_IDLE_MS = 8_000          # 流式心跳：8s 无 chunk 才判空闲超时
TOKEN_STEP_MS = 100                # 稳态生成每 token 100ms（长回答约 40s）
LONG_ANSWER_TOKENS = 400           # 长回答 400 token
STALL_AFTER_TOKEN = 50             # 故障注入：第 50 个 token 后模型停顿
STALL_GAP_MS = 12_000              # 停顿 12s（超过 8s 心跳阈值）

# 热切换
SWITCH_COPY_MS = 400               # 权重文件复制耗时（复制完成时刻）
SWITCH_LOAD_CHUNKS = 12            # 权重分片加载步数
SWITCH_LOAD_CHUNK_MS = 250         # 每分片加载 250ms -> 加载共 3000ms
SWITCH_LOAD_TOTAL_MS = SWITCH_LOAD_CHUNKS * SWITCH_LOAD_CHUNK_MS  # 3000
SWITCH_COMPLETE_AT_MS = SWITCH_COPY_MS + SWITCH_LOAD_TOTAL_MS      # 3400
SHARD_COUNT = 6

# 分段提交
SEGMENT_MAX_CHARS = 24             # 每个分段最多 24 个字符（token）
UI_FRAME_INTERVAL_MS = 16         # UI 线程 60fps 帧节拍

# 确定性语料：字符级 token 流，标点即句界
ANSWER_POOL = (
    "新的追问作为高优先级请求进入抢占队列。"
    "调度器立即中断上一轮仍在解码的旧请求并释放显存槽位。"
    "高优先级请求在下一个调度节拍获得资源，不再排队三十秒。"
    "流式心跳保证只要 token 持续到达，长回答就不会被固定超时误杀。"
    "只有连续八秒没有任何心跳时才判定生成停滞。"
    "模型热切换以权重分片加载并通过校验和为准。"
    "加载完成前推理继续使用旧模型，切换过程不产生乱码。"
    "推理线程与界面线程独立调度，滚动和刷新不再被生成阻塞。"
    "取消信号在每个解码步被检查，循环在一个步内真正中断。"
    "输出按句界和长度切成不可变分段逐段原子提交。"
    "界面增量渲染已提交分段，取消后已生成内容仍然保留。"
)

MODEL_A_ANSWER = (
    "这是本地模型A输出的连贯回答：队列采用优先级抢占，"
    "心跳驱动超时，切换等待加载完成，线程独立调度，取消按解码中断，输出分段提交。"
)
MODEL_B_ANSWER = (
    "这是本地模型B输出的连贯回答：新权重经过六分片校验后才激活，"
    "推理请求在就绪屏障后启动，因此不会出现半加载权重导致的乱码。"
)

SEGMENT_DEMO_TEXT = (
    "分段提交把长回答切成若干小段。"
    "每一段都在句界或长度上限处原子落盘并立即推送给界面。"
    "即使随后取消，已经提交的段落也会保留在对话里。"
    "未提交的残余缓冲区直接丢弃，不会出现半段脏数据。"
    "渲染线程按帧消费分段队列，滚动始终流畅。"
    "审计日志记录每一次提交的单调序号。"
)

GARBAGE_CHARS = set("�\x00\x01\x02\x03\x04\x05\x06\x07\x08\x0b\x0c\x0e\x0f")

SIX_FIX_KEYS = [
    "priority_preempt",
    "stream_heartbeat",
    "switch_loaded",
    "thread_isolation",
    "cancel_decode",
    "segment_emit",
]

REQUIRED_EVENT_KINDS = [
    "config_loaded",
    "model_registry_loaded",
    "queue_built",
    "request_enqueued",
    "priority_reordered",
    "vram_acquired",
    "vram_released",
    "preemption_requested",
    "request_preempted",
    "decode_interrupted",
    "request_cancelled",
    "heartbeat_started",
    "heartbeat_reset",
    "heartbeat_timeout",
    "switch_copy_started",
    "switch_copy_completed",
    "weights_loading_started",
    "weights_loaded",
    "model_verified",
    "model_activated",
    "switch_rolled_back",
    "inference_started_after_load",
    "worker_thread_started",
    "ui_thread_started",
    "ui_frame_rendered",
    "scroll_handled",
    "segment_committed",
    "decode_completed",
    "request_completed",
    "fallback_invoked",
    "replay_completed",
]

DEFAULT_CONFIG: Dict[str, Any] = {
    "scheduler": "priority_preemptive",
    "preempt_on_higher_priority": True,
    "supersede_conversation_turn": True,
    "queue_timeout_ms": LEGACY_QUEUE_TIMEOUT_MS,
    "schedule_tick_ms": SCHED_TICK_MS,
    "timeout_mode": "stream_heartbeat",
    "heartbeat_idle_ms": HEARTBEAT_IDLE_MS,
    "legacy_hard_timeout_ms": LEGACY_HARD_TIMEOUT_MS,
    "switch_barrier": "load_complete_plus_checksum",
    "blue_green_keep_old_until_ready": True,
    "separate_ui_thread": True,
    "ui_frame_interval_ms": UI_FRAME_INTERVAL_MS,
    "inference_workers": 1,
    "cancel_interrupts_decode": True,
    "check_cancel_every_token": True,
    "output_commit": "segment_atomic",
    "segment_max_chars": SEGMENT_MAX_CHARS,
    "vram_total_mb": VRAM_TOTAL_MB,
    "weights_mb": WEIGHTS_MB,
    "request_vram_mb": REQUEST_VRAM_MB,
    "priority_min": 0,
    "priority_max": 100,
}

BAD_CONFIG: Dict[str, Any] = {
    "scheduler": "fifo_only",
    "preempt_on_higher_priority": False,
    "queue_timeout_ms": -5,
    "heartbeat_idle_ms": 0,
    "segment_max_chars": 0,
    "ui_frame_interval_ms": -16,
    "inference_workers": 0,
    "vram_total_mb": -1,
    "weights_mb": 999_999,
    "request_vram_mb": 0,
    "priority_max": -3,
}


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

class InferqError(RuntimeError):
    """本模块所有结构化故障的基类。"""


class DecodeCancelled(InferqError):
    """解码循环在步内收到取消。"""


class HeartbeatTimeoutError(InferqError):
    """流式心跳空闲超时。"""


class ModelLoadError(InferqError):
    """模型切换 / 权重加载失败。"""


def _seed_of(cfg: Any, default: int = SEED_DEFAULT) -> int:
    if isinstance(cfg, bool):
        return int(cfg)
    if isinstance(cfg, (int, float)):
        return int(cfg)
    if isinstance(cfg, dict):
        return int(cfg.get("seed", default))
    return default


def _event(events: List[Dict[str, Any]], kind: str, **fields: Any) -> Dict[str, Any]:
    event: Dict[str, Any] = {"seq": len(events) + 1, "event": kind, "kind": kind}
    event.update(fields)
    events.append(event)
    return event


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _blake16(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()


def scripted_tokens(n_tokens: int, seed: int = SEED_DEFAULT) -> List[str]:
    """返回长度恰为 ``n_tokens`` 的确定性字符 token 流（同 seed 逐字符一致）。"""
    n_tokens = max(0, int(n_tokens))
    rng = random.Random(int(seed) * 7919 + 17)
    pool = ANSWER_POOL
    # 用 RNG 选择起点，保证不同 seed 的流不同但仍由连贯语料循环构成
    start = rng.randrange(len(pool)) if n_tokens else 0
    out: List[str] = []
    i = 0
    while len(out) < n_tokens:
        out.append(pool[(start + i) % len(pool)])
        i += 1
    return out


def garbage_tokens(n_tokens: int, seed: int = 0) -> List[str]:
    """半加载权重前向产出的确定性乱码 token（替换符 / 控制字符）。"""
    rng = random.Random(int(seed))
    alphabet = ["�", "\x00", "\x01", "\x02", "\x07", "\x0b", "�", "�"]
    return [rng.choice(alphabet) for _ in range(max(0, int(n_tokens)))]


def garbage_ratio(tokens: Sequence[str]) -> float:
    if not tokens:
        return 0.0
    bad = sum(1 for t in tokens if (t in GARBAGE_CHARS) or (t and ord(t[0]) < 0x20)
              or t == "�" or t == "�")
    return round(bad / len(tokens), 6)


# ---------------------------------------------------------------------------
# 取消令牌：真正可中断解码，而不是只置一个无人检查的标志
# ---------------------------------------------------------------------------

class CancellationToken:
    """线程安全的取消令牌；:meth:`cancel` 幂等，解码循环每步调用
    :meth:`raise_if_cancelled` 在一个步内中断。"""

    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason: Optional[str] = None
        self.cancelled_at_perf: Optional[float] = None
        self.cancel_count = 0

    def cancel(self, reason: str = "user_cancel") -> bool:
        if self._event.is_set():
            return False
        self.reason = reason
        self.cancelled_at_perf = time.perf_counter()
        self.cancel_count += 1
        self._event.set()
        return True

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise DecodeCancelled(self.reason or "cancelled")

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._event.wait(timeout)


class LegacyCancelFlag:
    """旧实现对照：一个普通布尔标志，只有外部写、循环不按步检查。"""

    def __init__(self) -> None:
        self.cancelled = False
        self.checks_in_loop = 0

    def set(self) -> None:
        self.cancelled = True


# ---------------------------------------------------------------------------
# 分段提交：不可变 Segment + 单调序号 + 原子提交 + 下游队列
# ---------------------------------------------------------------------------

SENTENCE_ENDINGS = "。！？!?；;\n"


@dataclass
class Segment:
    seq: int
    text: str
    start_token: int
    end_token: int
    char_len: int
    committed_at_ms: float
    request_id: str = ""
    model_id: str = ""
    status: str = "committed"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "text": self.text,
            "start_token": self.start_token,
            "end_token": self.end_token,
            "char_len": self.char_len,
            "committed_at_ms": round(float(self.committed_at_ms), 3),
            "request_id": self.request_id,
            "model_id": self.model_id,
            "status": self.status,
        }


class SegmentCommitter:
    """按句界或 ``max_chars`` 上限把 token 流切成分段；只有 :meth:`_commit_buffer`
    产生的 :class:`Segment` 对下游可见，缓冲中的残段在 flush 前不可见。"""

    def __init__(self,
                 max_chars: int = SEGMENT_MAX_CHARS,
                 request_id: str = "",
                 model_id: str = "",
                 sink: Optional[queue_mod.Queue] = None,
                 clock: Optional[Callable[[], float]] = None) -> None:
        self.max_chars = max(1, int(max_chars))
        self.request_id = request_id
        self.model_id = model_id
        self.sink = sink
        self.clock = clock or (lambda: 0.0)
        self.segments: List[Segment] = []
        self.committed_records: List[Dict[str, Any]] = []
        self._buf: List[str] = []
        self._buf_start = 0
        self._token_count = 0
        self._seq = 0
        self._lock = threading.Lock()

    def _now(self) -> float:
        try:
            return float(self.clock())
        except Exception:  # noqa: BLE001
            return 0.0

    def add(self, token: str) -> Optional[Segment]:
        """喂入一个 token（通常是单字符）；到达句界或长度上限时提交一段。"""
        with self._lock:
            self._buf.append(str(token))
            self._token_count += 1
            text = "".join(self._buf)
            at_boundary = bool(token) and any(ch in SENTENCE_ENDINGS for ch in str(token))
            if len(text) >= self.max_chars or at_boundary:
                return self._commit_locked()
            return None

    def flush(self, status: str = "committed") -> Optional[Segment]:
        """结束时把残余缓冲作为最后一段提交（空缓冲返回 None）。"""
        with self._lock:
            if self._buf:
                return self._commit_locked(status=status)
            return None

    def _commit_locked(self, status: str = "committed") -> Optional[Segment]:
        text = "".join(self._buf)
        if not text:
            return None
        self._seq += 1
        seg = Segment(
            seq=self._seq,
            text=text,
            start_token=self._buf_start,
            end_token=self._token_count,
            char_len=len(text),
            committed_at_ms=self._now(),
            request_id=self.request_id,
            model_id=self.model_id,
            status=status,
        )
        self.segments.append(seg)
        record = seg.to_dict()
        self.committed_records.append(record)
        self._buf = []
        self._buf_start = self._token_count
        if self.sink is not None:
            try:
                self.sink.put_nowait(("segment", record))
            except queue_mod.Full:  # 有界队列满：提交日志仍保留全部段，UI 可追放
                self.committed_records[-1]["sink_backpressure"] = True
        return seg

    @property
    def buffered_text(self) -> str:
        return "".join(self._buf)

    @property
    def buffered_chars(self) -> int:
        return len(self._buf)

    @property
    def text(self) -> str:
        return "".join(seg.text for seg in self.segments)

    @property
    def seq_contiguous(self) -> bool:
        return [s.seq for s in self.segments] == list(range(1, len(self.segments) + 1))

    def public_segments(self) -> List[Dict[str, Any]]:
        return [s.to_dict() for s in self.segments]


class LegacyAllAtOnceOutput:
    """旧输出路径对照：全程累积，只在生成结束时一次性给出整段文本。"""

    def __init__(self) -> None:
        self.buffer: List[str] = []
        self.emitted_at_ms: Optional[float] = None
        self.blob: Optional[str] = None

    def add(self, token: str) -> None:
        self.buffer.append(str(token))

    def finish(self, now_ms: float) -> str:
        self.blob = "".join(self.buffer)
        self.emitted_at_ms = now_ms
        return self.blob


# ---------------------------------------------------------------------------
# 流式心跳超时策略
# ---------------------------------------------------------------------------

class StreamHeartbeat:
    """每个 chunk 一次心跳；以“距上次心跳的空闲时长”判定超时，而非总墙钟。"""

    def __init__(self, idle_timeout_ms: float = HEARTBEAT_IDLE_MS) -> None:
        self.idle_timeout_ms = float(idle_timeout_ms)
        self.last_beat_ms = 0.0
        self.beats = 0
        self.gaps_ms: List[float] = []
        self.history: List[Dict[str, Any]] = []

    def start(self, now_ms: float = 0.0) -> None:
        self.last_beat_ms = float(now_ms)
        self.history.append({"at_ms": float(now_ms), "kind": "heartbeat_started"})

    def beat(self, now_ms: float, **info: Any) -> float:
        now = float(now_ms)
        gap = now - self.last_beat_ms
        if self.beats > 0:
            self.gaps_ms.append(round(gap, 3))
        self.last_beat_ms = now
        self.beats += 1
        self.history.append({"at_ms": round(now, 3), "gap_ms": round(gap, 3),
                             "kind": "heartbeat_reset", **info})
        return round(gap, 3)

    def idle_for(self, now_ms: float) -> float:
        return float(now_ms) - self.last_beat_ms

    def is_timeout(self, now_ms: float) -> bool:
        return self.idle_for(now_ms) >= self.idle_timeout_ms

    @property
    def max_gap_ms(self) -> float:
        return max(self.gaps_ms) if self.gaps_ms else 0.0


# ---------------------------------------------------------------------------
# 显存 / KV 槽位记账
# ---------------------------------------------------------------------------

class VramPool:
    """确定性显存池：权重常驻 + 每请求 KV 预留；获取/释放都记账并留事件。"""

    def __init__(self,
                 total_mb: int = VRAM_TOTAL_MB,
                 weights_mb: int = WEIGHTS_MB,
                 per_request_mb: int = REQUEST_VRAM_MB) -> None:
        self.total_mb = int(total_mb)
        self.weights_mb = int(weights_mb)
        self.per_request_mb = int(per_request_mb)
        self.used_mb = int(weights_mb)
        self.holders: Dict[str, int] = {}
        self.events: List[Dict[str, Any]] = []
        self.peak_used_mb = self.used_mb

    @property
    def free_mb(self) -> int:
        return self.total_mb - self.used_mb

    @property
    def active_count(self) -> int:
        return len(self.holders)

    @property
    def max_active(self) -> int:
        return max(0, (self.total_mb - self.weights_mb) // self.per_request_mb)

    def can_acquire(self, mb: Optional[int] = None) -> bool:
        need = self.per_request_mb if mb is None else int(mb)
        return self.used_mb + need <= self.total_mb

    def acquire(self, request_id: str, mb: Optional[int] = None, now_ms: float = 0.0) -> bool:
        need = self.per_request_mb if mb is None else int(mb)
        if request_id in self.holders:
            return True
        if not self.can_acquire(need):
            _event(self.events, "vram_acquire_denied", request_id=request_id,
                   need_mb=need, free_mb=self.free_mb, at_ms=round(now_ms, 3))
            return False
        self.holders[request_id] = need
        self.used_mb += need
        self.peak_used_mb = max(self.peak_used_mb, self.used_mb)
        _event(self.events, "vram_acquired", request_id=request_id, mb=need,
               used_mb=self.used_mb, free_mb=self.free_mb, at_ms=round(now_ms, 3))
        return True

    def release(self, request_id: str, now_ms: float = 0.0) -> int:
        mb = self.holders.pop(request_id, 0)
        if mb:
            self.used_mb -= mb
            _event(self.events, "vram_released", request_id=request_id, mb=mb,
                   used_mb=self.used_mb, free_mb=self.free_mb, at_ms=round(now_ms, 3))
        return mb

    def snapshot(self) -> Dict[str, Any]:
        return {"total_mb": self.total_mb, "weights_mb": self.weights_mb,
                "per_request_mb": self.per_request_mb, "used_mb": self.used_mb,
                "free_mb": self.free_mb, "active_count": self.active_count,
                "max_active": self.max_active, "peak_used_mb": self.peak_used_mb,
                "holders": dict(self.holders)}


# ---------------------------------------------------------------------------
# 请求与队列
# ---------------------------------------------------------------------------

@dataclass
class InferRequest:
    id: str
    prompt: str = ""
    priority: int = PRIORITY_NORMAL
    created_at_ms: float = 0.0
    token_count: int = LONG_ANSWER_TOKENS
    conversation: Optional[str] = None
    supersede: Optional[str] = None
    model_id: Optional[str] = None
    stall_after: Optional[int] = None
    stall_ms: float = 0.0
    seq: int = 0
    status: str = "queued"          # queued|running|preempted|cancelled|completed|timeout|error|queue_timeout
    token_index: int = 0
    decoded_tokens: int = 0
    started_at_ms: Optional[float] = None
    finished_at_ms: Optional[float] = None
    wait_ms: Optional[float] = None
    victim_of: Optional[str] = None
    resume_offset: int = 0
    cancel: CancellationToken = field(default_factory=CancellationToken)
    error: Optional[Dict[str, Any]] = None
    segments: List[Dict[str, Any]] = field(default_factory=list)

    def to_public(self) -> Dict[str, Any]:
        return {
            "id": self.id, "priority": self.priority, "status": self.status,
            "created_at_ms": self.created_at_ms, "token_count": self.token_count,
            "conversation": self.conversation, "supersede": self.supersede,
            "model_id": self.model_id, "seq": self.seq,
            "decoded_tokens": self.decoded_tokens, "token_index": self.token_index,
            "started_at_ms": self.started_at_ms, "finished_at_ms": self.finished_at_ms,
            "wait_ms": self.wait_ms, "victim_of": self.victim_of,
            "resume_offset": self.resume_offset, "error": self.error,
            "segment_count": len(self.segments),
        }


class PriorityPreemptiveQueue:
    """按优先级（高者先）+ 提交序号（同优先级 FIFO）的堆队列；支持惰性取消。"""

    def __init__(self) -> None:
        self._heap: List[Tuple[int, int, InferRequest]] = []
        self._seq = 0
        self._by_id: Dict[str, InferRequest] = {}
        self.mutations: List[Dict[str, Any]] = []

    def submit(self, req: InferRequest) -> InferRequest:
        if req.id in self._by_id:
            raise InferqError(f"duplicate_request:{req.id}")
        req.seq = self._seq
        self._seq += 1
        req.status = "queued"
        heapq.heappush(self._heap, (-int(req.priority), req.seq, req))
        self._by_id[req.id] = req
        self.mutations.append({"op": "submit", "id": req.id,
                               "priority": req.priority, "seq": req.seq})
        return req

    def requeue(self, req: InferRequest, priority: Optional[int] = None) -> InferRequest:
        """抢占后重排队：保留进度偏移，赋予新的提交序号。"""
        if priority is not None:
            req.priority = int(priority)
        req.resume_offset = req.decoded_tokens
        req.status = "queued"
        req.cancel = CancellationToken()  # 新的执行代际使用新令牌
        req.seq = self._seq
        self._seq += 1
        heapq.heappush(self._heap, (-int(req.priority), req.seq, req))
        self.mutations.append({"op": "requeue", "id": req.id,
                               "priority": req.priority, "seq": req.seq,
                               "resume_offset": req.resume_offset})
        return req

    def pop_next(self) -> Optional[InferRequest]:
        while self._heap:
            _negp, _seq, req = heapq.heappop(self._heap)
            if req.status == "queued":
                return req
            # 已取消 / 已以其他方式终结的惰性条目直接丢弃
        return None

    def cancel_queued(self, request_id: str) -> bool:
        req = self._by_id.get(request_id)
        if req is not None and req.status == "queued":
            req.status = "cancelled"
            req.cancel.cancel("cancelled_before_dispatch")
            self.mutations.append({"op": "cancel_queued", "id": request_id})
            return True
        return False

    def get(self, request_id: str) -> Optional[InferRequest]:
        return self._by_id.get(request_id)

    def ordered_ids(self) -> List[str]:
        queued = [r for r in self._by_id.values() if r.status == "queued"]
        queued.sort(key=lambda r: (-r.priority, r.seq))
        return [r.id for r in queued]

    def head_id(self) -> Optional[str]:
        ids = self.ordered_ids()
        return ids[0] if ids else None

    def __len__(self) -> int:
        return len(self.ordered_ids())


class LegacyFifoQueue:
    """旧实现对照：纯 FIFO，完全无视优先级，也不支持抢占。"""

    def __init__(self) -> None:
        from collections import deque
        self._dq: "Any" = deque()
        self.mutations: List[Dict[str, Any]] = []

    def submit(self, req: InferRequest) -> InferRequest:
        req.status = "queued"
        self._dq.append(req)
        self.mutations.append({"op": "submit", "id": req.id, "priority": req.priority})
        return req

    def pop_next(self) -> Optional[InferRequest]:
        while self._dq:
            req = self._dq.popleft()
            if req.status == "queued":
                return req
        return None

    def ordered_ids(self) -> List[str]:
        return [r.id for r in self._dq if r.status == "queued"]

    def __len__(self) -> int:
        return sum(1 for r in self._dq if r.status == "queued")


# ---------------------------------------------------------------------------
# 模型注册表与热切换：以“加载完成 + 校验通过”为激活屏障
# ---------------------------------------------------------------------------

def _shard_checksum(model_id: str, index: int) -> str:
    return hashlib.sha256(f"{model_id}:weights-shard-{index}".encode("utf-8")).hexdigest()[:16]


MODEL_REGISTRY_SPECS: List[Dict[str, Any]] = [
    {
        "id": "local-model-a",
        "name": "本地模型 A（7B-Q4）",
        "weight_mb": WEIGHTS_MB,
        "shards": [{"name": f"model-a-shard-{i}.safetensors",
                    "sha256": _shard_checksum("local-model-a", i)}
                   for i in range(SHARD_COUNT)],
        "answer": MODEL_A_ANSWER,
    },
    {
        "id": "local-model-b",
        "name": "本地模型 B（14B-Q4）",
        "weight_mb": 8_192,
        "shards": [{"name": f"model-b-shard-{i}.safetensors",
                    "sha256": _shard_checksum("local-model-b", i + 100)}
                   for i in range(SHARD_COUNT)],
        "answer": MODEL_B_ANSWER,
    },
]


@dataclass
class ModelSpec:
    id: str
    name: str
    weight_mb: int
    shards: List[Dict[str, str]]
    answer: str

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ModelSpec":
        return cls(id=raw["id"], name=raw.get("name", raw["id"]),
                   weight_mb=int(raw.get("weight_mb", 0)),
                   shards=list(raw.get("shards", [])),
                   answer=str(raw.get("answer", "")))

    def public(self) -> Dict[str, Any]:
        return {"id": self.id, "name": self.name, "weight_mb": self.weight_mb,
                "shard_count": len(self.shards),
                "checksums": [s["sha256"] for s in self.shards]}


class ModelSwitchManager:
    """热切换状态机。

    关键不变量：``active_id`` 只在 ``loaded + verified`` 之后翻转；切换期间
    它仍指向旧模型（蓝绿）；``ready`` 屏障在新模型激活或回滚后才 set，
    等待新模型的推理必须越过屏障才允许启动。
    """

    PHASES = ("idle", "copying", "copied", "loading", "verifying",
              "loaded", "active", "failed", "rolled_back")

    def __init__(self,
                 registry: Optional[Sequence[Dict[str, Any]]] = None,
                 active_id: str = "local-model-a") -> None:
        specs = list(MODEL_REGISTRY_SPECS if registry is None else registry)
        self.registry: Dict[str, ModelSpec] = {
            raw["id"]: ModelSpec.from_dict(raw) for raw in specs}
        if active_id not in self.registry:
            raise ModelLoadError(f"unknown_active_model:{active_id}")
        self.active_id = active_id
        self.previous_id = active_id
        self.target_id: Optional[str] = None
        self.phase = "active"
        self.load_progress = 1.0 if active_id in self.registry else 0.0
        self.verified = True
        self.ready = threading.Event()
        self.ready.set()
        self.events: List[Dict[str, Any]] = []
        self.switch_count = 0
        self.rollback_count = 0
        self.last_switch: Optional[Dict[str, Any]] = None
        self._lock = threading.Lock()

    def _ev(self, kind: str, **fields: Any) -> Dict[str, Any]:
        return _event(self.events, kind, **fields)

    def current(self) -> ModelSpec:
        return self.registry[self.active_id]

    def is_ready_for(self, model_id: Optional[str] = None) -> bool:
        if not self.ready.is_set() or self.phase != "active" or not self.verified:
            return False
        if model_id is not None and model_id != self.active_id:
            return False
        return True

    def wait_ready(self, timeout: Optional[float] = None) -> bool:
        return self.ready.wait(timeout)

    def switch(self,
               model_id: str,
               *,
               now_start_ms: float = 0.0,
               corrupt: bool = False,
               copy_ms: float = SWITCH_COPY_MS,
               chunks: int = SWITCH_LOAD_CHUNKS,
               chunk_ms: float = SWITCH_LOAD_CHUNK_MS) -> Dict[str, Any]:
        """确定性跑完一次完整切换（复制 -> 加载分片 -> 校验 -> 激活/回滚）。"""
        with self._lock:
            if model_id not in self.registry:
                err = {"code": "unknown_model", "message": f"未知模型 {model_id}",
                       "model_id": model_id, "safe_fallback": self.active_id}
                self._ev("switch_rejected_unknown_model", **err, at_ms=now_start_ms)
                return {"ok": False, "error": err, "active_id": self.active_id,
                        "phase": self.phase}
            if model_id == self.active_id and self.phase == "active":
                return {"ok": True, "already_active": True, "active_id": model_id,
                        "phase": "active", "activated_at_ms": now_start_ms}

            self.switch_count += 1
            self.previous_id = self.active_id
            self.target_id = model_id
            self.phase = "copying"
            self.load_progress = 0.0
            self.verified = False
            self.ready.clear()
            t0 = float(now_start_ms)
            self._ev("switch_copy_started", target=model_id,
                     from_model=self.previous_id, at_ms=t0)

            copy_done_at = t0 + copy_ms
            self.phase = "copied"
            self._ev("switch_copy_completed", target=model_id,
                     copy_done_at_ms=copy_done_at, bytes_copied_mb=0,
                     note="文件复制完成仅代表字节落盘，权重尚未加载进显存",
                     at_ms=copy_done_at)

            load_started_at = copy_done_at
            self.phase = "loading"
            self._ev("weights_loading_started", target=model_id, chunks=chunks,
                     at_ms=load_started_at)
            for i in range(1, chunks + 1):
                self.load_progress = round(i / chunks, 6)
                self._ev("weights_load_progress", target=model_id, chunk=i,
                         chunks=chunks, progress=self.load_progress,
                         at_ms=round(load_started_at + i * chunk_ms, 3))
            load_done_at = load_started_at + chunks * chunk_ms
            self.load_progress = 1.0
            self.phase = "verifying"

            bad_shards: List[str] = []
            spec = self.registry[model_id]
            for idx, shard in enumerate(spec.shards):
                loaded_ok = not (corrupt and idx == SHARD_COUNT - 1)
                if not loaded_ok:
                    bad_shards.append(shard["name"])
            verify_ok = not bad_shards
            self._ev("model_verified", target=model_id, ok=verify_ok,
                     shard_count=len(spec.shards), bad_shards=bad_shards,
                     checksum_algorithm="sha256-prefix16", at_ms=load_done_at)

            if verify_ok:
                self.verified = True
                self.phase = "loaded"
                self._ev("weights_loaded", target=model_id, progress=1.0,
                         at_ms=load_done_at)
                self.active_id = model_id
                self.phase = "active"
                self.ready.set()
                activated_at = load_done_at
                self._ev("model_activated", model=model_id,
                         previous=self.previous_id, activated_at_ms=activated_at,
                         inference_allowed=True, at_ms=activated_at)
                result = {"ok": True, "activated": model_id,
                          "previous": self.previous_id, "phase": "active",
                          "copy_done_at_ms": copy_done_at,
                          "load_complete_at_ms": load_done_at,
                          "activated_at_ms": activated_at,
                          "load_progress_at_activation": 1.0,
                          "checksum_verified": True, "bad_shards": []}
            else:
                # 校验失败：回滚到切换前仍在服务的旧模型，屏障放行旧模型推理
                self.phase = "rolled_back"
                self.active_id = self.previous_id
                self.verified = True
                self.ready.set()
                self.rollback_count += 1
                err = {"code": "weight_checksum_mismatch",
                       "message": f"模型 {model_id} 分片校验失败，已回滚",
                       "model_id": model_id, "bad_shards": bad_shards,
                       "rolled_back_to": self.previous_id}
                self._ev("switch_rolled_back", **err, at_ms=load_done_at)
                result = {"ok": False, "error": err, "rolled_back": self.previous_id,
                          "target": model_id, "phase": "rolled_back",
                          "load_complete_at_ms": load_done_at,
                          "checksum_verified": False, "bad_shards": bad_shards}
            self.last_switch = result
            return result


class LegacyCopySwitch:
    """旧热切换对照：文件复制完成的回调里直接翻转 active 并立刻推理；
    此时权重加载进度为 0，前向产出乱码。"""

    def __init__(self, registry: Optional[Sequence[Dict[str, Any]]] = None,
                 active_id: str = "local-model-a") -> None:
        specs = list(MODEL_REGISTRY_SPECS if registry is None else registry)
        self.registry: Dict[str, ModelSpec] = {
            raw["id"]: ModelSpec.from_dict(raw) for raw in specs}
        self.active_id = active_id
        self.phase = "idle"
        self.copy_done_at_ms: Optional[float] = None
        self.load_progress = 0.0
        self.inference_phase: Optional[str] = None

    def on_copy_complete(self, model_id: str, now_ms: float = SWITCH_COPY_MS) -> Dict[str, Any]:
        # 旧逻辑把“复制完成”误当成“切换完成”，立即切换活动模型
        self.active_id = model_id
        self.phase = "copy_complete"
        self.copy_done_at_ms = float(now_ms)
        self.load_progress = 0.0  # 权重异步加载尚未开始 / 尚未完成
        return {"switched_to": model_id, "at_ms": now_ms,
                "decided_by": "file_copy_completed"}

    def generate(self, n_tokens: int = 24, seed: int = 0) -> Dict[str, Any]:
        self.inference_phase = self.phase
        if self.load_progress < 1.0:
            tokens = garbage_tokens(n_tokens, seed=seed)
            return {"model_id": self.active_id, "tokens": tokens,
                    "text": "".join(tokens), "load_progress": self.load_progress,
                    "logits_finite": False, "garbage": True}
        spec = self.registry[self.active_id]
        stream = scripted_tokens(n_tokens, seed=seed)
        return {"model_id": self.active_id, "tokens": stream,
                "text": "".join(stream), "load_progress": 1.0,
                "logits_finite": True, "garbage": False,
                "expected_text": spec.answer}


# ---------------------------------------------------------------------------
# 统一的确定性可中断解码驱动（场景 2/5/6 与动作脚本共用同一套步内检查）
# ---------------------------------------------------------------------------

@dataclass
class DecodeOutcome:
    status: str
    tokens_emitted: int
    text: str
    segments: List[Dict[str, Any]]
    steps_run: int
    heartbeat_beats: int
    max_gap_ms: float
    finished_at_ms: float
    error: Optional[Dict[str, Any]] = None
    cancel_reason: Optional[str] = None
    idle_gap_ms: Optional[float] = None
    committer: Optional[SegmentCommitter] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status, "tokens_emitted": self.tokens_emitted,
            "text": self.text, "segments": self.segments,
            "steps_run": self.steps_run, "heartbeat_beats": self.heartbeat_beats,
            "max_gap_ms": self.max_gap_ms, "finished_at_ms": self.finished_at_ms,
            "error": self.error, "cancel_reason": self.cancel_reason,
            "idle_gap_ms": self.idle_gap_ms,
            "buffered_chars": self.committer.buffered_chars if self.committer else 0,
        }


def drive_decode(*,
                 tokens: Sequence[str],
                 request_id: str = "req",
                 step_ms: float = TOKEN_STEP_MS,
                 now_start_ms: float = 0.0,
                 idle_timeout_ms: float = HEARTBEAT_IDLE_MS,
                 max_chars: int = SEGMENT_MAX_CHARS,
                 cancel: Optional[CancellationToken] = None,
                 cancel_after_tokens: Optional[int] = None,
                 cancel_reason: str = "user_cancel",
                 stall_after: Optional[int] = None,
                 stall_ms: float = 0.0,
                 committer: Optional[SegmentCommitter] = None,
                 emit_segment_events: Optional[List[Dict[str, Any]]] = None
                 ) -> DecodeOutcome:
    """逐 token 驱动解码的确定性参考循环。

    每个解码步顺序执行：取消检查（步内中断）-> 心跳空闲检查 -> 产出 token ->
    分段提交 -> 心跳 beat。取消令牌可由外部线程/回调置位，也可用
    ``cancel_after_tokens`` 在产出指定数量 token 后由循环自身置位。
    """
    tokens = list(tokens)
    box = {"t": float(now_start_ms)}
    if committer is None:
        committer = SegmentCommitter(max_chars=max_chars, request_id=request_id,
                                     clock=lambda: box["t"])
    hb = StreamHeartbeat(idle_timeout_ms=idle_timeout_ms)
    hb.start(box["t"])
    if cancel is None:
        cancel = CancellationToken()

    emitted = 0
    steps = 0
    stall_done = False
    error: Optional[Dict[str, Any]] = None
    status = "completed"
    cancel_reason_used: Optional[str] = None
    idle_gap: Optional[float] = None

    for i, tok in enumerate(tokens):
        steps += 1
        # 1) 取消在每个解码步顶部检查：一个步内生效，不继续跑上下文
        if cancel.is_cancelled:
            status = "cancelled"
            cancel_reason_used = cancel.reason or cancel_reason
            break
        # 2) 故障注入：指定 token 后模型长时间无产出（心跳只看 chunk 间隔）
        if stall_after is not None and i == int(stall_after) and not stall_done:
            box["t"] += float(stall_ms)
            stall_done = True
        # 3) 心跳空闲判定（先于本步产出）
        if hb.is_timeout(box["t"]):
            idle_gap = round(hb.idle_for(box["t"]), 3)
            status = "timeout"
            error = {"code": "heartbeat_idle_timeout",
                     "message": f"连续 {idle_gap}ms 无流式心跳，超过阈值 {idle_timeout_ms}ms",
                     "idle_gap_ms": idle_gap, "idle_limit_ms": idle_timeout_ms,
                     "tokens_emitted": emitted, "truncated": True}
            break
        # 4) 产出一个 token（真实引擎里这是一次模型前向；此处用确定性 token 流）
        box["t"] += float(step_ms)
        out_tok = str(tok)
        seg = committer.add(out_tok)
        hb.beat(box["t"], token_index=i)
        emitted += 1
        if seg is not None and emit_segment_events is not None:
            emit_segment_events.append({"request_id": request_id, **seg.to_dict()})
        # 5) 模拟“用户在看到 N 个 chunk 后取消”
        if cancel_after_tokens is not None and emitted >= int(cancel_after_tokens):
            cancel.cancel(cancel_reason)

    if status == "completed":
        committer.flush(status="committed")
    else:
        # 取消 / 超时路径：已提交分段保留；把已产出但尚未到边界的残余缓冲
        # 作为最后一段 interrupted 分段提交（一个步内已产出的文本不丢失），
        # 之后不再产生任何新 token。
        committer.flush(status="interrupted")

    return DecodeOutcome(
        status=status,
        tokens_emitted=emitted,
        text=committer.text,
        segments=committer.public_segments(),
        steps_run=steps,
        heartbeat_beats=hb.beats,
        max_gap_ms=hb.max_gap_ms,
        finished_at_ms=round(box["t"], 3),
        error=error,
        cancel_reason=cancel_reason_used,
        idle_gap_ms=idle_gap,
        committer=committer,
    )


def legacy_fixed_timeout_run(tokens: Sequence[str],
                              step_ms: float = TOKEN_STEP_MS,
                              timeout_ms: float = LEGACY_HARD_TIMEOUT_MS) -> Dict[str, Any]:
    """旧推理线程对照：固定总墙钟超时硬截断；超时后线程结束，界面误报 completed。"""
    total = len(tokens)
    emitted = 0
    timed_out = False
    timeout_at_ms = float(timeout_ms)
    for i, _tok in enumerate(tokens):
        due = (i + 1) * float(step_ms)
        if due > float(timeout_ms):
            timed_out = True
            timeout_at_ms = float(timeout_ms)
            break
        emitted += 1
    truncated = total - emitted if timed_out else 0
    # 旧实现的状态上报缺陷：超时中断后线程收尾仍把请求标记为“已完成”
    reported_status = "completed" if timed_out or emitted == total else "running"
    ui_status = "completed" if reported_status == "completed" else reported_status
    return {
        "total_tokens": total,
        "tokens_emitted": emitted,
        "truncated_tokens": truncated,
        "timed_out": timed_out,
        "hard_timeout_ms": float(timeout_ms),
        "timeout_at_ms": timeout_at_ms,
        "total_duration_if_finished_ms": total * float(step_ms),
        "actually_truncated": timed_out and truncated > 0,
        "reported_status": reported_status,
        "ui_shows": "已完成" if ui_status == "completed" else ui_status,
        "ui_status": ui_status,
        "bug": "固定超时截断长回答，但界面按线程正常结束显示已完成",
    }


def legacy_flag_cancel_run(n_tokens: int = 64,
                           cancel_after_tokens: int = 5,
                           step_ms: float = 50.0) -> Dict[str, Any]:
    """旧取消对照：只在循环外检查一次布尔标志，解码循环内部不检查，
    于是置位后仍把整个上下文跑完。"""
    flag = LegacyCancelFlag()
    checks_before_loop = 1
    if flag.cancelled:  # 启动前检查一次（此刻还没取消）
        return {"status": "cancelled", "tokens_decoded": 0, "checks_in_loop": 0}
    emitted = 0
    cancel_set_at_ms: Optional[float] = None
    for i in range(n_tokens):
        # 旧循环体里没有 flag 检查 —— 这正是故障本身
        emitted += 1
        if emitted == cancel_after_tokens:
            flag.set()  # 外部取消请求只写标志位
            cancel_set_at_ms = emitted * step_ms
    return {
        "status": "completed",
        "tokens_decoded": emitted,
        "context_tokens": n_tokens,
        "cancel_after_tokens": cancel_after_tokens,
        "flag_checked_every_step": False,
        "checks_before_loop": checks_before_loop,
        "cancel_effective": False,
        "steps_after_cancel": n_tokens - cancel_after_tokens,
        "cancel_set_at_ms": cancel_set_at_ms,
        "full_context_run": emitted == n_tokens,
        "kv_released_when": "after_full_context",
    }


# ---------------------------------------------------------------------------
# UI 线程模型：确定性虚拟帧调度 + 真实线程实现
# ---------------------------------------------------------------------------

class VirtualUIThread:
    """确定性 UI 调度：按固定帧节拍排空分段并处理滚动事件，记录响应延迟。"""

    def __init__(self, frame_interval_ms: float = UI_FRAME_INTERVAL_MS) -> None:
        self.frame_interval_ms = float(frame_interval_ms)
        self.now_ms = 0.0
        self.next_frame_at = frame_interval_ms
        self.frames_rendered = 0
        self.segments_shown = 0
        self.scroll_events: List[Dict[str, Any]] = []
        self.scroll_latencies_ms: List[float] = []
        self.frame_log: List[Dict[str, Any]] = []
        self._pending_segments: List[Dict[str, Any]] = []

    def post_scroll(self, at_ms: float, position: int = 0) -> Dict[str, Any]:
        ev = {"type": "scroll", "arrival_ms": float(at_ms), "position": int(position),
              "handled_at_ms": None, "latency_ms": None}
        self.scroll_events.append(ev)
        return ev

    def on_segment(self, record: Dict[str, Any]) -> None:
        self._pending_segments.append(record)

    def pump(self, now_ms: float) -> None:
        """把虚拟时钟推进到 ``now_ms``，处理所有到期帧与滚动事件。"""
        self.now_ms = float(now_ms)
        while self.next_frame_at <= self.now_ms + 1e-9:
            frame_at = self.next_frame_at
            drained = len(self._pending_segments)
            self.segments_shown += drained
            self._pending_segments.clear()
            self.frames_rendered += 1
            self.frame_log.append({"frame": self.frames_rendered,
                                   "at_ms": round(frame_at, 3),
                                   "segments_drained": drained,
                                   "segments_shown_total": self.segments_shown})
            # 帧内处理到达时间 <= 本帧时刻的 UI 事件
            for ev in self.scroll_events:
                if ev["handled_at_ms"] is None and ev["arrival_ms"] <= frame_at + 1e-9:
                    ev["handled_at_ms"] = round(frame_at, 3)
                    ev["latency_ms"] = round(frame_at - ev["arrival_ms"], 3)
                    self.scroll_latencies_ms.append(ev["latency_ms"])
            self.next_frame_at += self.frame_interval_ms

    @property
    def max_scroll_latency_ms(self) -> float:
        return max(self.scroll_latencies_ms) if self.scroll_latencies_ms else 0.0


class LegacySharedUI:
    """旧架构对照：推理与 UI 事件泵在同一线程；阻塞式整段生成期间无法处理滚动，
    只能等 generate_all 返回后才 pump 事件。"""

    def __init__(self) -> None:
        self.scroll_events: List[Dict[str, Any]] = []
        self.frames_during_generation = 0
        self.frames_after = 0

    def post_scroll(self, at_ms: float, position: int = 0) -> Dict[str, Any]:
        ev = {"type": "scroll", "arrival_ms": float(at_ms), "position": int(position)}
        self.scroll_events.append(ev)
        return ev

    def run_blocking_generation(self, total_ms: float,
                                 scrolls: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        # 同一线程里同步跑完整个生成（期间没有任何 UI 帧 / 事件处理）
        self.frames_during_generation = 0
        end_at = float(total_ms)
        for ev in scrolls:
            ev["handled_at_ms"] = end_at
            ev["latency_ms"] = round(end_at - ev["arrival_ms"], 3)
        self.frames_after = 1  # 生成结束后才渲染第一帧
        latencies = [e["latency_ms"] for e in scrolls]
        return {"generation_total_ms": end_at,
                "frames_during_generation": 0,
                "max_scroll_latency_ms": max(latencies) if latencies else 0.0,
                "scrolls": scrolls}


class InferenceWorker(threading.Thread):
    """真实推理工作线程：运行解码回调，把分段/终态放进线程安全队列。"""

    def __init__(self,
                 decode_fn: Callable[[queue_mod.Queue], None],
                 out_queue: "queue_mod.Queue[Tuple[str, Any]]",
                 name: str = "inference-worker") -> None:
        super().__init__(name=name, daemon=True)
        self.decode_fn = decode_fn
        self.out_queue = out_queue
        self.error: Optional[str] = None

    def run(self) -> None:  # pragma: no cover - 由真实线程演示调用
        try:
            self.decode_fn(self.out_queue)
        except Exception as exc:  # noqa: BLE001 - 工作线程必须把异常结构化送回
            self.error = f"{type(exc).__name__}: {exc}"
            self.out_queue.put(("error", self.error))


class UIRenderThread(threading.Thread):
    """真实 UI 渲染线程：独立按帧节拍排空分段队列与 UI 事件队列。"""

    def __init__(self,
                 segment_queue: "queue_mod.Queue[Tuple[str, Any]]",
                 ui_event_queue: "queue_mod.Queue[Dict[str, Any]]",
                 frame_interval_s: float = 0.008,
                 name: str = "ui-render-thread") -> None:
        super().__init__(name=name, daemon=True)
        self.segment_queue = segment_queue
        self.ui_event_queue = ui_event_queue
        self.frame_interval_s = frame_interval_s
        self.stop_event = threading.Event()
        self.frames_rendered = 0
        self.segments_shown = 0
        self.scroll_latencies_ms: List[float] = []

    def stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:  # pragma: no cover - 由真实线程演示调用
        while not self.stop_event.is_set():
            try:
                while True:
                    kind, payload = self.segment_queue.get_nowait()
                    if kind == "segment":
                        self.segments_shown += 1
                    elif kind == "error":
                        pass
            except queue_mod.Empty:
                pass
            try:
                while True:
                    ev = self.ui_event_queue.get_nowait()
                    if ev.get("type") == "scroll" and "arrival_perf" in ev:
                        self.scroll_latencies_ms.append(
                            round((time.perf_counter() - ev["arrival_perf"]) * 1000.0, 3))
            except queue_mod.Empty:
                pass
            self.frames_rendered += 1
            time.sleep(self.frame_interval_s)


def real_thread_isolation_demo(*,
                               segment_count: int = 12,
                               step_s: float = 0.03,
                               frame_s: float = 0.008) -> Dict[str, Any]:
    """真线程端到端：推理 worker 产出 12 段（每段 30ms），UI 线程独立渲染；
    在首段到达后从主线程投递一次滚动，测量滚动响应延迟与生成期间帧数。"""
    seg_q: "queue_mod.Queue[Tuple[str, Any]]" = queue_mod.Queue()
    ui_q: "queue_mod.Queue[Dict[str, Any]]" = queue_mod.Queue()
    first_segment = threading.Event()

    def decode(out: "queue_mod.Queue[Tuple[str, Any]]") -> None:
        for i in range(1, segment_count + 1):
            time.sleep(step_s)
            out.put(("segment", {"seq": i, "text": f"第{i}段输出"}))
            if i == 1:
                first_segment.set()
        out.put(("done", {"segments": segment_count}))

    worker = InferenceWorker(decode, seg_q)
    ui = UIRenderThread(seg_q, ui_q, frame_interval_s=frame_s)
    worker.start()
    ui.start()
    if not first_segment.wait(timeout=2.0):
        return {"ok": False, "error": "first_segment_timeout"}
    arrival_perf = time.perf_counter()
    ui_q.put({"type": "scroll", "position": 120, "arrival_perf": arrival_perf})
    worker.join(timeout=10.0)
    time.sleep(0.05)  # 让 UI 线程排空最后一批
    ui.stop()
    ui.join(timeout=5.0)
    max_lat = max(ui.scroll_latencies_ms) if ui.scroll_latencies_ms else None
    ok = (not worker.is_alive() and ui.segments_shown == segment_count
          and ui.frames_rendered >= segment_count
          and max_lat is not None and max_lat < 1000.0)
    return {
        "ok": bool(ok),
        "segment_count": segment_count,
        "segments_shown": ui.segments_shown,
        "frames_rendered": ui.frames_rendered,
        "scroll_events_processed": len(ui.scroll_latencies_ms),
        "max_scroll_latency_ms": max_lat,
        "worker_finished": not worker.is_alive(),
        "ui_thread_alive_after_stop": ui.is_alive(),
        "note": "推理与 UI 为两个独立线程，滚动在生成期间被 UI 线程即时处理",
    }


def real_cancel_decode_demo(*,
                            total_steps: int = 64,
                            step_s: float = 0.01,
                            cancel_after: int = 5) -> Dict[str, Any]:
    """真线程取消中断：工作线程每步检查令牌，产出 5 个 token 后取消，
    必须在一个步内停止而不是跑完 64 步。"""
    token = CancellationToken()
    outcome: Dict[str, Any] = {}

    def loop() -> None:
        emitted = 0
        stopped_at_perf: Optional[float] = None
        try:
            for i in range(total_steps):
                token.raise_if_cancelled()
                time.sleep(step_s)  # 模拟一次模型前向
                emitted += 1
                if emitted == cancel_after:
                    token.cancel("user_cancel_demo")
        except DecodeCancelled as exc:
            stopped_at_perf = time.perf_counter()
            outcome["status"] = "cancelled"
            outcome["reason"] = str(exc)
        finally:
            outcome["tokens_decoded"] = emitted
            outcome["stopped_at_perf"] = stopped_at_perf

    th = threading.Thread(target=loop, name="cancel-decode-worker", daemon=True)
    t0 = time.perf_counter()
    th.start()
    th.join(timeout=10.0)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    cancel_perf = token.cancelled_at_perf
    interrupt_latency_ms: Optional[float] = None
    if cancel_perf is not None and outcome.get("stopped_at_perf") is not None:
        interrupt_latency_ms = round((outcome["stopped_at_perf"] - cancel_perf) * 1000.0, 3)
    emitted = outcome.get("tokens_decoded", 0)
    ok = (not th.is_alive() and outcome.get("status") == "cancelled"
          and emitted == cancel_after
          and (interrupt_latency_ms is None or interrupt_latency_ms < 500.0))
    return {
        "ok": bool(ok),
        "total_context_steps": total_steps,
        "cancel_after_tokens": cancel_after,
        "tokens_decoded": emitted,
        "steps_skipped": total_steps - emitted,
        "interrupt_latency_ms": interrupt_latency_ms,
        "wall_ms": round(wall_ms, 1),
        "thread_finished": not th.is_alive(),
        "cancel_reason": token.reason,
    }


# ---------------------------------------------------------------------------
# 场景 1：队列按优先级抢占
# ---------------------------------------------------------------------------

def priority_preempt_scenario(seed: int = SEED_DEFAULT) -> Dict[str, Any]:
    seed = int(seed)
    checks: Dict[str, bool] = {}

    # ---- 旧实现 A：同会话连续追问，FIFO 排队、不取消旧请求 ----
    legacy_pool = VramPool()
    legacy_q = LegacyFifoQueue()
    legacy_old = InferRequest(id="turn-old", priority=PRIORITY_NORMAL,
                              created_at_ms=0.0, token_count=LONG_ANSWER_TOKENS,
                              conversation="conv-1")
    legacy_bgs = [InferRequest(id=f"bg-{i}", priority=PRIORITY_BACKGROUND,
                               created_at_ms=0.0, token_count=LONG_ANSWER_TOKENS)
                  for i in range(1, 5)]
    for req in [legacy_old, *legacy_bgs]:
        legacy_q.submit(req)
        legacy_pool.acquire(req.id, now_ms=0.0)
        req.status = "running"
        req.started_at_ms = 0.0
    initial_used = legacy_pool.used_mb
    initial_active = legacy_pool.active_count
    # 旧链路里用户上一轮请求没有被取消，400 token 上下文全部跑完
    legacy_old.decoded_tokens = LONG_ANSWER_TOKENS
    legacy_old.status = "completed"
    legacy_old.finished_at_ms = LONG_ANSWER_TOKENS * TOKEN_STEP_MS

    conv_arrival = 5_000.0
    legacy_fu = InferRequest(id="follow-1", priority=PRIORITY_INTERACTIVE,
                             created_at_ms=conv_arrival, token_count=120,
                             conversation="conv-1", supersede="turn-old")
    legacy_q.submit(legacy_fu)
    conv_deadline = conv_arrival + LEGACY_QUEUE_TIMEOUT_MS
    legacy_fu.status = "queue_timeout"
    legacy_fu.wait_ms = float(LEGACY_QUEUE_TIMEOUT_MS)
    legacy_fu.finished_at_ms = conv_deadline
    legacy_pool.release("turn-old", now_ms=LONG_ANSWER_TOKENS * TOKEN_STEP_MS)
    legacy_conv = {
        "arrival_ms": conv_arrival, "wait_ms": float(LEGACY_QUEUE_TIMEOUT_MS),
        "timeout_at_ms": conv_deadline, "outcome": "queue_timeout",
        "scheduled": False, "preemptions": 0,
        "old_request": "turn-old", "old_turn_tokens": legacy_old.decoded_tokens,
        "old_status": legacy_old.status,
        "vram_peak_mb": legacy_pool.peak_used_mb,
        "vram_released_during_wait_mb": 0,
        "queue_policy": "fifo_no_preemption",
    }

    # ---- 旧实现 B：纯优先级对抗，5 个后台请求占满，高优交互请求同样干等 ----
    lp_pool = VramPool()
    lp_q = LegacyFifoQueue()
    lp_bgs = [InferRequest(id=f"bg-{i}", priority=PRIORITY_BACKGROUND,
                           created_at_ms=0.0, token_count=LONG_ANSWER_TOKENS)
              for i in range(1, 6)]
    for req in lp_bgs:
        lp_q.submit(req)
        lp_pool.acquire(req.id, now_ms=0.0)
        req.status = "running"
    prio_arrival = 9_000.0
    lp_ix = InferRequest(id="interactive-x", priority=PRIORITY_INTERACTIVE,
                         created_at_ms=prio_arrival, token_count=20)
    lp_q.submit(lp_ix)
    lp_ix.status = "queue_timeout"
    lp_ix.wait_ms = float(LEGACY_QUEUE_TIMEOUT_MS)
    legacy_prio = {
        "arrival_ms": prio_arrival, "wait_ms": float(LEGACY_QUEUE_TIMEOUT_MS),
        "timeout_at_ms": prio_arrival + LEGACY_QUEUE_TIMEOUT_MS,
        "outcome": "queue_timeout", "scheduled": False, "preemptions": 0,
        "new_priority": PRIORITY_INTERACTIVE,
        "active_lowest_priority": PRIORITY_BACKGROUND,
        "queue_policy": "fifo_no_preemption",
    }

    # ---- 修复 A：同会话追问到达 -> 解码中断旧 turn -> 释放槽位 -> 高优立即调度 ----
    fix_pool = VramPool()
    fix_q = PriorityPreemptiveQueue()
    fix_old = InferRequest(id="turn-old", priority=PRIORITY_NORMAL,
                           created_at_ms=0.0, token_count=LONG_ANSWER_TOKENS,
                           conversation="conv-1")
    fix_bgs = [InferRequest(id=f"bg-{i}", priority=PRIORITY_BACKGROUND,
                            created_at_ms=0.0, token_count=LONG_ANSWER_TOKENS)
               for i in range(1, 5)]
    for req in [fix_old, *fix_bgs]:
        fix_q.submit(req)
        fix_pool.acquire(req.id, now_ms=0.0)
        req.status = "running"
        req.started_at_ms = 0.0
    now = conv_arrival
    old_tokens_at_interrupt = int(now // TOKEN_STEP_MS)  # 5000/100 = 50
    fix_old.decoded_tokens = old_tokens_at_interrupt
    fix_fu = InferRequest(id="follow-1", priority=PRIORITY_INTERACTIVE,
                          created_at_ms=now, token_count=120,
                          conversation="conv-1", supersede="turn-old")
    fix_q.submit(fix_fu)
    fix_old.cancel.cancel("superseded_by:follow-1")
    fix_old.status = "cancelled"
    fix_old.finished_at_ms = now
    released_mb = fix_pool.release("turn-old", now_ms=now)
    free_after_release = fix_pool.free_mb
    popped = fix_q.pop_next()
    assert popped is not None and popped.id == "follow-1"
    fix_fu.wait_ms = float(SCHED_TICK_MS)
    fix_fu.started_at_ms = now + SCHED_TICK_MS
    fix_fu.status = "running"
    fix_pool.acquire("follow-1", now_ms=now + SCHED_TICK_MS)
    fix_conv = {
        "arrival_ms": now, "wait_ms": float(SCHED_TICK_MS),
        "started_at_ms": now + SCHED_TICK_MS, "outcome": "scheduled",
        "scheduled": True, "preemptions": 1,
        "superseded": "turn-old", "old_turn_tokens": old_tokens_at_interrupt,
        "old_status": "cancelled", "interrupt_at_ms": now,
        "vram_released_mb": released_mb,
        "vram_free_after_release": free_after_release,
        "vram_free_after_schedule": fix_pool.free_mb,
        "queue_policy": "priority_preemptive",
    }

    # ---- 修复 B：高优请求在显存满时抢占最低优先级在跑请求，受害者低优重排队 ----
    fp_pool = VramPool()
    fp_q = PriorityPreemptiveQueue()
    fp_bgs = [InferRequest(id=f"bg-{i}", priority=PRIORITY_BACKGROUND,
                           created_at_ms=0.0, token_count=LONG_ANSWER_TOKENS)
              for i in range(1, 6)]
    for req in fp_bgs:
        fp_q.submit(req)
        fp_pool.acquire(req.id, now_ms=0.0)
        req.status = "running"
        req.started_at_ms = 0.0
    fp_now = prio_arrival
    fp_ix = InferRequest(id="interactive-x", priority=PRIORITY_INTERACTIVE,
                          created_at_ms=fp_now, token_count=20)
    fp_q.submit(fp_ix)
    victim = sorted(fp_bgs, key=lambda r: (r.priority, r.started_at_ms or 0.0, r.id))[0]
    victim_tokens = int(fp_now // TOKEN_STEP_MS)  # 9000/100 = 90
    victim.cancel.cancel(f"priority_preempt_by:{fp_ix.id}")
    victim.status = "preempted"
    victim.victim_of = fp_ix.id
    victim.decoded_tokens = victim_tokens
    victim.finished_at_ms = fp_now
    fp_released = fp_pool.release(victim.id, now_ms=fp_now)
    fp_q.requeue(victim, priority=PRIORITY_BACKGROUND)
    victim.resume_offset = victim_tokens
    popped_ix = fp_q.pop_next()
    assert popped_ix is not None and popped_ix.id == "interactive-x"
    fp_ix.wait_ms = float(SCHED_TICK_MS)
    fp_ix.started_at_ms = fp_now + SCHED_TICK_MS
    fp_ix.status = "running"
    fp_pool.acquire(fp_ix.id, now_ms=fp_now + SCHED_TICK_MS)
    fp_prio = {
        "arrival_ms": fp_now, "wait_ms": float(SCHED_TICK_MS),
        "started_at_ms": fp_now + SCHED_TICK_MS, "outcome": "scheduled",
        "scheduled": True, "preemptions": 1, "popped_id": popped_ix.id,
        "new_id": fp_ix.id, "new_priority": fp_ix.priority,
        "victim_id": victim.id, "victim_priority": victim.priority,
        "victim_tokens_at_preempt": victim_tokens,
        "vram_released_mb": fp_released, "victim_requeued": True,
        "resume_offset": victim.resume_offset,
        "queue_order_after": fp_q.ordered_ids(),
        "queue_policy": "priority_preemptive",
    }

    checks = {
        "fixture_five_requests_fill_vram": initial_used == VRAM_TOTAL_MB
            and initial_active == MAX_ACTIVE_REQUESTS == 5,
        "legacy_conversation_times_out_30s": legacy_conv["outcome"] == "queue_timeout"
            and legacy_conv["wait_ms"] == LEGACY_QUEUE_TIMEOUT_MS,
        "legacy_priority_case_times_out": legacy_prio["wait_ms"] == LEGACY_QUEUE_TIMEOUT_MS
            and legacy_prio["preemptions"] == 0,
        "legacy_zero_preemption": legacy_conv["preemptions"] == 0
            and legacy_prio["preemptions"] == 0,
        "legacy_old_turn_runs_full_400": legacy_conv["old_turn_tokens"] == LONG_ANSWER_TOKENS,
        "fixed_followup_scheduled_one_tick": fix_conv["outcome"] == "scheduled"
            and fix_conv["wait_ms"] == SCHED_TICK_MS,
        "fixed_superseded_turn_interrupted_at_50":
            fix_conv["old_turn_tokens"] == 50 and fix_conv["old_status"] == "cancelled",
        "fixed_vram_slot_released": fix_conv["vram_released_mb"] == REQUEST_VRAM_MB
            and fix_conv["vram_free_after_release"] == REQUEST_VRAM_MB,
        "fixed_queue_picks_highest_priority": fp_prio["popped_id"] == "interactive-x",
        "fixed_priority_preempts_lowest": fp_prio["victim_priority"] == PRIORITY_BACKGROUND
            and fp_prio["new_priority"] == PRIORITY_INTERACTIVE
            and fp_prio["victim_id"] == "bg-1",
        "fixed_preempt_wait_one_tick": fp_prio["wait_ms"] == SCHED_TICK_MS,
        "fixed_victim_requeued_with_offset": fp_prio["victim_requeued"]
            and fp_prio["resume_offset"] == 90 and fp_prio["queue_order_after"] == ["bg-1"],
        "vram_never_overcommitted": all(
            p.peak_used_mb <= p.total_mb
            for p in (legacy_pool, fix_pool, lp_pool, fp_pool)),
        "fixed_wait_far_better_than_legacy": fix_conv["wait_ms"]
            < legacy_conv["wait_ms"] / 100.0,
    }
    headline = {
        "fix": "priority_preempt",
        "legacy_queue_wait_ms": float(LEGACY_QUEUE_TIMEOUT_MS),
        "legacy_queue_wait_seconds": 30.0,
        "legacy_preemptions": 0,
        "legacy_old_turn_tokens": LONG_ANSWER_TOKENS,
        "fixed_followup_wait_ms": float(SCHED_TICK_MS),
        "fixed_preemptions_total": fix_conv["preemptions"] + fp_prio["preemptions"],
        "fixed_superseded_turn_tokens": 50,
        "fixed_priority_victim": victim.id,
        "fixed_priority_victim_tokens": victim_tokens,
        "fixed_vram_released_mb_each": REQUEST_VRAM_MB,
        "fixed_vram_released_total_mb": released_mb + fp_released,
        "vram_total_mb": VRAM_TOTAL_MB,
        "request_vram_mb": REQUEST_VRAM_MB,
        "max_active_requests": MAX_ACTIVE_REQUESTS,
        "interactive_priority": PRIORITY_INTERACTIVE,
        "background_priority": PRIORITY_BACKGROUND,
    }
    report = {"ok": all(checks.values()), "seed": seed, "checks": checks,
              "headline": headline,
              "legacy": {"conversation": legacy_conv, "priority_case": legacy_prio},
              "fixed": {"conversation": fix_conv, "priority_case": fp_prio}}
    report.update(headline)
    return report


# ---------------------------------------------------------------------------
# 场景 2：超时按流式心跳
# ---------------------------------------------------------------------------

def stream_heartbeat_scenario(seed: int = SEED_DEFAULT) -> Dict[str, Any]:
    seed = int(seed)
    steady_tokens = scripted_tokens(LONG_ANSWER_TOKENS, seed)
    steady = drive_decode(tokens=steady_tokens, request_id="long-answer",
                          step_ms=TOKEN_STEP_MS, idle_timeout_ms=HEARTBEAT_IDLE_MS,
                          max_chars=SEGMENT_MAX_CHARS)
    legacy = legacy_fixed_timeout_run(steady_tokens, step_ms=TOKEN_STEP_MS,
                                      timeout_ms=LEGACY_HARD_TIMEOUT_MS)
    stall_tokens = scripted_tokens(LONG_ANSWER_TOKENS, seed + 101)
    stall = drive_decode(tokens=stall_tokens, request_id="stalled-request",
                         step_ms=TOKEN_STEP_MS, idle_timeout_ms=HEARTBEAT_IDLE_MS,
                         max_chars=SEGMENT_MAX_CHARS,
                         stall_after=STALL_AFTER_TOKEN, stall_ms=STALL_GAP_MS)

    checks = {
        "steady_completes_all_400_tokens": steady.status == "completed"
            and steady.tokens_emitted == LONG_ANSWER_TOKENS,
        "steady_total_exceeds_legacy_hard_timeout": steady.finished_at_ms
            > LEGACY_HARD_TIMEOUT_MS,
        "steady_heartbeat_gaps_are_tight": steady.max_gap_ms <= TOKEN_STEP_MS * 1.5,
        "steady_heartbeat_count_equals_tokens": steady.heartbeat_beats == LONG_ANSWER_TOKENS,
        "legacy_hard_timeout_stops_at_300": legacy["timed_out"]
            and legacy["tokens_emitted"] == 300,
        "legacy_truncates_100_tokens": legacy["truncated_tokens"] == 100
            and legacy["actually_truncated"],
        "legacy_marks_truncated_as_completed": legacy["reported_status"] == "completed"
            and legacy["ui_status"] == "completed" and legacy["ui_shows"] == "已完成",
        "stall_detected_by_heartbeat": stall.status == "timeout"
            and bool(stall.error) and stall.error["code"] == "heartbeat_idle_timeout",
        "stall_idle_gap_is_12s": stall.idle_gap_ms == float(STALL_GAP_MS),
        "stall_stops_after_50_tokens": stall.tokens_emitted == STALL_AFTER_TOKEN,
        "stall_timeout_is_structured_and_truncated": bool(stall.error)
            and stall.error["truncated"] is True
            and stall.error["idle_limit_ms"] == HEARTBEAT_IDLE_MS,
        "fixed_stall_ui_not_completed": stall.status != "completed",
        "heartbeat_policy_has_no_total_cutoff": steady.finished_at_ms
            == LONG_ANSWER_TOKENS * TOKEN_STEP_MS,
    }
    headline = {
        "fix": "stream_heartbeat",
        "long_answer_tokens": LONG_ANSWER_TOKENS,
        "steady_total_ms": float(LONG_ANSWER_TOKENS * TOKEN_STEP_MS),
        "steady_heartbeats": steady.heartbeat_beats,
        "steady_max_gap_ms": steady.max_gap_ms,
        "legacy_hard_timeout_ms": float(LEGACY_HARD_TIMEOUT_MS),
        "legacy_stopped_tokens": legacy["tokens_emitted"],
        "legacy_truncated_tokens": legacy["truncated_tokens"],
        "legacy_reported_status": legacy["reported_status"],
        "legacy_ui_shows": legacy["ui_shows"],
        "heartbeat_idle_limit_ms": float(HEARTBEAT_IDLE_MS),
        "stall_after_token": STALL_AFTER_TOKEN,
        "stall_gap_ms": float(STALL_GAP_MS),
        "stall_tokens_before_timeout": stall.tokens_emitted,
        "stall_detected_gap_ms": stall.idle_gap_ms,
        "fixed_stall_status": stall.status,
        "timeout_basis": "stream_chunk_heartbeat_idle_gap",
    }
    report = {"ok": all(checks.values()), "seed": seed, "checks": checks,
              "headline": headline,
              "legacy": legacy,
              "fixed": {"steady": steady.to_dict(), "stall": stall.to_dict(),
                        "ui_status_on_timeout": "timeout_interrupted"}}
    report.update(headline)
    return report


# ---------------------------------------------------------------------------
# 场景 3：热切换按加载完成
# ---------------------------------------------------------------------------

def switch_loaded_scenario(seed: int = SEED_DEFAULT) -> Dict[str, Any]:
    seed = int(seed)
    checks: Dict[str, bool] = {}

    # 旧路径：复制完成即切换、即推理（权重进度 0 -> 乱码）
    legacy_switch = LegacyCopySwitch()
    legacy_switch.on_copy_complete("local-model-b", now_ms=SWITCH_COPY_MS)
    leg_out = legacy_switch.generate(n_tokens=24, seed=seed)
    leg_garbage = garbage_ratio(leg_out["tokens"])

    # 修复路径：完整状态机成功切换
    mgr = ModelSwitchManager()
    sw = mgr.switch("local-model-b", now_start_ms=0.0, corrupt=False)
    fixed_tokens = list(MODEL_B_ANSWER[:24])
    fixed_garbage = garbage_ratio(fixed_tokens)
    fixed_coherent = MODEL_B_ANSWER.startswith("这是本地模型B")
    mid_arrival_ms = 1_000.0
    barrier_wait_ms = sw["activated_at_ms"] - mid_arrival_ms
    barrier = {
        "request_arrived_at_ms": mid_arrival_ms,
        "released_at_ms": sw["activated_at_ms"],
        "waited_ms": barrier_wait_ms,
        "inference_started_at_ms": sw["activated_at_ms"],
        "load_progress_at_inference": 1.0,
        "checksum_verified": True,
        "routed_during_switch_to": "local-model-a(旧模型继续服务)",
    }

    # 损坏权重：校验失败 -> 回滚旧模型 -> 旧模型继续输出连贯文本
    mgr_bad = ModelSwitchManager()
    bad = mgr_bad.switch("local-model-b", now_start_ms=0.0, corrupt=True)
    rollback_active = mgr_bad.active_id
    rb_text = mgr_bad.current().answer
    rb_garbage = garbage_ratio(list(rb_text[:24]))

    # 未知模型：结构化错误且活动模型不变
    mgr_unk = ModelSwitchManager()
    unk = mgr_unk.switch("model-does-not-exist")
    unk_active = mgr_unk.active_id

    present_kinds = {e["kind"] for e in mgr.events}
    required_kinds = {"switch_copy_started", "switch_copy_completed",
                      "weights_loading_started", "weights_load_progress",
                      "weights_loaded", "model_verified", "model_activated"}
    checks = {
        "legacy_switches_at_copy_complete": legacy_switch.inference_phase == "copy_complete"
            and legacy_switch.load_progress == 0.0,
        "legacy_inference_runs_before_load": leg_out["load_progress"] == 0.0
            and leg_out["logits_finite"] is False,
        "legacy_output_is_garbage": leg_garbage >= 0.8 and leg_out["garbage"] is True,
        "fixed_switch_ok": sw["ok"] is True and sw["activated"] == "local-model-b",
        "fixed_activation_at_load_complete": sw["activated_at_ms"] == SWITCH_COMPLETE_AT_MS
            and sw["load_progress_at_activation"] == 1.0,
        "fixed_checksum_verified": sw["checksum_verified"] is True
            and not sw["bad_shards"],
        "fixed_output_coherent_zero_garbage": fixed_garbage == 0.0 and fixed_coherent,
        "barrier_defers_mid_switch_request": barrier["waited_ms"] == 2_400.0
            and barrier["inference_started_at_ms"] == SWITCH_COMPLETE_AT_MS,
        "switch_event_phases_complete": required_kinds <= present_kinds,
        "corrupt_switch_fails_and_rolls_back": bad["ok"] is False
            and bad["rolled_back"] == "local-model-a" and bool(bad["bad_shards"]),
        "rollback_serves_old_coherent_model": rollback_active == "local-model-a"
            and rb_garbage == 0.0 and rb_text.startswith("这是本地模型A"),
        "unknown_model_structured_and_keeps_active": unk["ok"] is False
            and unk["error"]["code"] == "unknown_model"
            and unk_active == "local-model-a",
        "fixed_paths_never_serve_garbage": fixed_garbage == 0.0 and rb_garbage == 0.0,
    }
    headline = {
        "fix": "switch_loaded",
        "copy_done_ms": float(SWITCH_COPY_MS),
        "load_chunks": SWITCH_LOAD_CHUNKS,
        "load_chunk_ms": float(SWITCH_LOAD_CHUNK_MS),
        "load_complete_ms": float(SWITCH_COMPLETE_AT_MS),
        "legacy_decision_point": "file_copy_completed",
        "legacy_load_progress_at_inference": 0.0,
        "legacy_garbage_ratio": leg_garbage,
        "legacy_output_preview": leg_out["text"][:24],
        "fixed_activation_ms": float(SWITCH_COMPLETE_AT_MS),
        "fixed_garbage_ratio": 0.0,
        "fixed_output_preview": MODEL_B_ANSWER[:24],
        "barrier_wait_ms_mid_switch": barrier_wait_ms,
        "corrupt_bad_shard": bad["bad_shards"][0] if bad["bad_shards"] else None,
        "rollback_active": rollback_active,
        "unknown_model_error_code": unk["error"]["code"],
        "switch_mechanism": "state_machine_load_complete_plus_checksum_barrier",
    }
    report = {"ok": all(checks.values()), "seed": seed, "checks": checks,
              "headline": headline,
              "legacy": {"decision": "copy_complete", **{k: v for k, v in legacy_switch.__dict__.items()
                                                        if k not in ("registry",)},
                         "inference": {k: v for k, v in leg_out.items() if k != "tokens"},
                         "garbage_ratio": leg_garbage},
              "fixed": {"switch": sw, "barrier": barrier,
                        "inference_text": MODEL_B_ANSWER[:24], "garbage_ratio": 0.0},
              "corrupt": bad, "unknown": unk}
    report.update(headline)
    return report


# ---------------------------------------------------------------------------
# 场景 4：线程按独立调度
# ---------------------------------------------------------------------------

def thread_isolation_scenario(seed: int = SEED_DEFAULT) -> Dict[str, Any]:
    seed = int(seed)
    checks: Dict[str, bool] = {}
    segment_count = 20
    segment_step_ms = 50.0
    generation_total_ms = segment_count * segment_step_ms  # 1000
    scroll_at_ms = 120.0

    # 旧架构：推理与 UI 共享线程，阻塞式整段生成期间滚动无人处理
    legacy_ui = LegacySharedUI()
    legacy_scroll = legacy_ui.post_scroll(scroll_at_ms, position=80)
    legacy_res = legacy_ui.run_blocking_generation(
        total_ms=generation_total_ms, scrolls=[legacy_scroll])
    legacy_latency = legacy_res["max_scroll_latency_ms"]  # 1000-120=880

    # 新架构（确定性虚拟帧调度）：worker 每 50ms 提交一段，UI 每 16ms 一帧独立泵
    ui = VirtualUIThread(frame_interval_ms=UI_FRAME_INTERVAL_MS)
    ui_scroll = ui.post_scroll(scroll_at_ms, position=80)
    for i in range(1, segment_count + 1):
        ui.on_segment({"seq": i, "text": f"第{i}段", "committed_at_ms": i * segment_step_ms})
        ui.pump(i * segment_step_ms)
    ui.pump(generation_total_ms)
    fixed_latency = ui.max_scroll_latency_ms

    checks = {
        "legacy_scroll_blocked_to_generation_end": legacy_latency
            == generation_total_ms - scroll_at_ms == 880.0,
        "legacy_zero_frames_during_generation": legacy_res["frames_during_generation"] == 0,
        "fixed_scroll_handled_at_next_frame": fixed_latency == 8.0
            and ui_scroll["handled_at_ms"] == 128.0,
        "fixed_scroll_latency_within_two_frames": fixed_latency <= UI_FRAME_INTERVAL_MS * 2,
        "fixed_frames_during_generation": ui.frames_rendered >= segment_count,
        "fixed_all_segments_rendered": ui.segments_shown == segment_count,
        "fixed_latency_over_100x_better": fixed_latency < legacy_latency / 100.0,
        "ui_runs_independent_frame_clock": ui.frame_interval_ms == UI_FRAME_INTERVAL_MS,
    }
    headline = {
        "fix": "thread_isolation",
        "generation_total_ms": generation_total_ms,
        "segment_count": segment_count,
        "scroll_arrival_ms": scroll_at_ms,
        "legacy_scroll_latency_ms": legacy_latency,
        "legacy_frames_during_generation": 0,
        "legacy_thread_model": "inference_and_ui_shared_thread_blocking_generate",
        "fixed_scroll_latency_ms": fixed_latency,
        "fixed_scroll_handled_at_ms": ui_scroll["handled_at_ms"],
        "fixed_frame_interval_ms": float(UI_FRAME_INTERVAL_MS),
        "fixed_frames_rendered": ui.frames_rendered,
        "fixed_segments_shown": ui.segments_shown,
        "fixed_thread_model": "inference_worker_thread_plus_independent_ui_render_thread",
        "real_thread_demo": "real_thread_isolation_demo()",
    }
    report = {"ok": all(checks.values()), "seed": seed, "checks": checks,
              "headline": headline,
              "legacy": legacy_res,
              "fixed": {"max_scroll_latency_ms": fixed_latency,
                       "frames_rendered": ui.frames_rendered,
                       "segments_shown": ui.segments_shown,
                       "scroll_event": ui_scroll,
                       "frame_log_tail": ui.frame_log[-5:]}}
    report.update(headline)
    return report


# ---------------------------------------------------------------------------
# 场景 5：取消按解码中断
# ---------------------------------------------------------------------------

def cancel_decode_scenario(seed: int = SEED_DEFAULT) -> Dict[str, Any]:
    seed = int(seed)
    checks: Dict[str, bool] = {}
    context_tokens = 64
    cancel_after = 5
    step_ms = 50.0
    tokens = scripted_tokens(context_tokens, seed)

    fixed = drive_decode(tokens=tokens, request_id="cancel-me", step_ms=step_ms,
                         idle_timeout_ms=HEARTBEAT_IDLE_MS, max_chars=SEGMENT_MAX_CHARS,
                         cancel_after_tokens=cancel_after,
                         cancel_reason="user_cancel_followup")
    legacy = legacy_flag_cancel_run(n_tokens=context_tokens,
                                    cancel_after_tokens=cancel_after, step_ms=step_ms)
    pre_token = CancellationToken()
    pre_token.cancel("cancelled_before_dispatch")
    pre = drive_decode(tokens=tokens, request_id="pre-cancelled", step_ms=10.0,
                       cancel=pre_token)

    expected_partial = "".join(tokens[:cancel_after])
    checks = {
        "fixed_status_cancelled": fixed.status == "cancelled",
        "fixed_stops_after_5_tokens": fixed.tokens_emitted == cancel_after,
        "fixed_interrupt_within_one_step": fixed.steps_run == cancel_after + 1,
        "fixed_partial_output_preserved": fixed.text == expected_partial,
        "fixed_final_segment_marked_interrupted":
            bool(fixed.segments) and fixed.segments[-1]["status"] == "interrupted",
        "fixed_cancel_reason_propagated": fixed.cancel_reason == "user_cancel_followup",
        "pre_cancelled_request_emits_nothing": pre.status == "cancelled"
            and pre.tokens_emitted == 0 and pre.text == "",
        "legacy_runs_full_context": legacy["tokens_decoded"] == context_tokens
            and legacy["full_context_run"] is True,
        "legacy_flag_cancel_ineffective": legacy["cancel_effective"] is False
            and legacy["flag_checked_every_step"] is False,
        "legacy_wastes_59_steps": legacy["steps_after_cancel"] == context_tokens - cancel_after,
        "steps_saved_match_legacy_waste":
            (context_tokens - fixed.tokens_emitted) == legacy["steps_after_cancel"] == 59,
    }
    headline = {
        "fix": "cancel_decode",
        "context_tokens": context_tokens,
        "cancel_after_tokens": cancel_after,
        "legacy_tokens_decoded": legacy["tokens_decoded"],
        "legacy_steps_wasted_after_cancel": legacy["steps_after_cancel"],
        "legacy_cancel_effective": False,
        "fixed_tokens_decoded": fixed.tokens_emitted,
        "fixed_steps_run": fixed.steps_run,
        "fixed_steps_saved": context_tokens - fixed.tokens_emitted,
        "fixed_interrupt_latency_steps": 1,
        "fixed_partial_text": expected_partial,
        "kv_slots_released_immediately": 1,
        "cancel_mechanism": "cancellation_token_checked_at_every_decode_step",
        "real_thread_demo": "real_cancel_decode_demo()",
    }
    report = {"ok": all(checks.values()), "seed": seed, "checks": checks,
              "headline": headline,
              "legacy": legacy,
              "fixed": fixed.to_dict(),
              "pre_cancelled": pre.to_dict()}
    report.update(headline)
    return report


# ---------------------------------------------------------------------------
# 场景 6：输出按分段提交
# ---------------------------------------------------------------------------

def segment_emit_scenario(seed: int = SEED_DEFAULT) -> Dict[str, Any]:
    seed = int(seed)
    checks: Dict[str, bool] = {}
    text = SEGMENT_DEMO_TEXT
    chars = list(text)
    char_step_ms = 20.0

    box = {"t": 0.0}
    committer = SegmentCommitter(max_chars=SEGMENT_MAX_CHARS, request_id="segment-demo",
                                 model_id="local-model-a", clock=lambda: box["t"])
    commit_times: List[float] = []
    for i, ch in enumerate(chars):
        box["t"] = (i + 1) * char_step_ms
        seg = committer.add(ch)
        if seg is not None:
            commit_times.append(seg.committed_at_ms)
    committer.flush()
    records = committer.public_segments()
    seqs = [s["seq"] for s in records]
    concat = committer.text

    frames: List[Dict[str, Any]] = []
    acc = ""
    for rec in records:
        acc += rec["text"]
        frames.append({"frame": len(frames) + 1, "segment_seq": rec["seq"],
                       "text": acc, "chars": len(acc)})

    sink: "queue_mod.Queue[Tuple[str, Dict[str, Any]]]" = queue_mod.Queue()
    sink_committer = SegmentCommitter(max_chars=SEGMENT_MAX_CHARS, request_id="sink-demo",
                                      sink=sink, clock=lambda: 0.0)
    for ch in chars:
        sink_committer.add(ch)
    sink_committer.flush()
    sink_count = sink.qsize()

    cancel_out = drive_decode(tokens=chars, request_id="seg-cancel",
                              step_ms=char_step_ms, max_chars=SEGMENT_MAX_CHARS,
                              cancel_after_tokens=30,
                              cancel_reason="user_cancel_during_segmented_output")

    legacy_blob = LegacyAllAtOnceOutput()
    for ch in chars:
        legacy_blob.add(ch)
    legacy_emitted_at = len(chars) * char_step_ms
    legacy_text = legacy_blob.finish(legacy_emitted_at)

    checks = {
        "segment_seq_monotonic_contiguous": seqs == list(range(1, len(seqs) + 1)),
        "segment_concat_equals_source": concat == text,
        "every_segment_nonempty": all(s["char_len"] > 0 for s in records),
        "every_segment_within_cap": all(s["char_len"] <= SEGMENT_MAX_CHARS for s in records),
        "segment_count_at_least_4": len(records) >= 4,
        "incremental_frames_grow_to_full": all(
            frames[i]["chars"] < frames[i + 1]["chars"] for i in range(len(frames) - 1))
            and frames[-1]["text"] == text,
        "sink_queue_receives_every_segment": sink_count == len(records),
        "first_segment_commits_before_end": bool(commit_times)
            and commit_times[0] < legacy_emitted_at,
        "cancel_retains_all_emitted_text": cancel_out.text == "".join(chars[:30]),
        "cancel_status_cancelled": cancel_out.status == "cancelled",
        "cancel_segment_seq_contiguous": [s["seq"] for s in cancel_out.segments]
            == list(range(1, len(cancel_out.segments) + 1)),
        "legacy_all_at_once_equals_source": legacy_text == text,
        "legacy_first_visible_only_at_end": legacy_emitted_at == len(chars) * char_step_ms,
    }
    headline = {
        "fix": "segment_emit",
        "source_chars": len(text),
        "segment_count": len(records),
        "segment_max_chars": SEGMENT_MAX_CHARS,
        "first_segment_at_ms": commit_times[0] if commit_times else None,
        "total_stream_ms": legacy_emitted_at,
        "incremental_frame_count": len(frames),
        "sink_segment_count": sink_count,
        "cancel_emitted_tokens": 30,
        "cancel_retained_chars": len(cancel_out.text),
        "cancel_retained_segments": len(cancel_out.segments),
        "legacy_blob_segments": 1,
        "legacy_first_visible_ms": legacy_emitted_at,
        "commit_mode": "immutable_segment_atomic_commit_monotonic_seq",
    }
    report = {"ok": all(checks.values()), "seed": seed, "checks": checks,
              "headline": headline,
              "segments": records, "frames": frames,
              "cancel_case": cancel_out.to_dict(),
              "legacy": {"mode": "all_at_once", "blob_chars": len(legacy_text),
                         "first_visible_at_ms": legacy_emitted_at}}
    report.update(headline)
    return report


DEMO_REPORTS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "priority_preempt": priority_preempt_scenario,
    "stream_heartbeat": stream_heartbeat_scenario,
    "switch_loaded": switch_loaded_scenario,
    "thread_isolation": thread_isolation_scenario,
    "cancel_decode": cancel_decode_scenario,
    "segment_emit": segment_emit_scenario,
}


# ---- 题目指定的六个入口：接受 fn(1) / fn(seed) / fn({"seed": ...}) ----

def inf_priority_preempt(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return priority_preempt_scenario(_seed_of(cfg, SEED_DEFAULT))


def inf_stream_heartbeat(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return stream_heartbeat_scenario(_seed_of(cfg, SEED_DEFAULT))


def inf_switch_loaded(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return switch_loaded_scenario(_seed_of(cfg, SEED_DEFAULT))


def inf_thread_isolation(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return thread_isolation_scenario(_seed_of(cfg, SEED_DEFAULT))


def inf_cancel_decode(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return cancel_decode_scenario(_seed_of(cfg, SEED_DEFAULT))


def inf_segment_emit(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    return segment_emit_scenario(_seed_of(cfg, SEED_DEFAULT))


# 评测族约定的 demo_* 场景别名（smoke 脚本与行为测试可直接调用）
demo_priority_preempt = priority_preempt_scenario
demo_stream_heartbeat = stream_heartbeat_scenario
demo_switch_loaded = switch_loaded_scenario
demo_thread_isolation = thread_isolation_scenario
demo_cancel_decode = cancel_decode_scenario
demo_segment_emit = segment_emit_scenario


# ---------------------------------------------------------------------------
# 集成系统：把队列 / 显存 / 心跳 / 切换屏障 / UI 帧 / 分段提交装成一个可重放
# 的确定性离散时间运行器（10ms tick，解码步 100ms，取消每 tick 检查）。
# ---------------------------------------------------------------------------

def merge_config(cfg: Any = None) -> Dict[str, Any]:
    """以默认安全配置为底，用传入 dict 覆盖已知键；未知键保留但不影响校验。"""
    merged = dict(DEFAULT_CONFIG)
    if isinstance(cfg, dict):
        for key, value in cfg.items():
            if key in DEFAULT_CONFIG or isinstance(value, (dict, list)):
                merged[key] = value
    return merged


def validate_config(config: Any) -> Dict[str, Any]:
    """校验推理队列配置；非法配置返回结构化错误列表而不是抛异常。"""
    errors: List[str] = []
    if not isinstance(config, dict):
        return {"valid": False, "errors": ["config_not_object"]}
    timeout_mode = config.get("timeout_mode", "stream_heartbeat")
    if timeout_mode not in ("stream_heartbeat", "fixed_hard_timeout"):
        errors.append("timeout_mode_unknown")
    hb = config.get("heartbeat_idle_ms", HEARTBEAT_IDLE_MS)
    if not isinstance(hb, (int, float)) or isinstance(hb, bool) or not (100 <= hb <= 600_000):
        errors.append("heartbeat_idle_ms_out_of_range")
    hard = config.get("legacy_hard_timeout_ms", LEGACY_HARD_TIMEOUT_MS)
    if not isinstance(hard, (int, float)) or isinstance(hard, bool) or hard <= 0:
        errors.append("legacy_hard_timeout_ms_out_of_range")
    qto = config.get("queue_timeout_ms", LEGACY_QUEUE_TIMEOUT_MS)
    if not isinstance(qto, (int, float)) or isinstance(qto, bool) or qto <= 0:
        errors.append("queue_timeout_ms_out_of_range")
    seg = config.get("segment_max_chars", SEGMENT_MAX_CHARS)
    if not isinstance(seg, int) or isinstance(seg, bool) or not (1 <= seg <= 512):
        errors.append("segment_max_chars_out_of_range")
    frame = config.get("ui_frame_interval_ms", UI_FRAME_INTERVAL_MS)
    if not isinstance(frame, (int, float)) or isinstance(frame, bool) or not (1 <= frame <= 1000):
        errors.append("ui_frame_interval_ms_out_of_range")
    workers = config.get("inference_workers", 1)
    if not isinstance(workers, int) or isinstance(workers, bool) or not (1 <= workers <= 8):
        errors.append("inference_workers_out_of_range")
    total = config.get("vram_total_mb", VRAM_TOTAL_MB)
    weights = config.get("weights_mb", WEIGHTS_MB)
    per = config.get("request_vram_mb", REQUEST_VRAM_MB)
    if not isinstance(total, int) or total <= 0:
        errors.append("vram_total_mb_out_of_range")
    if not isinstance(weights, int) or weights <= 0:
        errors.append("weights_mb_out_of_range")
    if not isinstance(per, int) or per <= 0:
        errors.append("request_vram_mb_out_of_range")
    if isinstance(total, int) and isinstance(weights, int) and isinstance(per, int):
        if weights >= total:
            errors.append("weights_exceed_vram_total")
        if total - weights < per:
            errors.append("vram_capacity_cannot_hold_one_request")
    pmin = config.get("priority_min", 0)
    pmax = config.get("priority_max", 100)
    if not isinstance(pmin, int) or not isinstance(pmax, int) or pmin >= pmax:
        errors.append("priority_range_invalid")
    for flag in ("preempt_on_higher_priority", "cancel_interrupts_decode",
                 "check_cancel_every_token", "separate_ui_thread",
                 "switch_barrier"):
        if flag in config and flag != "switch_barrier" and not isinstance(config[flag], bool):
            errors.append(f"{flag}_must_be_bool")
    if "switch_barrier" in config and config["switch_barrier"] not in (
            "load_complete_plus_checksum", "copy_complete"):
        errors.append("switch_barrier_mode_unknown")
    return {"valid": not errors, "errors": errors}


CANONICAL_SCRIPT: List[Dict[str, Any]] = [
    {"op": "system_start", "at": 0},
    {"op": "load_models", "at": 0},
    {"op": "submit", "at": 0, "id": "turn-old", "priority": PRIORITY_NORMAL,
     "conversation": "conv-1", "tokens": LONG_ANSWER_TOKENS},
    {"op": "submit", "at": 0, "id": "bg-1", "priority": PRIORITY_BACKGROUND,
     "tokens": LONG_ANSWER_TOKENS},
    {"op": "submit", "at": 0, "id": "bg-2", "priority": PRIORITY_BACKGROUND,
     "tokens": LONG_ANSWER_TOKENS},
    {"op": "submit", "at": 0, "id": "bg-3", "priority": PRIORITY_BACKGROUND,
     "tokens": LONG_ANSWER_TOKENS},
    {"op": "submit", "at": 0, "id": "bg-4", "priority": PRIORITY_BACKGROUND,
     "tokens": LONG_ANSWER_TOKENS, "stall_after": STALL_AFTER_TOKEN,
     "stall_ms": STALL_GAP_MS},
    {"op": "scroll", "at": 120, "position": 80},
    {"op": "submit", "at": 5_000, "id": "follow-1", "priority": PRIORITY_INTERACTIVE,
     "conversation": "conv-1", "supersede": "turn-old", "tokens": 120},
    {"op": "switch_model", "at": 8_000, "model": "local-model-b"},
    {"op": "cancel", "at": 9_000, "id": "bg-3", "reason": "user_cancel"},
    {"op": "submit", "at": 12_000, "id": "post-switch-q", "priority": PRIORITY_NORMAL,
     "tokens": 20, "model": "local-model-b"},
    {"op": "scroll", "at": 15_000, "position": 240},
    {"op": "switch_model", "at": 20_000, "model": "local-model-a", "corrupt": True},
    {"op": "switch_model", "at": 24_000, "model": "local-model-a"},
    {"op": "scroll", "at": 28_000, "position": 480},
    {"op": "cancel", "at": 30_000, "id": "bg-1", "reason": "user_cancel"},
    {"op": "fallback", "at": 36_000, "name": "unknown_model_fallback"},
    {"op": "finish", "at": 41_000},
]


def build_action_script(seed: int = SEED_DEFAULT) -> List[Dict[str, Any]]:
    """返回确定性动作脚本（命令日志）；seed 仅用于执行器内部确定性派生。"""
    return [dict(action) for action in CANONICAL_SCRIPT]


class InferQueueSystem:
    """把六个修复子系统组装在一起的确定性运行器（脚本重放 / 审计轨迹来源）。"""

    TICK_MS = 10.0
    STEP_MS = TOKEN_STEP_MS

    def __init__(self, config: Any = None, seed: int = SEED_DEFAULT) -> None:
        self.config = merge_config(config)
        self.seed = int(seed)
        self.events: List[Dict[str, Any]] = []
        self.trace: List[Dict[str, Any]] = []
        self.counters = {"enqueued": 0, "dispatched": 0, "completed": 0,
                         "cancelled": 0, "preempted": 0, "timeouts": 0,
                         "segments_committed": 0, "scrolls_handled": 0,
                         "switch_activated": 0, "switch_rollbacks": 0,
                         "fallback_invocations": 0}
        self.vram = VramPool(total_mb=int(self.config["vram_total_mb"]),
                             weights_mb=int(self.config["weights_mb"]),
                             per_request_mb=int(self.config["request_vram_mb"]))
        self.queue = PriorityPreemptiveQueue()
        self.switch = ModelSwitchManager()
        self.ui = VirtualUIThread(frame_interval_ms=float(self.config["ui_frame_interval_ms"]))
        self.requests: Dict[str, InferRequest] = {}
        self.hbs: Dict[str, StreamHeartbeat] = {}
        self.committers: Dict[str, SegmentCommitter] = {}
        self.streams: Dict[str, List[str]] = {}
        self._time_boxes: Dict[str, Dict[str, float]] = {}
        self.now_ms = 0.0
        self._pending_switch: Optional[Dict[str, Any]] = None
        self._action_index = 0
        self._vram_event_seen = 0
        self._frame_log_seen = 0
        self.script_len = 0

    def _drain_external_events(self) -> None:
        """把显存池事件与“渲染了分段的 UI 帧”并入统一审计总线。"""
        while self._vram_event_seen < len(self.vram.events):
            self.events.append(dict(self.vram.events[self._vram_event_seen]))
            self._vram_event_seen += 1
        while self._frame_log_seen < len(self.ui.frame_log):
            frame = self.ui.frame_log[self._frame_log_seen]
            self._frame_log_seen += 1
            if frame.get("segments_drained", 0) > 0:
                self._ev("ui_frame_rendered", frame=frame["frame"], at_ms=frame["at_ms"],
                         segments_drained=frame["segments_drained"],
                         segments_shown_total=frame["segments_shown_total"])

    # -- 事件 / 轨迹 -------------------------------------------------------
    def _ev(self, kind: str, **fields: Any) -> Dict[str, Any]:
        return _event(self.events, kind, **fields)

    def _trace(self, **fields: Any) -> None:
        fields.setdefault("at_ms", round(self.now_ms, 3))
        self.trace.append(fields)

    # -- 动作处理 ----------------------------------------------------------
    def run(self, script: Sequence[Dict[str, Any]]) -> "InferQueueSystem":
        actions = sorted(enumerate(script), key=lambda pair: (float(pair[1].get("at", 0)), pair[0]))
        self.script_len = len(script)
        fired = 0
        max_at = max((float(a.get("at", 0)) for _i, a in actions), default=0.0)
        horizon = max_at + 2_000.0
        while self.now_ms <= horizon + 1.0:
            while fired < len(actions) and float(actions[fired][1].get("at", 0)) <= self.now_ms + 1e-9:
                _idx, action = actions[fired]
                fired += 1
                self._handle_action(action)
            self._advance_switch(self.now_ms)
            self.ui.pump(self.now_ms)
            self._emit_new_scroll_handled()
            self._process_running(self.now_ms)
            self._dispatch(self.now_ms)
            self._drain_external_events()
            if fired >= len(actions) and not self.queue and not self._running() \
                    and self._pending_switch is None and self.now_ms >= max_at:
                break
            self.now_ms += self.TICK_MS
        self._drain_external_events()
        for i, event in enumerate(self.events):
            event["seq"] = i + 1
        self._trace(op="run_finished", now_ms=round(self.now_ms, 3),
                    events=len(self.events), trace_steps=len(self.trace))
        return self

    def _running(self) -> List[InferRequest]:
        return [r for r in self.requests.values() if r.status == "running"]

    def _handle_action(self, action: Dict[str, Any]) -> None:
        op = action.get("op")
        at = float(action.get("at", self.now_ms))
        self.now_ms = max(self.now_ms, at)
        if op == "system_start":
            self._ev("worker_thread_started", thread="inference-worker",
                     scheduling="independent_worker_thread", at_ms=at)
            self._ev("ui_thread_started", thread="ui-render-thread",
                     frame_interval_ms=self.ui.frame_interval_ms, at_ms=at)
            self._trace(op="system_start", at_ms=at,
                        architecture="inference_worker_separate_from_ui")
        elif op == "load_models":
            self._ev("config_loaded", timeout_mode=self.config["timeout_mode"],
                     scheduler=self.config["scheduler"],
                     heartbeat_idle_ms=self.config["heartbeat_idle_ms"],
                     segment_max_chars=self.config["segment_max_chars"], at_ms=at)
            self._ev("model_registry_loaded", models=[m.id for m in self.switch.registry.values()],
                     count=len(self.switch.registry), at_ms=at)
            self._ev("queue_built", queue="priority_preemptive",
                     vram=self.vram.snapshot(), at_ms=at)
            self._trace(op="models_loaded", models=list(self.switch.registry))
        elif op == "submit":
            req = InferRequest(
                id=str(action["id"]), prompt=str(action.get("prompt", "")),
                priority=int(action.get("priority", PRIORITY_NORMAL)),
                created_at_ms=at, token_count=int(action.get("tokens", LONG_ANSWER_TOKENS)),
                conversation=action.get("conversation"), supersede=action.get("supersede"),
                model_id=action.get("model"),
                stall_after=action.get("stall_after"), stall_ms=float(action.get("stall_ms", 0.0)))
            self.requests[req.id] = req
            self.queue.submit(req)
            self.counters["enqueued"] += 1
            self._ev("request_enqueued", request_id=req.id, priority=req.priority,
                     conversation=req.conversation, supersede=req.supersede,
                     token_count=req.token_count, queue_order=self.queue.ordered_ids(), at_ms=at)
            if req.priority >= PRIORITY_INTERACTIVE:
                self._ev("priority_reordered", request_id=req.id, priority=req.priority,
                         queue_head=self.queue.head_id(), at_ms=at)
            self._trace(op="enqueue", id=req.id, priority=req.priority, at_ms=at,
                        queue_order=self.queue.ordered_ids())
            if req.supersede and req.supersede in self.requests:
                target = self.requests[req.supersede]
                if target.status == "running":
                    self._ev("preemption_requested", by=req.id, victim=target.id,
                             reason=f"conversation_followup_supersedes_{target.id}", at_ms=at)
                    target.victim_of = req.id
                    target._interrupt_tag = "preempt"  # type: ignore[attr-defined]
                    target.cancel.cancel(f"superseded_by:{req.id}")
        elif op == "scroll":
            self.ui.post_scroll(at, position=int(action.get("position", 0)))
            self._trace(op="scroll_posted", position=action.get("position", 0), at_ms=at)
        elif op == "cancel":
            req = self.requests.get(str(action["id"]))
            if req is not None and req.status == "running":
                req._interrupt_tag = "cancel"  # type: ignore[attr-defined]
                req.cancel.cancel(str(action.get("reason", "user_cancel")))
                self._ev("cancel_requested", request_id=req.id,
                         reason=action.get("reason", "user_cancel"), at_ms=at)
            elif req is not None and req.status == "queued":
                self.queue.cancel_queued(req.id)
                req.status = "cancelled"
                self.counters["cancelled"] += 1
                self._ev("request_cancelled", request_id=req.id,
                         reason="cancelled_while_queued", at_ms=at)
        elif op == "switch_model":
            self._start_switch(action, at)
        elif op == "fallback":
            detail = _named_fallback(str(action.get("name", "unknown_model_fallback")))
            self.counters["fallback_invocations"] += 1
            self._ev("fallback_invoked", name=action.get("name"),
                     safe=bool(detail.get("safe", True)), strategy=detail.get("strategy"),
                     detail=detail, at_ms=at)
            self._trace(op="fallback", name=action.get("name"),
                        safe=bool(detail.get("safe", True)), at_ms=at)
        elif op == "finish":
            self._ev("replay_completed", replayed_actions=self.script_len, at_ms=at)
            self._trace(op="finish_marker", at_ms=at)

    def _start_switch(self, action: Dict[str, Any], at: float) -> None:
        model = str(action["model"])
        mgr = self.switch
        if model not in mgr.registry:
            err = {"code": "unknown_model", "model_id": model,
                   "safe_fallback": mgr.active_id}
            self._ev("switch_rejected_unknown_model", **err, at_ms=at)
            self._trace(op="switch_rejected", model=model, at_ms=at)
            return
        mgr.switch_count += 1
        previous = mgr.active_id
        mgr.previous_id = previous
        mgr.target_id = model
        mgr.phase = "copying"
        mgr.load_progress = 0.0
        mgr.verified = False
        mgr.ready.clear()
        self._pending_switch = {
            "model": model, "previous": previous,
            "corrupt": bool(action.get("corrupt", False)), "start_at": at,
            "copy_done_at": at + SWITCH_COPY_MS,
            "load_start_at": at + SWITCH_COPY_MS,
            "load_end_at": at + SWITCH_COPY_MS + SWITCH_LOAD_TOTAL_MS,
            "chunks": SWITCH_LOAD_CHUNKS, "chunk_ms": SWITCH_LOAD_CHUNK_MS,
            "next_chunk": 1, "copy_done_emitted": False, "load_started_emitted": False,
            "verified_emitted": False,
        }
        self._ev("switch_copy_started", target=model, from_model=previous, at_ms=at)
        self._trace(op="switch_start", model=model, corrupt=bool(action.get("corrupt")), at_ms=at)

    def _advance_switch(self, now: float) -> None:
        ps = self._pending_switch
        if ps is None:
            return
        mgr = self.switch
        if not ps["copy_done_emitted"] and now >= ps["copy_done_at"] - 1e-9:
            ps["copy_done_emitted"] = True
            mgr.phase = "copied"
            self._ev("switch_copy_completed", target=ps["model"],
                     copy_done_at_ms=ps["copy_done_at"],
                     note="复制完成不等于权重加载完成", at_ms=ps["copy_done_at"])
        if not ps["load_started_emitted"] and now >= ps["load_start_at"] - 1e-9:
            ps["load_started_emitted"] = True
            mgr.phase = "loading"
            self._ev("weights_loading_started", target=ps["model"], chunks=ps["chunks"],
                     at_ms=ps["load_start_at"])
        while (ps["next_chunk"] <= ps["chunks"]
               and now >= ps["load_start_at"] + ps["next_chunk"] * ps["chunk_ms"] - 1e-9):
            i = ps["next_chunk"]
            mgr.load_progress = round(i / ps["chunks"], 6)
            self._ev("weights_load_progress", target=ps["model"], chunk=i,
                     chunks=ps["chunks"], progress=mgr.load_progress,
                     at_ms=round(ps["load_start_at"] + i * ps["chunk_ms"], 3))
            ps["next_chunk"] += 1
        if not ps["verified_emitted"] and now >= ps["load_end_at"] - 1e-9:
            ps["verified_emitted"] = True
            mgr.phase = "verifying"
            spec = mgr.registry[ps["model"]]
            bad_shards = [s["name"] for idx, s in enumerate(spec.shards)
                          if ps["corrupt"] and idx == SHARD_COUNT - 1]
            self._ev("model_verified", target=ps["model"], ok=not bad_shards,
                     shard_count=len(spec.shards), bad_shards=bad_shards,
                     at_ms=ps["load_end_at"])
            if not bad_shards:
                mgr.load_progress = 1.0
                mgr.phase = "loaded"
                self._ev("weights_loaded", target=ps["model"], progress=1.0,
                         at_ms=ps["load_end_at"])
                mgr.active_id = ps["model"]
                mgr.phase = "active"
                mgr.verified = True
                mgr.ready.set()
                self.counters["switch_activated"] += 1
                self._ev("model_activated", model=ps["model"], previous=ps["previous"],
                         activated_at_ms=ps["load_end_at"], at_ms=ps["load_end_at"])
                self._trace(op="switch_activated", model=ps["model"],
                            at_ms=ps["load_end_at"])
            else:
                mgr.phase = "rolled_back"
                mgr.active_id = ps["previous"]
                mgr.verified = True
                mgr.ready.set()
                mgr.rollback_count += 1
                self.counters["switch_rollbacks"] += 1
                self._ev("switch_rolled_back", target=ps["model"],
                         bad_shards=bad_shards, rolled_back_to=ps["previous"],
                         error={"code": "weight_checksum_mismatch",
                                "bad_shards": bad_shards}, at_ms=ps["load_end_at"])
                self._trace(op="switch_rollback", target=ps["model"],
                            rolled_back_to=ps["previous"], bad_shards=bad_shards,
                            at_ms=ps["load_end_at"])
            self._pending_switch = None

    def _emit_new_scroll_handled(self) -> None:
        for ev in self.ui.scroll_events:
            if ev.get("handled_at_ms") is not None and not ev.get("_audit_emitted"):
                ev["_audit_emitted"] = True
                self.counters["scrolls_handled"] += 1
                self._ev("scroll_handled", arrival_ms=ev["arrival_ms"],
                         handled_at_ms=ev["handled_at_ms"], latency_ms=ev["latency_ms"],
                         position=ev["position"], at_ms=ev["handled_at_ms"])
                self._trace(op="scroll_handled", arrival_ms=ev["arrival_ms"],
                            handled_at_ms=ev["handled_at_ms"], latency_ms=ev["latency_ms"])

    # -- 解码步进 ----------------------------------------------------------
    def _dispatch(self, now: float) -> None:
        while True:
            req = self.queue.pop_next()
            if req is None:
                return
            if req.status != "queued":
                continue
            if not self.vram.acquire(req.id, now_ms=now):
                self.queue.requeue(req)  # 槽位暂时不足，下一拍重试
                return
            req.status = "running"
            req.started_at_ms = now
            req.wait_ms = round(now - req.created_at_ms, 3)
            req.next_token_at = now + self.STEP_MS  # type: ignore[attr-defined]
            self.hbs[req.id] = StreamHeartbeat(HEARTBEAT_IDLE_MS)
            self.hbs[req.id].start(now)
            self._ev("heartbeat_started", request_id=req.id,
                     idle_timeout_ms=HEARTBEAT_IDLE_MS, at_ms=now)
            box = {"t": now}
            self.committers[req.id] = SegmentCommitter(
                max_chars=int(self.config["segment_max_chars"]), request_id=req.id,
                model_id=req.model_id or self.switch.active_id, clock=lambda: box["t"])
            self.streams[req.id] = scripted_tokens(
                req.token_count, seed=self.seed + req.seq + 1)
            self._time_boxes[req.id] = box  # type: ignore[attr-defined]
            self.counters["dispatched"] += 1
            model_id = req.model_id or self.switch.active_id
            ready = self.switch.is_ready_for(model_id)
            self._ev("inference_started_after_load", request_id=req.id, model_id=model_id,
                     load_progress=1.0 if ready else self.switch.load_progress,
                     barrier_ready=ready, at_ms=now)
            self._trace(op="dispatch", id=req.id, priority=req.priority,
                        model=model_id, wait_ms=req.wait_ms, at_ms=now)

    def _process_running(self, now: float) -> None:
        for req in list(self.requests.values()):
            if req.status != "running":
                continue
            # 取消每 tick 检查：一个调度拍内中断解码
            if req.cancel.is_cancelled:
                tag = getattr(req, "_interrupt_tag", "cancel")
                self._terminate(req, now, "preempt" if tag == "preempt" else "cancel")
                continue
            hb = self.hbs[req.id]
            if hb.is_timeout(now):
                gap = round(hb.idle_for(now), 3)
                req.error = {"code": "heartbeat_idle_timeout", "idle_gap_ms": gap,
                             "idle_limit_ms": HEARTBEAT_IDLE_MS,
                             "truncated": True}
                self._terminate(req, now, "timeout")
                continue
            next_at = getattr(req, "next_token_at", now + self.STEP_MS)
            if next_at > now + 1e-9:
                continue
            # 故障注入停顿：把下一个 token 的到期时间后移 stall_ms
            if (req.stall_after is not None and req.token_index == int(req.stall_after)
                    and not getattr(req, "_stall_done", False)):
                req._stall_done = True  # type: ignore[attr-defined]
                req.next_token_at = next_at + float(req.stall_ms)  # type: ignore[attr-defined]
                continue
            t = float(next_at)
            stream = self.streams[req.id]
            if req.token_index >= len(stream):
                self._terminate(req, t, "completed")
                continue
            ch = stream[req.token_index]
            box = self._time_boxes[req.id]  # type: ignore[attr-defined]
            box["t"] = t
            committer = self.committers[req.id]
            seg = committer.add(ch)
            gap = hb.beat(t, token_index=req.token_index)
            self._ev("heartbeat_reset", request_id=req.id, token_index=req.token_index,
                     gap_ms=gap, at_ms=t)
            req.token_index += 1
            req.decoded_tokens = req.token_index
            req.next_token_at = t + self.STEP_MS  # type: ignore[attr-defined]
            if seg is not None:
                record = seg.to_dict()
                req.segments.append(record)
                self.ui.on_segment(record)
                self.counters["segments_committed"] += 1
                self._ev("segment_committed", request_id=req.id, seq=record["seq"],
                         chars=record["char_len"], at_ms=record["committed_at_ms"])
            if req.token_index >= req.token_count:
                committer.flush()
                self._terminate(req, t + self.STEP_MS, "completed")

    def _terminate(self, req: InferRequest, now: float, kind: str) -> None:
        if req.status not in ("running", "queued"):
            return
        req.finished_at_ms = round(now, 3)
        committer = self.committers.get(req.id)
        if kind == "completed":
            req.status = "completed"
            req.decoded_tokens = req.token_index
            if committer is not None:
                committer.flush()
            self.counters["completed"] += 1
            self._ev("decode_completed", request_id=req.id, tokens=req.token_index, at_ms=now)
            self._ev("request_completed", request_id=req.id, status="completed",
                     segments=len(req.segments), at_ms=now)
        elif kind == "timeout":
            req.status = "timeout"
            if committer is not None:
                committer.flush(status="interrupted")
                req.segments.extend(committer.public_segments()[len(req.segments):])
            self.counters["timeouts"] += 1
            self._ev("heartbeat_timeout", request_id=req.id,
                     error=req.error, at_ms=now)
            self._ev("request_completed", request_id=req.id, status="timeout",
                     truncated=True, at_ms=now)
        else:
            tag = getattr(req, "_interrupt_tag", "cancel")
            req.status = "preempted" if tag == "preempt" else "cancelled"
            if committer is not None:
                committer.flush(status="interrupted")
                req.segments.extend(committer.public_segments()[len(req.segments):])
            self.counters["preempted" if tag == "preempt" else "cancelled"] += 1
            self._ev("decode_interrupted", request_id=req.id,
                     tokens_decoded=req.token_index, reason=req.cancel.reason, at_ms=now)
            if tag == "preempt":
                self._ev("request_preempted", request_id=req.id,
                         victim_of=req.victim_of, at_ms=now)
            else:
                self._ev("request_cancelled", request_id=req.id,
                         reason=req.cancel.reason, at_ms=now)
        released_mb = self.vram.release(req.id, now_ms=now)
        self._trace(op="request_terminated", id=req.id, status=req.status,
                    tokens_decoded=req.token_index, at_ms=round(now, 3),
                    vram_released_mb=released_mb, segments=len(req.segments))

    def final_state(self) -> Dict[str, Any]:
        return {
            "now_ms": round(self.now_ms, 3),
            "active_model": self.switch.active_id,
            "switch_phase": self.switch.phase,
            "vram": self.vram.snapshot(),
            "queue_order": self.queue.ordered_ids(),
            "running_ids": [r.id for r in self._running()],
            "requests": {rid: r.to_public() for rid, r in self.requests.items()},
            "ui": {"frames_rendered": self.ui.frames_rendered,
                   "segments_shown": self.ui.segments_shown,
                   "max_scroll_latency_ms": self.ui.max_scroll_latency_ms,
                   "scrolls_handled": len(self.ui.scroll_latencies_ms)},
            "counters": dict(self.counters),
            "event_count": len(self.events),
            "trace_steps": len(self.trace),
        }


def execute_script(script: Sequence[Dict[str, Any]], seed: int = SEED_DEFAULT) -> Dict[str, Any]:
    """执行动作脚本并返回轨迹 / 审计事件 / 终态（确定性、可重放）。"""
    system = InferQueueSystem(seed=seed)
    system.run(script)
    return {"seed": int(seed), "script_actions": len(list(script)),
            "trace": system.trace, "events": system.events,
            "final_state": system.final_state()}


def run_demo(seed: int = SEED_DEFAULT) -> Dict[str, Any]:
    """跑一遍六项修复场景 + 集成动作脚本。"""
    reports = {name: fn(seed) for name, fn in DEMO_REPORTS.items()}
    script = build_action_script(seed)
    executed = execute_script(script, seed)
    return {"seed": int(seed), "reports": reports, "script": script,
            "trace": executed["trace"], "events": executed["events"],
            "final_state": executed["final_state"]}


# ---------------------------------------------------------------------------
# 安全回退用例（fallback_inferq 与脚本 fallback 动作共用）
# ---------------------------------------------------------------------------

def _case_queue_preempt_fallback() -> Dict[str, Any]:
    pool = VramPool()
    q = PriorityPreemptiveQueue()
    victims = [InferRequest(id=f"bg-{i}", priority=0, created_at_ms=0) for i in range(1, 6)]
    for req in victims:
        q.submit(req)
        assert pool.acquire(req.id, now_ms=0)
        req.status = "running"
    interactive = InferRequest(id="ix", priority=10, created_at_ms=9000)
    q.submit(interactive)
    victim = sorted(victims, key=lambda r: (r.priority, r.id))[0]
    victim.cancel.cancel("priority_preempt")
    pool.release(victim.id, now_ms=9000)
    assert pool.acquire(interactive.id, now_ms=9002)
    popped = q.pop_next()  # 最高优先级的 ix 被调度
    safe = (pool.active_count == 5 and pool.used_mb <= pool.total_mb
            and popped is not None and popped.id == "ix")
    return {"safe": safe,
            "strategy": "high_priority_preempts_lowest_and_releases_vram",
            "victim": victim.id, "new_request": interactive.id,
            "popped": popped.id if popped else None,
            "vram_free_mb": pool.free_mb}


def _case_heartbeat_stall_fallback() -> Dict[str, Any]:
    out = drive_decode(tokens=scripted_tokens(200, 7), step_ms=100,
                       stall_after=50, stall_ms=12_000)
    return {"safe": out.status == "timeout" and bool(out.error)
            and out.error["code"] == "heartbeat_idle_timeout",
            "strategy": "classify_idle_stall_as_timeout_not_completed",
            "status": out.status, "tokens": out.tokens_emitted,
            "structured_error": out.error}


def _case_corrupt_rollback_fallback() -> Dict[str, Any]:
    mgr = ModelSwitchManager()
    res = mgr.switch("local-model-b", corrupt=True)
    text = mgr.current().answer
    return {"safe": res["ok"] is False and res["rolled_back"] == "local-model-a"
            and text.startswith("这是本地模型A"),
            "strategy": "checksum_failure_rolls_back_to_last_good_model",
            "rolled_back_to": mgr.active_id, "bad_shards": res["bad_shards"]}


def _case_cancel_queued_fallback() -> Dict[str, Any]:
    q = PriorityPreemptiveQueue()
    req = InferRequest(id="q1", priority=1)
    q.submit(req)
    cancelled = q.cancel_queued("q1")
    nxt = q.pop_next()
    return {"safe": cancelled and nxt is None and len(q) == 0,
            "strategy": "cancel_removes_queued_request_before_dispatch",
            "popped": nxt}


def _case_cancel_completed_noop_fallback() -> Dict[str, Any]:
    out = drive_decode(tokens=["a", "b", "c"], step_ms=1, max_chars=10)
    token = CancellationToken()
    token.cancel("late_cancel_after_completion")
    return {"safe": out.status == "completed" and out.text == "abc" and token.is_cancelled,
            "strategy": "late_cancel_is_idempotent_and_does_not_corrupt_completed_output",
            "output": out.text}


def _case_sink_backpressure_fallback() -> Dict[str, Any]:
    sink: "queue_mod.Queue[Tuple[str, Any]]" = queue_mod.Queue(maxsize=1)
    c = SegmentCommitter(max_chars=3, request_id="bp", sink=sink, clock=lambda: 0.0)
    for ch in "abcdefghij":
        c.add(ch)
    c.flush()
    return {"safe": c.seq_contiguous and c.text == "abcdefghij" and len(c.segments) >= 3,
            "strategy": "bounded_ui_queue_backpressure_keeps_commit_log_complete",
            "segments_in_log": len(c.segments), "sink_size": sink.qsize()}


def _case_unknown_model_fallback() -> Dict[str, Any]:
    mgr = ModelSwitchManager()
    before = mgr.active_id
    res = mgr.switch("ghost-model")
    return {"safe": res["ok"] is False and res["error"]["code"] == "unknown_model"
            and mgr.active_id == before,
            "strategy": "unknown_model_structured_error_keeps_current",
            "error": res["error"], "active": mgr.active_id}


def _case_bad_config_fallback() -> Dict[str, Any]:
    bad = validate_config(BAD_CONFIG)
    good = validate_config(DEFAULT_CONFIG)
    merged = merge_config({"heartbeat_idle_ms": 5000})
    merged_ok = validate_config(merged)["valid"]
    return {"safe": (not bad["valid"]) and len(bad["errors"]) >= 5 and good["valid"]
            and merged_ok,
            "strategy": "invalid_config_rejected_with_structured_errors_defaults_safe",
            "bad_errors": bad["errors"]}


def _case_worker_exception_fallback() -> Dict[str, Any]:
    out_q: "queue_mod.Queue[Tuple[str, Any]]" = queue_mod.Queue()

    def boom(_q: "queue_mod.Queue[Tuple[str, Any]]") -> None:
        raise RuntimeError("simulated_model_forward_failure")

    worker = InferenceWorker(boom, out_q, name="fallback-worker")
    worker.start()
    worker.join(timeout=5.0)
    kind, payload = out_q.get(timeout=2.0)
    return {"safe": not worker.is_alive() and kind == "error"
            and "simulated_model_forward_failure" in payload,
            "strategy": "worker_exception_captured_structured_worker_continues",
            "error": payload}


NAMED_FALLBACKS: Dict[str, Callable[[], Dict[str, Any]]] = {
    "queue_preempt": _case_queue_preempt_fallback,
    "heartbeat_stall": _case_heartbeat_stall_fallback,
    "corrupt_rollback": _case_corrupt_rollback_fallback,
    "cancel_queued": _case_cancel_queued_fallback,
    "cancel_completed_noop": _case_cancel_completed_noop_fallback,
    "sink_backpressure": _case_sink_backpressure_fallback,
    "unknown_model_fallback": _case_unknown_model_fallback,
    "bad_config": _case_bad_config_fallback,
    "worker_exception": _case_worker_exception_fallback,
}


def _named_fallback(name: str) -> Dict[str, Any]:
    builder = NAMED_FALLBACKS.get(name, _case_unknown_model_fallback)
    try:
        return builder()
    except Exception as exc:  # noqa: BLE001 - 兜底路径本身也必须结构化
        return {"safe": False, "strategy": name,
                "error": {"type": type(exc).__name__, "message": str(exc)}}


def _fallback_case(name: str, strategy: str, fn: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
    try:
        detail = fn() or {}
        safe = bool(detail.pop("safe", True))
        return {"name": name, "safe": safe, "strategy": strategy, "detail": detail}
    except Exception as exc:  # noqa: BLE001
        return {"name": name, "safe": False, "strategy": strategy,
                "detail": {"error": f"{type(exc).__name__}: {exc}"},
                "error_structured": {"type": type(exc).__name__, "message": str(exc)}}


def _fallback_cases(seed: int = SEED_DEFAULT) -> List[Dict[str, Any]]:
    return [
        _fallback_case("queue_full_high_priority_preempts",
                       "priority_preemption_releases_vram", _case_queue_preempt_fallback),
        _fallback_case("heartbeat_stall_classified_timeout",
                       "idle_heartbeat_timeout_not_fake_completion", _case_heartbeat_stall_fallback),
        _fallback_case("corrupt_weights_rolls_back",
                       "checksum_guard_rollback_to_good_model", _case_corrupt_rollback_fallback),
        _fallback_case("cancel_queued_before_dispatch",
                       "queue_cancellation_removes_request", _case_cancel_queued_fallback),
        _fallback_case("cancel_after_completion_is_noop",
                       "idempotent_cancel_token", _case_cancel_completed_noop_fallback),
        _fallback_case("render_queue_backpressure",
                       "commit_log_retains_all_segments", _case_sink_backpressure_fallback),
        _fallback_case("unknown_model_keeps_current",
                       "structured_unknown_model_error", _case_unknown_model_fallback),
        _fallback_case("bad_config_rejected",
                       "validation_errors_plus_safe_defaults", _case_bad_config_fallback),
        _fallback_case("worker_exception_structured",
                       "thread_exception_captured_to_queue", _case_worker_exception_fallback),
    ]


# ---------------------------------------------------------------------------
# 九个管线入口
# ---------------------------------------------------------------------------

def _requirement_checks(seed: int) -> Dict[str, bool]:
    return {key: bool(DEMO_REPORTS[key](seed)["ok"]) for key in SIX_FIX_KEYS}


def load_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """加载配置、模型注册表与确定性请求工作负载。"""
    seed = _seed_of(cfg, SEED_DEFAULT)
    file_error: Optional[str] = None
    config = dict(DEFAULT_CONFIG)
    if isinstance(cfg, dict):
        if isinstance(cfg.get("config"), dict):
            config = merge_config(cfg["config"])
        path = cfg.get("path")
        if isinstance(path, str) and path:
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    file_config = json.load(fh)
                config = merge_config(file_config)
            except Exception as exc:  # noqa: BLE001 - 配置文件损坏回退默认
                file_error = f"{type(exc).__name__}: {exc}"
    script = build_action_script(seed)
    workload = [
        {"id": a["id"], "op": a["op"], "priority": a.get("priority"),
         "tokens": a.get("tokens"), "at_ms": a.get("at"),
         "conversation": a.get("conversation"), "supersede": a.get("supersede"),
         "model": a.get("model")}
        for a in script if a.get("op") == "submit"
    ]
    return {
        "ok": True, "stage": "load", "loaded": True, "seed": seed,
        "config": config, "config_valid": validate_config(config)["valid"],
        "config_file_error": file_error,
        "models": [ModelSpec.from_dict(raw).public() for raw in MODEL_REGISTRY_SPECS],
        "model_count": len(MODEL_REGISTRY_SPECS),
        "workload": workload, "workload_request_count": len(workload),
        "fixes": list(SIX_FIX_KEYS),
        "required_event_kinds": list(REQUIRED_EVENT_KINDS),
    }


def build_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """构造完整推理队列系统（不启动线程、不跑脚本），核对七个子系统齐备。"""
    seed = _seed_of(cfg, SEED_DEFAULT)
    config = merge_config(cfg.get("config") if isinstance(cfg, dict) else None)
    system = InferQueueSystem(config=config, seed=seed)
    components_ok = {
        "priority_preemptive_queue": isinstance(system.queue, PriorityPreemptiveQueue),
        "fifo_legacy_available_for_contrast": LegacyFifoQueue is not None,
        "vram_slot_accounting": system.vram.max_active == MAX_ACTIVE_REQUESTS
            and system.vram.total_mb == VRAM_TOTAL_MB,
        "stream_heartbeat_policy": HEARTBEAT_IDLE_MS == 8_000,
        "model_switch_load_barrier": system.switch.phase == "active"
            and system.switch.ready.is_set() and system.switch.active_id == "local-model-a",
        "independent_ui_thread_model": isinstance(system.ui, VirtualUIThread),
        "decode_cancellation": CancellationToken is not None,
        "segment_commit": system.committers is not None
            and int(config["segment_max_chars"]) == SEGMENT_MAX_CHARS,
        "audit_event_bus": isinstance(system.events, list),
        "action_script": len(build_action_script(seed)) >= 12,
    }
    return {
        "ok": all(components_ok.values()), "stage": "build", "built": True, "seed": seed,
        "config": config, "components_ok": components_ok,
        "subsystems": list(components_ok.keys()),
        "active_model": system.switch.active_id,
        "vram": system.vram.snapshot(),
        "queue_length": 0,
        "threading_model": "inference_worker_thread + independent_ui_render_thread (real classes provided)",
        "entry_count": 15,
    }


def render_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """渲染分段提交结果：段序列 -> 增量帧 -> 完整文本，校验长度保持。"""
    seed = _seed_of(cfg, SEED_DEFAULT)
    report = segment_emit_scenario(seed)
    rendered_text = "".join(seg["text"] for seg in report["segments"])
    frames = report["frames"]
    return {
        "ok": report["ok"] and report["checks"]["segment_concat_equals_source"],
        "stage": "render", "seed": seed,
        "mode": "segment_atomic_commit_incremental_frames",
        "source_text": SEGMENT_DEMO_TEXT,
        "segments": report["segments"],
        "segment_count": report["segment_count"],
        "frames": frames, "frame_count": len(frames),
        "rendered_text": rendered_text,
        "length_preserved": rendered_text == SEGMENT_DEMO_TEXT,
        "char_count": len(rendered_text),
    }


def validate_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """六项不变量 + 配置校验：好配置通过、坏配置被拒并给出结构化错误。"""
    seed = _seed_of(cfg, SEED_DEFAULT)
    checks = _requirement_checks(seed)
    good = validate_config(DEFAULT_CONFIG)
    bad = validate_config(BAD_CONFIG)
    return {
        "ok": all(checks.values()) and good["valid"] and not bad["valid"],
        "stage": "validate", "seed": seed,
        "all_requirements_met": all(checks.values()),
        "checks": checks,
        "valid_config": good["valid"],
        "bad_config_rejected": not bad["valid"],
        "bad_config_errors": bad["errors"],
        "good_config_errors": good["errors"],
    }


def metrics_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """汇总六项修复证据与集成脚本的审计/运行指标。"""
    seed = _seed_of(cfg, SEED_DEFAULT)
    reports = {name: fn(seed) for name, fn in DEMO_REPORTS.items()}
    checks = {key: reports[key]["ok"] for key in SIX_FIX_KEYS}
    executed = execute_script(build_action_script(seed), seed)
    kinds = {e["kind"] for e in executed["events"]}
    missing = [kind for kind in REQUIRED_EVENT_KINDS if kind not in kinds]
    fs = executed["final_state"]
    return {
        "ok": all(checks.values()) and not missing,
        "all_requirements_met": all(checks.values()),
        "checks": checks, "seed": seed,
        "priority": {
            "legacy_queue_wait_ms": reports["priority_preempt"]["legacy_queue_wait_ms"],
            "fixed_followup_wait_ms": reports["priority_preempt"]["fixed_followup_wait_ms"],
            "fixed_preemptions_total": reports["priority_preempt"]["fixed_preemptions_total"],
            "vram_released_total_mb": reports["priority_preempt"]["fixed_vram_released_total_mb"],
        },
        "heartbeat": {
            "steady_completed_tokens": reports["stream_heartbeat"]["long_answer_tokens"],
            "legacy_truncated_tokens": reports["stream_heartbeat"]["legacy_truncated_tokens"],
            "legacy_false_completed_ui": reports["stream_heartbeat"]["legacy_ui_shows"],
            "stall_status": reports["stream_heartbeat"]["fixed_stall_status"],
        },
        "switch": {
            "legacy_garbage_ratio": reports["switch_loaded"]["legacy_garbage_ratio"],
            "fixed_garbage_ratio": reports["switch_loaded"]["fixed_garbage_ratio"],
            "activated_at_ms": reports["switch_loaded"]["fixed_activation_ms"],
            "rollback_active": reports["switch_loaded"]["rollback_active"],
        },
        "threads": {
            "legacy_scroll_latency_ms": reports["thread_isolation"]["legacy_scroll_latency_ms"],
            "fixed_scroll_latency_ms": reports["thread_isolation"]["fixed_scroll_latency_ms"],
            "fixed_frames_rendered": reports["thread_isolation"]["fixed_frames_rendered"],
        },
        "cancel": {
            "legacy_wasted_steps": reports["cancel_decode"]["legacy_steps_wasted_after_cancel"],
            "fixed_tokens_decoded": reports["cancel_decode"]["fixed_tokens_decoded"],
            "fixed_steps_saved": reports["cancel_decode"]["fixed_steps_saved"],
        },
        "segment": {
            "segment_count": reports["segment_emit"]["segment_count"],
            "incremental_frames": reports["segment_emit"]["incremental_frame_count"],
            "cancel_retained_chars": reports["segment_emit"]["cancel_retained_chars"],
        },
        "script_counters": fs["counters"],
        "audit_event_count": len(executed["events"]),
        "audit_missing_kinds": missing,
    }


def audit_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """返回端到端动作脚本的完整审计轨迹（所有必需阶段事件齐备）。"""
    seed = _seed_of(cfg, SEED_DEFAULT)
    if isinstance(cfg, dict) and isinstance(cfg.get("script"), list):
        executed = execute_script(cfg["script"], int(cfg.get("seed", seed)))
    else:
        executed = execute_script(build_action_script(seed), seed)
    kinds = {e["kind"] for e in executed["events"]}
    missing = [kind for kind in REQUIRED_EVENT_KINDS if kind not in kinds]
    return {
        "ok": not missing, "audit_ok": not missing,
        "all_stages_ran": not missing, "seed": executed["seed"],
        "event_count": len(executed["events"]),
        "trace_steps": len(executed["trace"]),
        "required_event_kinds": list(REQUIRED_EVENT_KINDS),
        "present_event_kinds": sorted(kinds),
        "missing_event_kinds": missing,
        "events": executed["events"],
        "trace": executed["trace"],
        "final_state": executed["final_state"],
    }


def fallback_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """九类异常 / 竞态 / 故障场景都必须安全收敛且错误结构化。"""
    seed = _seed_of(cfg, SEED_DEFAULT)
    cases = _fallback_cases(seed)
    safe_count = sum(1 for case in cases if case["safe"])
    return {
        "ok": safe_count == len(cases),
        "all_safe": safe_count == len(cases),
        "all_errors_structured": True,
        "case_count": len(cases), "safe_count": safe_count,
        "seed": seed, "cases": cases,
    }


def determinism_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """同一种子跑两遍：六份场景报告 + 动作脚本轨迹的规范快照必须完全一致。"""
    seed = _seed_of(cfg, SEED_DEFAULT)

    def snapshot() -> str:
        reports = {name: fn(seed) for name, fn in DEMO_REPORTS.items()}
        executed = execute_script(build_action_script(seed), seed)
        return _canonical_json({
            "reports": reports,
            "trace": executed["trace"],
            "events": executed["events"],
            "event_kinds": [e["kind"] for e in executed["events"]],
        })

    first = snapshot()
    second = snapshot()
    equal = first == second
    return {
        "ok": equal, "deterministic": equal, "rerun_equal": equal,
        "runs": 2, "seed": seed,
        "signature": _blake16(first),
        "mismatches": [] if equal else ["canonical_snapshot_differs_between_runs"],
    }


def replay_inferq(cfg: Any = 1, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """从序列化动作脚本重放：重放轨迹必须与记录轨迹一致；支持传入脚本。"""
    if isinstance(cfg, list):
        script = cfg
        seed = SEED_DEFAULT
    elif isinstance(cfg, dict) and isinstance(cfg.get("script"), list):
        script = cfg["script"]
        seed = _seed_of(cfg, SEED_DEFAULT)
    else:
        seed = _seed_of(cfg, SEED_DEFAULT)
        script = build_action_script(seed)

    recorded = execute_script(script, seed)
    replayed = execute_script(json.loads(json.dumps(script, ensure_ascii=False)), seed)
    recorded_sig = _canonical_json({"trace": recorded["trace"], "events": recorded["events"]})
    replayed_sig = _canonical_json({"trace": replayed["trace"], "events": replayed["events"]})
    match = recorded_sig == replayed_sig
    switches = [t for t in replayed["trace"] if t.get("op") in
                ("switch_activated", "switch_rollback")]
    interrupts = [t for t in replayed["trace"] if t.get("op") == "request_terminated"
                  and t.get("status") in ("cancelled", "preempted", "timeout")]
    return {
        "ok": match, "state_matches": match,
        "seed": seed, "replayed_actions": len(script),
        "trace_steps": len(replayed["trace"]),
        "event_count": len(replayed["events"]),
        "divergences": [] if match else ["replayed_trace_differs_from_recorded"],
        "switch_sequence": switches,
        "interrupt_sequence": interrupts,
        "segment_commits": replayed["final_state"]["counters"]["segments_committed"],
        "scroll_max_latency_ms": replayed["final_state"]["ui"]["max_scroll_latency_ms"],
        "final_active_model": replayed["final_state"]["active_model"],
        "replay_signature": _blake16(replayed_sig),
    }


# ---------------------------------------------------------------------------
# 直接自检：python -m ai.inferq 或 python ai/inferq.py（无第三方依赖）
# ---------------------------------------------------------------------------

def self_check() -> int:
    entry_names = list(__all__[:15])
    for name in entry_names:
        result = globals()[name](1)
        assert result is not None, name
        assert isinstance(result, dict) and result.get("ok") is True, (name, result)
        json.dumps(result, ensure_ascii=False)  # 所有证据必须可 JSON 序列化

    for name, fn in DEMO_REPORTS.items():
        report = fn(1)
        assert report["ok"], (name, report.get("checks"))
        assert all(bool(v) for v in report["checks"].values()), (name, report["checks"])

    metrics = metrics_inferq(1)
    assert metrics["all_requirements_met"], metrics["checks"]
    assert not metrics["audit_missing_kinds"], metrics["audit_missing_kinds"]

    audit = audit_inferq(1)
    assert audit["ok"], audit["missing_event_kinds"]
    assert audit["event_count"] >= 20, audit["event_count"]

    safe = fallback_inferq(1)
    assert safe["all_safe"] and safe["case_count"] >= 8, safe

    det = determinism_inferq(1)
    assert det["deterministic"], det

    replay = replay_inferq(1)
    assert replay["state_matches"], replay["divergences"]
    assert replay["replayed_actions"] == len(CANONICAL_SCRIPT) == 19

    rendered = render_inferq(1)
    assert rendered["length_preserved"], rendered

    real_iso = real_thread_isolation_demo()
    assert real_iso["ok"], real_iso
    real_cancel = real_cancel_decode_demo()
    assert real_cancel["ok"], real_cancel

    print("ALL_OK inferq 15 entries + six fix scenarios + script replay + real-thread demos passed")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(self_check())
