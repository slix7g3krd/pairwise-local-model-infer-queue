# pairwise-local-model-infer-queue

## 领域

应用开发 / 本地大模型推理服务（请求队列、显存调度、流式生成、模型热切换、桌面 UI）

## 主题

本地推理队列抢占与取消：队列按优先级抢占、超时按流式心跳、热切换按加载完成、
线程按独立调度、取消按解码中断、输出按分段提交。

## 故障与修复对应

题目描述的六个根因，在 `ai/inferq.py` 中各有一个真实机制（状态机 / 线程原语 /
确定性离散时间模拟）和一份 `fn(1)` 确定性证据报告（`checks` 全 True + 可 JSON
序列化的 `headline` 数值，并附 legacy 故障对照）：

| # | 故障现象 | 修复策略 | 入口 / 核心类 |
|---|---------|---------|--------------|
| 1 | 请求按 FIFO 排队，连续追问时旧请求不取消、显存占满，新请求排队三十秒 | **优先级抢占队列**：`(-priority, seq)` 堆 + 显存槽位记账；高优交互请求到达且显存满时抢占最低优先级在跑请求，经取消令牌在解码步内中断并立即释放 KV 槽；被抢占者低优重排并保留 token 偏移；同会话追问自动取代旧 turn | `inf_priority_preempt` / `PriorityPreemptiveQueue` / `VramPool` / `LegacyFifoQueue` |
| 2 | 推理线程按固定超时中断，长回答被截断但界面显示已完成 | **超时按流式心跳**：每个 chunk 刷新空闲 deadline，只有连续 8s 无心跳才判超时；400 token/40s 的稳态长回答不再被 30s 固定总超时截断；停滞场景结果为 `timeout`（结构化错误、`truncated=True`），绝不标 completed | `inf_stream_heartbeat` / `StreamHeartbeat` / `drive_decode` / `legacy_fixed_timeout_run` |
| 3 | 热切换按文件复制完成判断，权重没加载完就推理，输出乱码 | **热切换按加载完成**：状态机 copying→copied→loading→verifying→loaded→active，12 分片加载进度 + 校验和验证通过后才翻转 active 并放开 ready 屏障；切换期间旧模型继续服务；坏分片结构化回滚旧模型；未知模型报错且活动模型不变 | `inf_switch_loaded` / `ModelSwitchManager` / `LegacyCopySwitch` |
| 4 | 推理与界面刷新共享一个线程，生成过程中滚动卡住 | **线程按独立调度**：`InferenceWorker` 独立线程跑解码、`UIRenderThread` 独立线程按帧节拍排空分段/UI 事件队列，线程间只经 `queue.Queue` 通信；确定性虚拟帧调度给出 16ms 帧对照，真线程演示实测滚动延迟约 2.5ms | `inf_thread_isolation` / `InferenceWorker` / `UIRenderThread` / `VirtualUIThread` / `real_thread_isolation_demo` |
| 5 | 取消只置标志位，解码循环仍跑完整个上下文 | **取消按解码中断**：`CancellationToken` 在每个解码步顶部检查，cancel 在一个步内抛出 `DecodeCancelled` 终止循环、停止后续计算并释放 KV；启动前取消发出 0 token；真线程实测中断延迟约 0.03ms | `inf_cancel_decode` / `CancellationToken` / `drive_decode` / `legacy_flag_cancel_run` / `real_cancel_decode_demo` |
| 6 | 输出一次性提交 / 截断状态不清，界面与生成互相阻塞 | **输出按分段提交**：`SegmentCommitter` 按句界/24 字上限把 token 流切成单调序号的不可变 `Segment`，逐段原子提交并推下游队列；增量帧前缀增长；取消/超时后已产出文本以 `interrupted` 末段保留；旧 `LegacyAllAtOnceOutput` 对照结束才可见 | `inf_segment_emit` / `SegmentCommitter` / `Segment` / `LegacyAllAtOnceOutput` |

另有九个管线入口把六个子系统串成可加载、可构建、可渲染、可校验、可度量、
可审计、可兜底、确定性、可重放的端到端流程：
`load_inferq`、`build_inferq`、`render_inferq`、`validate_inferq`、
`metrics_inferq`、`audit_inferq`、`fallback_inferq`、
`determinism_inferq`、`replay_inferq`。

集成层 `InferQueueSystem` 以 10ms tick 的确定性离散时间运行 19 步动作脚本
（提交/追问取代/滚动/切换成功与损坏回滚/取消/心跳停滞/兜底/结束），产出
1200+ 条带序号审计事件与 38 步轨迹；`replay_inferq` 对脚本 JSON 往返重放并
比对规范快照。

## 目录

- `ai/__init__.py`
- `ai/inferq.py`：全部实现（约 3160 行，**仅 Python 标准库**，无第三方依赖）
- `tests/test_inferq.py`：平台自带的 15 个契约用例（`fn(1)` 返回非 None，未改动）
- `tests/test_inferq_behavior.py`：六项修复的 61 个行为/不变量/真线程/子进程用例
- `smoke_inferq.py`：根目录六项修复自检脚本（15 入口契约 + 6 组不变量 + 真线程演示）
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
# 完整测试（15 契约 + 61 行为，共 76 passed，约 2.7s）
python -m pytest -q

# 六项修复 + 15 入口的可读自检（输出 ALL PASS，退出码 0）
python smoke_inferq.py

# 模块自带自检（断言全部不变量 + 真线程演示，输出 ALL_OK）
python ai/inferq.py        # 或 python -m ai.inferq

# 可选规模基准（2000 请求堆排序 / 19 动作脚本重放 / run_demo）
python smoke_inferq.py --bench
```

## 关键确定性夹具数值

- 显存 16384MB：权重常驻 6144MB + 每请求 KV 预留 2048MB，5 个活跃请求恰好占满；
  高优（priority=10）追问在 legacy FIFO 下等待 `30000ms` 排队超时，
  修复后 `2ms` 调度；旧 turn 在 50/400 token 处被中断，受害者 bg-1 在 90 token
  处被抢占并以 `resume_offset=90` 低优重排。
- 心跳阈值 `8000ms`、稳态每 token `100ms`：400 token 长回答 40000ms 全部完成
  （最大间隔 100ms）；旧固定超时 `30000ms` 只放 300 token、截断 100 且 UI 误报
  “已完成”；`12000ms` 停顿在第 50 token 后被心跳判 `timeout`。
- 热切换：复制完成 `400ms`（旧逻辑误判点），12 分片 ×250ms 加载 + 校验，
  `3400ms` 才激活；中途到达请求屏障等待 `2400ms`；坏分片
  `model-b-shard-5.safetensors` 触发回滚 `local-model-a`；旧路径乱码率 `1.0`，
  修复路径 `0.0`。
- 线程：同一线程阻塞生成 1000ms 时滚动延迟 `880ms`、生成期 0 帧；独立 UI 线程
  16ms 帧节拍下滚动在 `128ms` 帧处理（延迟 `8ms`），生成期渲染 62 帧、展示 20 段。
- 取消：64 步上下文在第 5 token 后取消；旧标志位跑完 64 步（浪费 59 步、取消
  无效），修复循环 6 次迭代即终止（省 59 步），5 个已产出字符以 interrupted
  分段保留。
- 分段：125 字演示文本切成 7 段（上限 24 字/句界）、7 个增量帧；30 字处取消
  后保留 30 字 / 2 段；旧一次性输出直到 2500ms 才可见。

## 约定

- 所有 15 个入口都允许 `fn(1)` 种子调用、无参调用与 `fn({"seed": n})`，返回
  可 JSON 序列化的证据字典（`ok: True` + `checks` + 数值 `headline`）；
  坏配置 / 未知模型 / 损坏权重 / 停滞 / 取消竞态 / 队列背压 / 工作线程异常都有
  结构化安全回退（`fallback_inferq` 9/9 安全用例），种子路径不抛异常。
- `1` 被解释为确定性种子；dict 为配置/夹具（可含 `seed`/`config`/`script`/`path`）；
  list 为动作脚本或 token 序列。
- 所有数值夹具固定且仅用标准库，结果可逐次复现；`determinism_inferq` 校验两次
  规范快照签名一致，`replay_inferq` 校验脚本序列化往返后的轨迹完全匹配。

初始状态：`ai/inferq.py` 中 15 个入口全部抛出 `NotImplementedError`，
15 个契约用例全部失败；修复后 `python -m pytest -q` 为 `76 passed`，
`python smoke_inferq.py` 输出 `ALL PASS —— 六项修复不变量、15 个入口契约与真实线程机制全部通过`。
