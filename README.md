# pairwise-local-model-infer-queue

## 领域

应用开发

## 主题

多轮对话上下文窗口管理（预算按实际分词 / 保留按语义锚点 / 序号按稳定标识 /
缓存按内容哈希 / 摘要按就绪门控 / 拒绝按降级重试）

## 说明

本地模型的多轮对话在长会话里出现六类上下文故障，在 `ai/inferq.py` 中给出
确定性参考实现与旧行为对照：

| 缺陷 | 修复 | 关键机制 |
| --- | --- | --- |
| 按固定条数保留历史，早期设定被裁掉后自相矛盾 | 预算按**实际分词**记账，锚点优先 | `estimate_tokens` / `trim_messages` / `compute_anchor_ids` |
| 按字符数估算，中英与代码混排严重低估，请求超限被拒 | 按字符类别做 BPE 近似分词 | `tokenize_text` / `legacy_estimate_tokens` / `MockModelServer` |
| 裁剪后消息序号重排，引用历史指向错位 | id / seq 创建时分配，裁剪只返回视图 | `Message` / `Conversation` / `resolve_reference` |
| 编辑早期消息后，前缀缓存仍按旧内容复用 | 缓存键 = 模型 + 分词器 + 逐条内容哈希链 | `PrefixCache` / `LegacyTurnCountCache` |
| 后台摘要未就绪就拼进上下文，出现半截摘要 | 摘要状态机 + 来源前缀哈希门控 | `SummaryGate` / `LegacyAsyncSummary` |
| 服务端 413 后没有降级路径 | 结构化降级阶梯 + 瞬时错误重试 | `send_with_degrade` / `DEGRADE_LADDER` |

脚手架的 15 个入口保留原名称，按下表映射到上述能力（`fn(1)` 返回可 JSON
序列化、`ok=True` 的证据字典）：

| 入口 | 职责 |
| --- | --- |
| `inf_priority_preempt` | 预算按实际分词 + 锚点优先的裁剪 |
| `inf_thread_isolation` | 语义锚点隔离于裁剪，预算再紧也保留 |
| `inf_segment_emit` | 消息按稳定 id/seq 发射，裁剪不重排 |
| `inf_switch_loaded` | 前缀缓存按内容哈希判定可复用，编辑即失效 |
| `inf_stream_heartbeat` | 后台摘要的就绪门控，绝不暴露半截 |
| `inf_cancel_decode` | 服务端拒绝后取消当前尝试并降级重试 |
| `load_inferq` | 载入/构造对话夹具与分词统计 |
| `build_inferq` | 组装上下文计划（裁剪 + 缓存 + 摘要门控） |
| `render_inferq` | 渲染最终提示词并统计 token |
| `validate_inferq` | 配置校验（好坏配置都返回结构化结果） |
| `metrics_inferq` | 汇总六项修复的量化指标 |
| `audit_inferq` | 逐阶段审计 + 不变式校验 |
| `fallback_inferq` | 非法输入的结构化兜底，永不抛异常 |
| `determinism_inferq` | 同种子多次构建逐字节一致 |
| `replay_inferq` | 事件脚本回放（增删改/裁剪/缓存/摘要/发送） |

## 目录

- `ai/__init__.py`
- `ai/inferq.py`：上下文窗口核心模块，含 15 个脚手架入口与全部底层机制
- `tests/test_inferq.py`：15 个参数化契约用例（脚手架自带，未改动）
- `tests/test_inferq_behavior.py`：六项修复的行为回归（147 用例）
- `smoke_inferq.py`：独立自检脚本（`-I` 可运行）
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q            # 契约 + 行为用例
python smoke_inferq.py         # 独立自检，输出 ALL PASS
python ai/inferq.py            # 模块自检（__main__），退出码 0
```

实现后：`147 passed`，`smoke_inferq.py` 输出 `ALL PASS`。
