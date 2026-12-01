# pairwise-local-model-infer-queue

## 领域

应用开发

## 主题

本地推理队列抢占与取消

## 说明

队列按优先级抢占、超时按流式心跳、取消按解码中断。

## 目录

- `ai/__init__.py`
- `ai/inferq.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_inferq.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
