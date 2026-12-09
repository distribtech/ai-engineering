"""Усе, що ДЗ4 бере з агента ДЗ3 без змін: інструменти, guard побічних дій, ліміти, executor з retry, MCP-клієнт,
пам'ять, перевірки задач. Шлях до ДЗ3 додає config.py (HW3_DIR)."""
from radar_api import config  # noqa: F401  — sys.path до hw3-agent

import agent as hw3_agent  # noqa: E402
import faults  # noqa: E402
import memory  # noqa: E402
import tools  # noqa: E402
from agent import (LIMITS, PARTIAL_NOTE, PARTIAL_TOOL_CHARS, MCPBridge, Reply, ToolCall, ToolDef,  # noqa: E402,F401
                   assistant_message, check_limits, execute, fallback_partial, guard, load_descriptions,
                   load_prompt, projected_usd, tool_specs, tools_channels)
from evals.checks import score  # noqa: E402,F401
from faults import Faults  # noqa: E402,F401
from memory import MemoryStore, ShortTerm  # noqa: E402,F401

TASKS = config.HW3_DIR / "evals" / "tasks.json"


TOOL_WORKERS = 8
_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        import concurrent.futures
        _POOL = concurrent.futures.ThreadPoolExecutor(TOOL_WORKERS, thread_name_prefix="tool")
    return _POOL


def _call_with_timeout_ctx(fn, args, timeout: float):
    """Як call_with_timeout ДЗ3, але (1) потік інструмента отримує contextvars запиту — таймери пошуку й rerank
    потрапляють у trace саме цього запиту; (2) потоки постійні (пул), а не новий на кожен виклик: PyTorch створює
    cuBLAS-handle на кожен потік, і коли запасна gemma4:31b займає відеопам'ять, новий handle не виділяється
    (CUBLAS_STATUS_ALLOC_FAILED, REPORT.md). Логіка таймауту та сама."""
    import concurrent.futures
    import contextvars
    ctx = contextvars.copy_context()
    fut = _pool().submit(ctx.run, fn, args)
    try:
        return fut.result(timeout)
    except concurrent.futures.TimeoutError:
        raise TimeoutError(f"no result after {timeout} s") from None


def warm_tool_threads():
    """Кожен потік пулу один раз викликає reranker, поки відеопам'ять вільна: cuBLAS-handles створюються зараз."""
    import threading
    tools.search_posts(tools.SearchArgs(query="прогрів", k=1))      # спершу одне завантаження моделей, без гонки
    import torch
    if not torch.cuda.is_available():       # на CPU handles немає, а 8 паралельних rerank лише забивають ядра
        return
    barrier = threading.Barrier(TOOL_WORKERS)

    def warm():
        barrier.wait(60)
        tools.search_posts(tools.SearchArgs(query="прогрів", k=1))
    for f in [_pool().submit(warm) for _ in range(TOOL_WORKERS)]:
        f.result(300)


hw3_agent.call_with_timeout = _call_with_timeout_ctx
