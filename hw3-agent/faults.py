"""Підміна відповідей інструментів для перевірки збоїв: FAULTS=search_posts:timeout,get_post:schema

Режими (для будь-якого інструмента, локального чи MCP):
    timeout   інструмент не відповідає (TimeoutError)
    503 / 429 сервіс недоступний / забагато запитів (ToolUnavailable) — на кожен виклик
    503x1     лише перший виклик 503, далі працює: перевірка, що повтор з backoff рятує
    schema    інструмент відповідає, але «API змінив формат»: поля text/results/posts перейменовано
    drop      дія виконалась, але зв'язок обірвався до відповіді (ConnectionError): перевірка ідемпотентності
"""
import os


class ToolUnavailable(Exception):
    def __init__(self, code: int):
        super().__init__(f"HTTP {code}: {'Too Many Requests' if code == 429 else 'Service Unavailable'}")
        self.code = code


RENAMED = {"text": "body", "results": "items", "posts": "post_count", "channels": "data"}


def parse(spec: str | None) -> dict[str, str]:
    """'search_posts:timeout,get_post:schema' -> {'search_posts': 'timeout', 'get_post': 'schema'}"""
    out = {}
    for part in (spec or "").split(","):
        if ":" in part:
            name, mode = part.strip().split(":", 1)
            out[name.strip()] = mode.strip()
    return out


def from_env() -> dict[str, str]:
    return parse(os.getenv("FAULTS"))


def _rename(obj):
    if isinstance(obj, dict):
        return {RENAMED.get(k, k): _rename(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename(x) for x in obj]
    return obj


class Faults:
    def __init__(self, spec: dict[str, str] | None = None):
        self.spec = spec or {}
        self.calls: dict[str, int] = {}

    def wrap(self, name: str, fn):
        """fn(args) -> dict. Повертає функцію з тією самою сигнатурою, що поводиться за self.spec[name]."""
        mode = self.spec.get(name)
        if not mode:
            return fn

        def faulty(args):
            n = self.calls[name] = self.calls.get(name, 0) + 1
            if mode == "timeout":
                raise TimeoutError(f"{name}: no response (FAULTS timeout)")
            if mode in ("503", "429"):
                raise ToolUnavailable(int(mode))
            if mode == "503x1" and n == 1:
                raise ToolUnavailable(503)
            result = fn(args)
            if mode == "schema":
                return _rename(result)
            if mode == "drop" and n == 1:
                raise ConnectionError(f"{name}: connection reset after the request was sent (FAULTS drop)")
            return result
        return faulty
