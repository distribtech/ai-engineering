"""Локальні моделі (Ollama на GPU): список, завантаження й вивантаження з інтерфейсу, вибір моделі для запиту.

Вибір моделі — рядок `auto` (OpenRouter → запасна gemma, як і раніше) або `local:<назва в Ollama>`. Локальна
модель — окремий FallbackLLM з одним провайдером `local`: без ціни ($0), без запасного варіанта, без кешу відповіді.
Кілька малих моделей можна тримати в GPU одночасно (32 ГБ: qwen3:8b ≈ 6 ГБ, gemma3:4b ≈ 4 ГБ + пошук ≈ 4 ГБ).
"""
import asyncio
import re
import subprocess

import httpx
from openai import AsyncOpenAI

from radar_api.llm import FallbackLLM, Provider

CHOICE = r"^(auto|local:[\w.\-/]+(:[\w.\-]+)?)$"
KEEP_ALIVE = "30m"           # завантажена з інтерфейсу модель лишається в GPU пів години після останнього запиту


class UnknownModel(ValueError):
    pass


class NoTools(ValueError):
    """Модель не вміє викликати інструменти (gemma3): годиться як суддя, але не для питань — агенту потрібен пошук."""


class LocalModels:
    def __init__(self, settings, on_event=None):
        self.settings = settings
        self.base = re.sub(r"/v1/?$", "", settings.fallback_url)
        self.on_event = on_event
        self._llms: dict[str, FallbackLLM] = {}
        self._caps: dict[str, list[str]] = {}

    async def capabilities(self, name: str) -> list[str]:
        if name not in self._caps:
            async with httpx.AsyncClient(timeout=10) as c:
                r = await c.post(self.base + "/api/show", json={"model": name})
                r.raise_for_status()
                self._caps[name] = r.json().get("capabilities") or []
        return self._caps[name]

    async def _get(self, path: str) -> dict:
        async with httpx.AsyncClient(timeout=5) as c:
            r = await c.get(self.base + path)
            r.raise_for_status()
            return r.json()

    async def installed(self) -> list[str]:
        return [m["name"] for m in (await self._get("/api/tags")).get("models", [])]

    async def list(self) -> dict:
        try:
            tags, ps = await asyncio.gather(self._get("/api/tags"), self._get("/api/ps"))
        except (httpx.HTTPError, OSError) as e:
            return {"ollama": False, "error": f"Ollama недоступна на {self.base}: {type(e).__name__}", "models": [], "gpu": gpu()}
        loaded = {m["name"]: m for m in ps.get("models", [])}
        caps = await asyncio.gather(*(self.capabilities(m["name"]) for m in tags.get("models", [])), return_exceptions=True)
        caps = {m["name"]: (c if isinstance(c, list) else []) for m, c in zip(tags.get("models", []), caps)}
        models = []
        hidden = 0
        for m in sorted(tags.get("models", []), key=lambda m: m.get("size", 0)):
            if "tools" not in caps.get(m["name"], []):     # без інструментів агент не шукає — у списку їх немає
                hidden += 1
                continue
            d, run = m.get("details", {}), loaded.get(m["name"])
            models.append({"id": "local:" + m["name"], "name": m["name"], "size_gb": round(m.get("size", 0) / 1e9, 1),
                           "params": d.get("parameter_size"), "quant": d.get("quantization_level"), "family": d.get("family"),
                           "tools": "tools" in caps.get(m["name"], []), "thinking": "thinking" in caps.get(m["name"], []),
                           "loaded": bool(run), "vram_gb": round(run.get("size_vram", 0) / 1e9, 1) if run else 0,
                           "on_cpu_pct": round(100 * (1 - run["size_vram"] / run["size"])) if run and run.get("size") else 0,
                           "until": run.get("expires_at") if run else None})
        return {"ollama": True, "models": models, "hidden_without_tools": hidden, "gpu": gpu()}

    async def _generate(self, name: str, keep_alive) -> None:
        async with httpx.AsyncClient(timeout=600) as c:   # завантаження 20-ГБ моделі з диска — до хвилини
            r = await c.post(self.base + "/api/generate", json={"model": name, "prompt": "", "keep_alive": keep_alive})
            r.raise_for_status()

    async def load(self, name: str) -> None:
        if name not in await self.installed():
            raise UnknownModel(name)
        await self._generate(name, KEEP_ALIVE)

    async def unload(self, name: str) -> None:
        await self._generate(name, 0)

    async def llm(self, choice: str | None, tools: bool = True) -> FallbackLLM | None:
        """None → модель за замовчуванням (auto). Невідома назва → UnknownModel, без інструментів при tools → NoTools."""
        if not choice or choice == "auto":
            return None
        name = choice.removeprefix("local:")
        if tools and name in await self.installed() and "tools" not in await self.capabilities(name):  # і для судді
            raise NoTools(name)
        if name not in self._llms:
            if name not in await self.installed():
                raise UnknownModel(name)
            s = self.settings
            p = Provider("local", AsyncOpenAI(base_url=s.fallback_url, api_key="ollama", timeout=s.fallback_timeout,
                                              max_retries=0), name, priced=False)
            llm = FallbackLLM([p], s.breaker_failures, s.breaker_seconds, s.llm_faults)
            if self.on_event:
                llm.on_event = self.on_event
            self._llms[name] = llm
        return self._llms[name]


def gpu() -> dict | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3).stdout.strip().splitlines()[0]
        name, used, total = [x.strip() for x in out.split(",")]
        return {"name": name, "used_gb": round(int(used) / 1024, 1), "total_gb": round(int(total) / 1024, 1)}
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return None
