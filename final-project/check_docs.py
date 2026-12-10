"""Перевірка документації фінального проєкту (запускає CI, працює й локально: python check_docs.py).

1. Відносні посилання в *.md цієї папки ведуть на наявні файли.
2. Функції, класи й тести, названі в PIPELINE.md і у вкладці «Пайплайн» (hw4-api/radar_api/pipeline.py), справді є
   в коді — щоб схема не застаріла непомітно.
3. Конфіг Collector: валідний JSON, у кожного каналу сторона hostile або friendly.
"""
import ast
import json
import os
import re
import sys
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODE_DIRS = ["hw1-extraction", "hw2-rag", "hw3-agent", "hw4-api", "tools/tg-collector"]
SKIP_PARTS = {".venv", "node_modules", "__pycache__", "output", ".git"}


def links() -> list[str]:
    errors = []
    for md in sorted(HERE.glob("*.md")):
        text = re.sub(r"```.*?```", "", md.read_text(encoding="utf-8"), flags=re.S)
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if re.match(r"[a-z]+:", target) or target.startswith("#"):
                continue
            path = (md.parent / target.split("#")[0]).resolve()
            if not path.exists():
                errors.append(f"{md.name}: посилання на неіснуючий файл {target}")
    return errors


@cache
def all_py() -> tuple[Path, ...]:
    """Усі *.py модулів курсу; .venv, кеші й output не обходимо взагалі (os.walk з відсіканням)."""
    out = []
    for d in CODE_DIRS:
        for top, dirs, files in os.walk(ROOT / d):
            dirs[:] = [x for x in dirs if x not in SKIP_PARTS and not x.startswith(".")]
            out += [Path(top) / f for f in files if f.endswith(".py")]
    return tuple(out)


def py_files(scope: str) -> list[Path]:
    """Файли коду за згадкою з таблиці: шлях (hw2-rag/src/tg_rag, hw4-api/radar_api/feed.py) або ім'я модуля (judge.py)."""
    out = []
    for py in all_py():
        rel = str(py.relative_to(ROOT))
        if rel == scope or rel.startswith(scope.rstrip("/") + "/") or ("/" not in scope and py.name == scope):
            out.append(py)
    return out


@cache
def names_in(py: Path) -> frozenset[str]:
    try:
        tree = ast.parse(py.read_text(encoding="utf-8"))
    except SyntaxError as e:
        raise SystemExit(f"синтаксична помилка: {py}: {e}") from e
    return frozenset(n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))


def defined(files: list[Path]) -> set[str]:
    return set().union(*(names_in(py) for py in files))


ALL = [str(d) for d in CODE_DIRS]
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# слова з крапкою, що не є «модуль.функція»: файли, версії, домени
NOT_CODE = re.compile(r"\.(py|md|json|jsonl|txt|html|db|yml|yaml|ru|me)$|^\d|^t\.me")


def names_exist() -> list[str]:
    """Кожен рядок таблиці PIPELINE.md: імена в бектиках мають бути визначені в модулях, названих у тому ж рядку
    (тести — у будь-яких тестах). У схемі mermaid «модуль.Ім'я» має бути в модуль.py."""
    text = (HERE / "PIPELINE.md").read_text(encoding="utf-8")
    errors, checked = [], 0
    for line in text.splitlines():
        if not line.startswith("|") or line.startswith("|---"):
            continue
        toks = re.findall(r"`([^`]+)`", line)
        scopes = [t for t in toks if t.endswith(".py") or "/" in t or (ROOT / t).is_dir()]
        files = [f for sc in scopes for f in py_files(sc)]
        scope_names = defined(files) if files else set()
        for t in toks:
            if not IDENT.fullmatch(t):
                continue
            checked += 1
            where = [f for d in ALL for f in py_files(d) if "tests" in f.parts] if t.startswith("test_") else files
            if not where:
                errors.append(f"PIPELINE.md: у рядку з {t} не названо модуля з кодом")
            elif t not in (scope_names if where is files else defined(where)):
                errors.append(f"PIPELINE.md: {t} немає в {', '.join(scopes) or 'тестах'}")
    for mod, name in set(re.findall(r"(?<![\w/.-])([a-z][a-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)(?![\w/-])", text)):
        if NOT_CODE.search(f"{mod}.{name}"):
            continue
        checked += 1
        if name not in defined(py_files(f"{mod}.py")):
            errors.append(f"PIPELINE.md: {mod}.{name} — немає {name} у {mod}.py")
    print(f"PIPELINE.md: перевірено {checked} імен")
    return errors


def ui_pipeline() -> list[str]:
    """Вкладка «Пайплайн» (hw4-api/radar_api/pipeline.py): funcs — у файлах modules етапу, тести з check — у тестах."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("pipeline", ROOT / "hw4-api/radar_api/pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tests = defined([f for f in all_py() if "tests" in f.parts])
    errors, checked = [], 0
    for st in mod.STAGES:
        files = [f for m in st["modules"] for f in py_files(m)]
        if not files:
            errors.append(f"pipeline.py: етап {st['id']}: модулів {st['modules']} немає")
            continue
        names = defined(files)
        for f in st["funcs"]:
            checked += 1
            if f not in names:
                errors.append(f"pipeline.py: етап {st['id']}: {f} немає в {', '.join(st['modules'])}")
        for t in re.findall(r"test_\w+", st["check"]):
            checked += 1
            if t not in tests:
                errors.append(f"pipeline.py: етап {st['id']}: тесту {t} немає")
    print(f"pipeline.py (вкладка «Пайплайн»): перевірено {checked} імен")
    return errors


def collector_config() -> list[str]:
    cfg = json.loads((ROOT / "tools/tg-collector/config.json").read_text(encoding="utf-8"))
    bad = [c.get("username") for c in cfg["channels"] if c.get("side") not in ("hostile", "friendly")]
    return [f"config.json: канали без сторони hostile/friendly: {bad}"] if bad else []


if __name__ == "__main__":
    errors = links() + names_exist() + ui_pipeline() + collector_config()
    for e in errors:
        print("✗", e)
    print(f"{len(errors)} помилок" if errors else "усе гаразд")
    sys.exit(1 if errors else 0)
