"""Завантажує сирі HTML-сторінки t.me/s/<канал>?before=<id>.

Два режими:
  python scripts/fetch_html.py [канал ...]   — збір корпусу: межі id беремо з posts.jsonl TG Collector
                                               (../tools/tg-collector/output), йдемо сторінками назад до
                                               початку періоду з corpus.json;
  python scripts/fetch_html.py --from-manifest — відтворення корпусу на чистому checkout (CI): качаємо
                                               рівно ті сторінки, що записані в data/manifest.jsonl
                                               (source_pages), лише для ворожих каналів. Дружні в CI
                                               беруться вже замаскованими з data/processed/.
Сторінки зберігаються як є (data/raw/html/<канал>/before_<id>.html); очищення — в ingestion.
"""
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "corpus.json").read_text())
OUT = ROOT / "data" / "raw" / "html"
BASE_URL = "https://t.me/s/{channel}"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36"
_last = [0.0]


def get(url: str, retries: int = 4) -> str:
    for attempt in range(retries):
        time.sleep(max(0.0, 1.0 - (time.monotonic() - _last[0])))
        _last[0] = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            return urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
        except Exception as e:  # 429 і мережа: чекаємо довше
            print(f"  {url}: {e}, повтор {attempt + 1}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"не вдалося завантажити {url}")


def page_ids(html: str) -> list[int]:
    return [int(x) for x in re.findall(r'data-post="[^"/]+/(\d+)"', html)]


def period_ids(ch: dict) -> tuple[int | None, int | None]:
    collector = (ROOT / CFG["collector_output"]).resolve()
    lo = hi = None
    for line in open(collector / ch["folder"] / ch["username"] / "posts.jsonl"):
        d = json.loads(line)
        if CFG["period"]["from"] <= (d.get("date") or "")[:10] <= CFG["period"]["to"]:
            lo = d["id"] if lo is None else min(lo, d["id"])
            hi = d["id"] if hi is None else max(hi, d["id"])
    return lo, hi


def fetch_channel(ch: dict) -> int:
    name = ch["username"]
    lo, hi = period_ids(ch)
    if lo is None:
        print(f"@{name}: у періоді постів немає")
        return 0
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    before, pages = hi + 1, 0
    while True:
        path = out / f"before_{before}.html"
        html = path.read_text() if path.exists() else get(BASE_URL.format(channel=name) + f"?before={before}")
        path.write_text(html)
        pages += 1
        ids = [i for i in page_ids(html) if i < before]
        if not ids or min(ids) <= lo:
            break
        before = min(ids)
    print(f"@{name}: id {lo}..{hi}, сторінок {pages}")
    return pages


def from_manifest() -> int:
    n = 0
    for line in (ROOT / "data" / "manifest.jsonl").read_text().splitlines():
        m = json.loads(line)
        if m["side"] != "hostile" or (ROOT / m["path"]).exists():  # документ уже в git
            continue
        for page in m["source_pages"]:
            path = OUT / m["channel"] / page
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            before = page.removeprefix("before_").removesuffix(".html")
            path.write_text(get(BASE_URL.format(channel=m["channel"]) + f"?before={before}"))
            n += 1
    print(f"завантажено сторінок: {n}")
    return n


def main() -> None:
    if "--from-manifest" in sys.argv:
        from_manifest()
        return
    only = set(sys.argv[1:])
    total = sum(fetch_channel(ch) for ch in CFG["channels"] if not only or ch["username"] in only)
    print(f"готово, сторінок: {total}")


if __name__ == "__main__":
    main()
