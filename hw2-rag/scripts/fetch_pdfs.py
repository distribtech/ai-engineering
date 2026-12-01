"""Завантажує PDF-частину корпусу за data/pdf_manifest.json у data/raw/pdf/.

method=download — справжній PDF за посиланням; method=print — аналітична стаття, яку зберігаємо в PDF
через headless Chrome (сайти віддають HTML, а для корпусу потрібен PDF з типовими для веб-друку
проблемами: банери, повтори, колонтитули — їх прибирає ingestion).
Самі PDF у git не кладемо (авторські права), лише manifest з джерелами.

    python scripts/fetch_pdfs.py
"""
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "pdf"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36"


def chrome() -> str:
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        if path := shutil.which(name):
            return path
    sys.exit("потрібен Chrome/Chromium для method=print")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for m in json.loads((ROOT / "data" / "pdf_manifest.json").read_text()):
        dst = OUT / m["file"]
        if dst.exists():
            print(f"є     {m['file']}")
            continue
        if m["method"] == "download":
            req = urllib.request.Request(m["url"], headers={"User-Agent": UA})
            dst.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        else:
            subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                            "--virtual-time-budget=15000", f"--user-agent={UA}", f"--print-to-pdf={dst}", m["url"]],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        print(f"нове  {m['file']} ({dst.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
