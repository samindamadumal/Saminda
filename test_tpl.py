import re
import sys
from pathlib import Path
from urllib.parse import urljoin
import requests

API_URL = "https://www.cse.lk/api/financials"
CDN_BASE = "https://cdn.cse.lk/"

DEFAULT_SYMBOL = "TPL.N0000"


def safe_filename(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return f"{clean[:80]}.pdf"


def sort_latest_first(items: list[dict]) -> list[dict]:
    def key_fn(item):
        return (
            item.get("authorizedDate")
            or item.get("uploadedDate")
            or item.get("manualDate")
            or 0
        )
    return sorted(items, key=key_fn, reverse=True)


def download_item(item: dict, prefix: str, out_dir: Path, headers: dict):
    rel_path = (item.get("path") or "").strip()
    if not rel_path:
        print(f"[SKIP] Missing path for {prefix}: {item}")
        return

    pdf_url = rel_path if rel_path.startswith("http") else urljoin(CDN_BASE, rel_path.lstrip("/"))
    title = item.get("fileText") or f"id_{item.get('id', 'report')}"
    dest = out_dir / f"{prefix}_{safe_filename(title)}"

    if dest.exists() and dest.stat().st_size > 0:
        print(f"[EXISTS] {dest.name}")
        return

    r = requests.get(
        pdf_url,
        headers={"User-Agent": headers["User-Agent"], "Referer": "https://www.cse.lk/"},
        timeout=60,
    )
    r.raise_for_status()

    if not r.content.startswith(b"%PDF"):
        print(f"[WARN] Not a PDF ({pdf_url}): {r.content[:120]}")
        return

    dest.write_bytes(r.content)
    print(f"[DOWNLOADED] {dest.name} ({len(r.content) // 1024} KB)")


def download_company(symbol: str, annual_count: int = 1, quarterly_count: int = 6):
    symbol = symbol.upper().strip()
    short_code = symbol.split(".")[0]
    out_dir = Path("downloads") / short_code
    out_dir.mkdir(parents=True, exist_ok=True)

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": f"https://www.cse.lk/company-profile?symbol={symbol}",
        "Origin": "https://www.cse.lk",
    }

    print(f"Fetching CSE financials for {symbol}...")
    resp = requests.post(API_URL, data={"symbol": symbol}, headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    annual_items = sort_latest_first(data.get("infoAnnualData") or [])
    quarterly_items = sort_latest_first(data.get("infoQuarterlyData") or [])

    print(f"Found {len(annual_items)} annual, {len(quarterly_items)} quarterly records")

    # Latest 1 Annual Report
    for i, item in enumerate(annual_items[:annual_count], start=1):
        download_item(item, f"ANNUAL_{i}", out_dir, headers)

    # Latest 6 Quarterly/Interim Reports (guarantees latest interim + prior-year same interim)
    for i, item in enumerate(quarterly_items[:quarterly_count], start=1):
        download_item(item, f"Q_LATEST_{i}", out_dir, headers)


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SYMBOL
    download_company(target)