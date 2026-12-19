import csv
import datetime as dt
import io
from pathlib import Path
from zoneinfo import ZoneInfo
import requests

TRADE_SUMMARY_URL = "https://www.cse.lk/api/tradeSummary"
CSV_EXPORT_URL = "https://www.cse.lk/api/tradeSummaryCsv"

DATA_DIR = Path("data") / "trade_summaries"
DATA_DIR.mkdir(parents=True, exist_ok=True)
LATEST_CSV = Path("trade_summary.csv")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://www.cse.lk/trade-summary",
    "Origin": "https://www.cse.lk",
    "Accept": "application/json, text/csv, */*",
}


def try_csv_endpoint() -> str | None:
    r = requests.get(CSV_EXPORT_URL, headers=HEADERS, timeout=30)
    if r.status_code == 200 and "symbol" in r.text.lower() and "," in r.text:
        return r.text
    return None


def try_json_to_csv() -> str | None:
    r = requests.post(TRADE_SUMMARY_URL, headers=HEADERS, timeout=30)
    r.raise_for_status()
    payload = r.json()
    rows = (
        payload.get("reqTradeSummery")
        or payload.get("tradeSummary")
        or payload.get("data")
        or (payload if isinstance(payload, list) else [])
    )
    if not rows:
        return None

    fieldnames = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def main():
    today_lk = dt.datetime.now(ZoneInfo("Asia/Colombo")).strftime("%Y-%m-%d")
    csv_text = try_csv_endpoint() or try_json_to_csv()

    if not csv_text:
        print(f"[SKIP] No CSE trade summary rows returned for {today_lk} (holiday or pre-close).")
        return

    dated_path = DATA_DIR / f"{today_lk}.csv"
    dated_path.write_text(csv_text, encoding="utf-8-sig")
    LATEST_CSV.write_text(csv_text, encoding="utf-8-sig")
    print(f"[SAVED] {dated_path} and {LATEST_CSV}")


if __name__ == "__main__":
    main()