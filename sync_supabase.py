import datetime as dt
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from supabase import Client, create_client

EXTRACTED_DIR = Path("extracted")
ANALYZED_DIR = Path("analyzed")

DEFAULT_SYMBOL = "TPL.N0000"


def get_client() -> tuple[Client, str, str]:
    url = (os.environ.get("SUPABASE_URL") or "").strip().rstrip("/")
    key = (os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or os.environ.get("SUPABASE_KEY") or "").strip()
    if not url or not key:
        raise RuntimeError("Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY before running sync_supabase.py")
    return create_client(url, key), url, key


def fetch_tracked_symbols(url: str, key: str) -> list[str]:
    """Fetch all symbols already registered in Supabase `companies`, plus any analyzed JSONs."""
    symbols: list[str] = []
    seen: set[str] = set()

    def add_sym(raw: str | None) -> None:
        if not raw:
            return
        norm = raw.strip().upper()
        if not norm or norm in seen:
            return
        seen.add(norm)
        symbols.append(norm)

    req = urllib.request.Request(
        f"{url}/rest/v1/companies?select=symbol",
        headers={
            "apikey": key,
            "Authorization": f"Bearer {key}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            rows = json.loads(resp.read().decode("utf-8"))
            for row in rows:
                add_sym(row.get("symbol"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"[WARN] Could not read companies from Supabase: {exc}")

    # Also include any newly analyzed companies on disk not yet in `companies`
    if ANALYZED_DIR.exists():
        for path in sorted(ANALYZED_DIR.glob("*_analysis.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                sym = payload.get("symbol")
                if sym:
                    add_sym(sym)
                    continue
            except (OSError, json.JSONDecodeError):
                pass
            short = path.stem.replace("_analysis", "").upper()
            if not any(s.startswith(f"{short}.") for s in seen):
                add_sym(f"{short}.N0000")

    return symbols


def resolve_analysis_path(symbol: str) -> Path | None:
    short_code = symbol.split(".")[0]
    candidates = [
        ANALYZED_DIR / f"{symbol}_analysis.json",
        ANALYZED_DIR / f"{short_code}_analysis.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def resolve_financials_path(symbol: str) -> Path | None:
    short_code = symbol.split(".")[0]
    candidates = [
        EXTRACTED_DIR / f"{symbol}_financials.json",
        EXTRACTED_DIR / f"{short_code}_financials.json",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _to_float(val) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
        return num if num == num else None  # reject NaN
    except (TypeError, ValueError):
        return None


def compute_dividend_metrics(
    ana: dict,
    series_rows: list[dict],
    stmt_rows: list[dict],
    market_price: float | None,
    ttm_eps: float | None,
) -> tuple[float | None, float | None, float | None]:
    """Return (dps_ttm, dividend_yield_pct, dividend_payout_pct) using best available source."""
    ratios = ana.get("ratios") or {}

    dps_ttm = _to_float(
        ana.get("dps_ttm")
        if ana.get("dps_ttm") is not None
        else ratios.get("dps_ttm")
    )

    if dps_ttm is None:
        annual_dps = [
            _to_float(r.get("dps_per_share"))
            for r in series_rows
            if _to_float(r.get("dps_per_share")) is not None
        ]
        if annual_dps:
            dps_ttm = annual_dps[-1]

    if dps_ttm is None:
        stmt_dps = [
            _to_float(r.get("dps_per_share"))
            for r in stmt_rows
            if _to_float(r.get("dps_per_share")) is not None
        ]
        if stmt_dps:
            dps_ttm = stmt_dps[-1]

    dividend_yield_pct = _to_float(
        ana.get("dividend_yield_pct")
        if ana.get("dividend_yield_pct") is not None
        else ratios.get("dividend_yield_pct")
    )
    if dividend_yield_pct is None and dps_ttm is not None and market_price and market_price > 0:
        dividend_yield_pct = round((dps_ttm / market_price) * 100.0, 2)

    dividend_payout_pct = _to_float(
        ana.get("dividend_payout_pct")
        if ana.get("dividend_payout_pct") is not None
        else ratios.get("dividend_payout_pct")
    )
    if dividend_payout_pct is None and dps_ttm is not None and ttm_eps and ttm_eps > 0:
        dividend_payout_pct = round((dps_ttm / ttm_eps) * 100.0, 2)

    return dps_ttm, dividend_yield_pct, dividend_payout_pct


def sync_company(supabase: Client, symbol: str) -> bool:
    symbol = symbol.upper().strip()
    short_code = symbol.split(".")[0]

    ana_path = resolve_analysis_path(symbol)
    if not ana_path:
        print(f"[SKIP] {symbol}: missing analysis JSON in {ANALYZED_DIR}. Run engine_cse.py first.")
        return False

    fin_path = resolve_financials_path(symbol)
    ana = json.loads(ana_path.read_text(encoding="utf-8"))
    fin = json.loads(fin_path.read_text(encoding="utf-8")) if fin_path else {}

    canonical_symbol = (ana.get("symbol") or symbol).upper().strip()
    sector = (ana.get("sector") or "DEFAULT").upper().strip()

    # 1. Upsert company
    supabase.table("companies").upsert(
        {
            "symbol": canonical_symbol,
            "short_code": short_code,
            "sector": sector,
        },
        on_conflict="symbol",
    ).execute()

    # 2. Upsert financial statements (deduplicated by primary key)
    stmt_map: dict[tuple, dict] = {}
    for s in fin.get("statements", []):
        if not s.get("period_end"):
            continue
        period_months = s.get("period_months")
        if period_months is None:
            continue
        row = {
            "symbol": canonical_symbol,
            "period_end": s["period_end"],
            "period_months": period_months,
            "report_type": s.get("report_type") or ("ANNUAL" if period_months == 12 else "INTERIM"),
            "revenue": s.get("revenue"),
            "operating_profit_ebit": s.get("operating_profit_ebit"),
            "finance_costs": s.get("finance_costs"),
            "lease_interest_expense": s.get("lease_interest_expense"),
            "profit_after_tax_group": s.get("profit_after_tax_group"),
            "pat_equity_holders": s.get("pat_equity_holders"),
            "basic_eps_cumulative": s.get("basic_eps_cumulative"),
            "dps_per_share": s.get("dps_per_share"),
            "total_assets": s.get("total_assets"),
            "total_equity": s.get("total_equity"),
            "equity_attributable_to_owners": s.get("equity_attributable_to_owners"),
            "total_debt": s.get("total_debt"),
            "current_assets": s.get("current_assets"),
            "current_liabilities": s.get("current_liabilities"),
            "nav_per_share": s.get("nav_per_share"),
            "operating_cash_flow": s.get("operating_cash_flow"),
            "field_development_expenditure": s.get("field_development_expenditure"),
            "ppe_purchase": s.get("ppe_purchase"),
            "capex_total": s.get("capex_total"),
            "implied_shares": s.get("implied_shares"),
            "is_scanned_or_low_confidence": bool(s.get("is_scanned_or_low_confidence", False)),
            "source_file": s.get("source_file"),
        }
        stmt_map[(row["symbol"], row["period_end"], row["period_months"])] = row

    stmt_rows = list(stmt_map.values())
    if stmt_rows:
        supabase.table("financial_statements").upsert(
            stmt_rows, on_conflict="symbol,period_end,period_months"
        ).execute()

    # 3. Upsert 5-year summary rows (deduplicated by primary key)
    series_map: dict[tuple, dict] = {}
    for row in ana.get("series_5y", []):
        if not row.get("period_end"):
            continue
        item = {
            "symbol": canonical_symbol,
            "period_end": row["period_end"],
            "fiscal_year": row.get("fiscal_year") or row["period_end"][:4],
            "revenue": row.get("revenue"),
            "pat_equity_holders": row.get("pat_equity_holders"),
            "equity_attributable_to_owners": row.get("equity_attributable_to_owners"),
            "basic_eps_cumulative": row.get("basic_eps_cumulative"),
            "dps_per_share": row.get("dps_per_share"),
            "yoy_pct": row.get("yoy_pct", {}),
            "source_table": ana.get("growth_5y_source"),
        }
        series_map[(item["symbol"], item["period_end"])] = item

    series_rows = sorted(list(series_map.values()), key=lambda r: r["period_end"])
    if series_rows:
        supabase.table("annual_summary_5y").upsert(
            series_rows, on_conflict="symbol,period_end"
        ).execute()

    # 4. Upsert daily valuation snapshot (tolerates market_price = None on non-traded days)
    today_lk = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")
    ratios = ana.get("ratios", {})
    market_price = _to_float(ana.get("market_price"))
    ttm_eps = _to_float(ana.get("ttm_eps"))
    dps_ttm, dividend_yield_pct, dividend_payout_pct = compute_dividend_metrics(
        ana=ana,
        series_rows=series_rows,
        stmt_rows=stmt_rows,
        market_price=market_price,
        ttm_eps=ttm_eps,
    )

    supabase.table("daily_valuations").upsert(
        {
            "symbol": canonical_symbol,
            "as_of_date": today_lk,
            "symbol_matched_in_csv": ana.get("symbol_matched_in_csv"),
            "as_of_financials": ana.get("as_of_financials"),
            "market_price": market_price,
            "ttm_eps": ttm_eps,
            "nav_per_share": ana.get("nav_per_share"),
            "dps_ttm": dps_ttm,
            "dividend_yield_pct": dividend_yield_pct,
            "dividend_payout_pct": dividend_payout_pct,
            "pe": ratios.get("pe"),
            "pbv": ratios.get("pbv"),
            "roe_pct": ratios.get("roe_pct"),
            "roa_pct": ratios.get("roa_pct"),
            "debt_to_equity": ratios.get("debt_to_equity"),
            "current_ratio": ratios.get("current_ratio"),
            "fcf_per_share": ratios.get("fcf_per_share"),
            "ttm_flows_lkr": ana.get("ttm_flows_lkr", {}),
            "color_tiers": ana.get("color_tiers", {}),
            "growth_5y": ana.get("growth_5y", {}),
            "bar_charts": ana.get("bar_charts", {}),
        },
        on_conflict="symbol,as_of_date",
    ).execute()

    print(
        f"[SYNCED] {canonical_symbol} ({sector}): {len(stmt_rows)} statements, "
        f"{len(series_rows)} 5Y rows, price={market_price}, dy={dividend_yield_pct}%, "
        f"payout={dividend_payout_pct}% for {today_lk}"
    )
    return True


def main():
    supabase, url, key = get_client()

    if len(sys.argv) > 1:
        symbols = [s.strip().upper() for s in sys.argv[1:] if s.strip()]
    else:
        symbols = fetch_tracked_symbols(url, key)
        if not symbols:
            symbols = [DEFAULT_SYMBOL]

    synced = 0
    for sym in symbols:
        if sync_company(supabase, sym):
            synced += 1

    print(f"[DONE] Synced {synced}/{len(symbols)} companies.")


if __name__ == "__main__":
    main()
