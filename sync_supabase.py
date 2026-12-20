import datetime as dt
import json
import os
import sys
from pathlib import Path
from supabase import Client, create_client

EXTRACTED_DIR = Path("extracted")
ANALYZED_DIR = Path("analyzed")

DEFAULT_SYMBOL = "TPL.N0000"
LK_TZ = dt.timezone(dt.timedelta(hours=5, minutes=30))
UPSERT_BATCH_SIZE = 200


def get_client() -> Client:
    url = (os.environ.get("SUPABASE_URL") or "").strip()
    key = (
        os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
        or os.environ.get("SUPABASE_KEY")
        or ""
    ).strip()
    if not url or not key:
        raise RuntimeError(
            "Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY before running sync_supabase.py"
        )
    return create_client(url, key)


def _chunked(rows: list[dict], size: int = UPSERT_BATCH_SIZE):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def _resolve_sector(supabase: Client, symbol: str, ana_sector: str | None) -> str:
    candidate = (ana_sector or "").strip().upper()
    if candidate and candidate != "DEFAULT":
        return candidate

    try:
        res = (
            supabase.table("companies")
            .select("sector")
            .eq("symbol", symbol)
            .limit(1)
            .execute()
        )
        if res.data:
            existing = (res.data[0].get("sector") or "").strip().upper()
            if existing and existing != "DEFAULT":
                return existing
    except Exception:
        pass

    return candidate or "DEFAULT"


def _discover_symbols(supabase: Client) -> list[str]:
    symbols: list[str] = []
    seen: set[str] = set()

    try:
        res = supabase.table("companies").select("symbol").execute()
        for row in res.data or []:
            sym = (row.get("symbol") or "").strip().upper()
            if sym and sym not in seen:
                seen.add(sym)
                symbols.append(sym)
    except Exception:
        pass

    if ANALYZED_DIR.exists():
        for path in sorted(ANALYZED_DIR.glob("*_analysis.json")):
            short = path.stem.replace("_analysis", "").strip().upper()
            if not short:
                continue
            # Prefer an already-tracked symbol with matching short code (e.g. SAMP.N000 or SAMP.N0000)
            matched = [s for s in symbols if s.split(".")[0] == short]
            if not matched:
                sym = f"{short}.N0000"
                if sym not in seen:
                    seen.add(sym)
                    symbols.append(sym)

    return symbols or [DEFAULT_SYMBOL]


def sync_company(supabase: Client, symbol: str) -> None:
    symbol = symbol.upper().strip()
    short_code = symbol.split(".")[0]

    fin_path = EXTRACTED_DIR / f"{short_code}_financials.json"
    ana_path = ANALYZED_DIR / f"{short_code}_analysis.json"

    if not ana_path.exists():
        raise FileNotFoundError(f"Missing {ana_path}. Run engine_cse.py first.")

    ana = json.loads(ana_path.read_text(encoding="utf-8"))
    fin = json.loads(fin_path.read_text(encoding="utf-8")) if fin_path.exists() else {}

    resolved_sector = _resolve_sector(supabase, symbol, ana.get("sector"))

    # 1. Upsert company
    supabase.table("companies").upsert(
        {
            "symbol": symbol,
            "short_code": short_code,
            "sector": resolved_sector,
        },
        on_conflict="symbol",
    ).execute()

    # 2. Upsert financial statements (deduplicated by primary key)
    stmt_map: dict[tuple, dict] = {}
    for s in fin.get("statements") or []:
        period_end = s.get("period_end")
        period_months = s.get("period_months")
        if not period_end or period_months is None:
            continue
        row = {
            "symbol": symbol,
            "period_end": period_end,
            "period_months": period_months,
            "report_type": s.get("report_type"),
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
            "is_scanned_or_low_confidence": bool(
                s.get("is_scanned_or_low_confidence", False)
            ),
            "source_file": s.get("source_file"),
        }
        stmt_map[(row["symbol"], row["period_end"], row["period_months"])] = row

    stmt_rows = list(stmt_map.values())
    for batch in _chunked(stmt_rows):
        supabase.table("financial_statements").upsert(
            batch, on_conflict="symbol,period_end,period_months"
        ).execute()

    # 3. Upsert 5-year summary rows (deduplicated by primary key)
    series_map: dict[tuple, dict] = {}
    for row in ana.get("series_5y") or []:
        period_end = row.get("period_end")
        if not period_end:
            continue
        item = {
            "symbol": symbol,
            "period_end": period_end,
            "fiscal_year": row.get("fiscal_year") or str(period_end)[:4],
            "revenue": row.get("revenue"),
            "pat_equity_holders": row.get("pat_equity_holders"),
            "equity_attributable_to_owners": row.get("equity_attributable_to_owners"),
            "basic_eps_cumulative": row.get("basic_eps_cumulative"),
            "dps_per_share": row.get("dps_per_share"),
            "yoy_pct": row.get("yoy_pct") if isinstance(row.get("yoy_pct"), dict) else {},
            "source_table": ana.get("growth_5y_source"),
        }
        series_map[(item["symbol"], item["period_end"])] = item

    series_rows = list(series_map.values())
    for batch in _chunked(series_rows):
        supabase.table("annual_summary_5y").upsert(
            batch, on_conflict="symbol,period_end"
        ).execute()

    # 4. Upsert daily valuation snapshot
    today_lk = dt.datetime.now(LK_TZ).strftime("%Y-%m-%d")
    as_of_date = str(ana.get("as_of_date") or today_lk)[:10]
    ratios = ana.get("ratios") if isinstance(ana.get("ratios"), dict) else {}

    supabase.table("daily_valuations").upsert(
        {
            "symbol": symbol,
            "as_of_date": as_of_date,
            "symbol_matched_in_csv": ana.get("symbol_matched_in_csv"),
            "as_of_financials": ana.get("as_of_financials"),
            "market_price": ana.get("market_price"),
            "ttm_eps": ana.get("ttm_eps"),
            "nav_per_share": ana.get("nav_per_share"),
            "pe": ratios.get("pe"),
            "pbv": ratios.get("pbv"),
            "roe_pct": ratios.get("roe_pct"),
            "roa_pct": ratios.get("roa_pct"),
            "debt_to_equity": ratios.get("debt_to_equity"),
            "current_ratio": ratios.get("current_ratio"),
            "fcf_per_share": ratios.get("fcf_per_share"),
            "ttm_flows_lkr": (
                ana.get("ttm_flows_lkr")
                if isinstance(ana.get("ttm_flows_lkr"), dict)
                else {}
            ),
            "color_tiers": (
                ana.get("color_tiers")
                if isinstance(ana.get("color_tiers"), dict)
                else {}
            ),
            "growth_5y": (
                ana.get("growth_5y") if isinstance(ana.get("growth_5y"), dict) else {}
            ),
            "bar_charts": (
                ana.get("bar_charts")
                if isinstance(ana.get("bar_charts"), dict)
                else {}
            ),
        },
        on_conflict="symbol,as_of_date",
    ).execute()

    print(
        f"[SYNCED] {symbol} ({resolved_sector}): {len(stmt_rows)} statements, "
        f"{len(series_rows)} 5Y rows, valuation for {as_of_date}"
    )


def main() -> None:
    supabase = get_client()
    symbols = (
        [s.strip().upper() for s in sys.argv[1:] if s.strip()]
        if len(sys.argv) > 1
        else _discover_symbols(supabase)
    )

    failures = 0
    for sym in symbols:
        try:
            sync_company(supabase, sym)
        except Exception as exc:
            failures += 1
            print(f"[ERROR] Failed syncing {sym}: {exc}", file=sys.stderr)

    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
