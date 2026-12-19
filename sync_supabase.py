import datetime as dt
import json
import os
import sys
from pathlib import Path
from supabase import create_client, Client

EXTRACTED_DIR = Path("extracted")
ANALYZED_DIR = Path("analyzed")

DEFAULT_SYMBOL = "TPL.N0000"


def get_client() -> Client:
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or os.environ.get("SUPABASE_KEY")
    if not url or not key:
        raise RuntimeError("Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY before running sync_supabase.py")
    return create_client(url, key)


def sync_company(supabase: Client, symbol: str):
    symbol = symbol.upper().strip()
    short_code = symbol.split(".")[0]

    fin_path = EXTRACTED_DIR / f"{short_code}_financials.json"
    ana_path = ANALYZED_DIR / f"{short_code}_analysis.json"

    if not ana_path.exists():
        raise FileNotFoundError(f"Missing {ana_path}. Run engine_cse.py first.")

    ana = json.loads(ana_path.read_text(encoding="utf-8"))
    fin = json.loads(fin_path.read_text(encoding="utf-8")) if fin_path.exists() else {}

    # 1. Upsert company
    supabase.table("companies").upsert(
        {
            "symbol": symbol,
            "short_code": short_code,
            "sector": ana.get("sector", "DEFAULT"),
        },
        on_conflict="symbol",
    ).execute()

    # 2. Upsert financial statements (deduplicated by primary key)
    stmt_map: dict[tuple, dict] = {}
    for s in fin.get("statements", []):
        if not s.get("period_end"):
            continue
        row = {
            "symbol": symbol,
            "period_end": s["period_end"],
            "period_months": s["period_months"],
            "report_type": s["report_type"],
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
            "symbol": symbol,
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

    series_rows = list(series_map.values())
    if series_rows:
        supabase.table("annual_summary_5y").upsert(
            series_rows, on_conflict="symbol,period_end"
        ).execute()

    # 4. Upsert daily valuation snapshot
    today_lk = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d")
    ratios = ana.get("ratios", {})
    supabase.table("daily_valuations").upsert(
        {
            "symbol": symbol,
            "as_of_date": today_lk,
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
            "ttm_flows_lkr": ana.get("ttm_flows_lkr", {}),
            "color_tiers": ana.get("color_tiers", {}),
            "growth_5y": ana.get("growth_5y", {}),
            "bar_charts": ana.get("bar_charts", {}),
        },
        on_conflict="symbol,as_of_date",
    ).execute()

    print(f"[SYNCED] {symbol}: {len(stmt_rows)} statements, {len(series_rows)} 5Y rows, valuation for {today_lk}")


def main():
    symbols = sys.argv[1:] if len(sys.argv) > 1 else [DEFAULT_SYMBOL]
    supabase = get_client()
    for sym in symbols:
        sync_company(supabase, sym)


if __name__ == "__main__":
    main()