import csv
import json
import sys
from pathlib import Path

EXTRACTED_DIR = Path("extracted")
DATA_DIR = Path("data")
OUTPUT_DIR = Path("analyzed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_SYMBOL = "TPL.N0000"
DEFAULT_SECTOR = "PLANTATION"  # PLANTATION | MANUFACTURING | BANKING | DEFAULT

# Sector-aware ratio thresholds: (good_edge, warn_edge, lower_is_better)
SECTOR_THRESHOLDS = {
    "PLANTATION": {
        "pe": (6.0, 12.0, True),
        "pbv": (0.8, 1.5, True),
        "roe_pct": (15.0, 8.0, False),
        "roa_pct": (8.0, 4.0, False),
        "debt_to_equity": (0.3, 0.8, True),
        "current_ratio": (1.5, 1.0, False),
        "fcf_per_share": (15.0, 5.0, False),
    },
    "MANUFACTURING": {
        "pe": (8.0, 15.0, True),
        "pbv": (1.0, 2.0, True),
        "roe_pct": (15.0, 8.0, False),
        "roa_pct": (8.0, 4.0, False),
        "debt_to_equity": (0.5, 1.0, True),
        "current_ratio": (1.5, 1.0, False),
        "fcf_per_share": (12.0, 4.0, False),
    },
    "BANKING": {
        "pe": (5.0, 9.0, True),
        "pbv": (0.6, 1.2, True),
        "roe_pct": (16.0, 10.0, False),
        "roa_pct": (1.5, 0.8, False),
        "debt_to_equity": (6.0, 10.0, True),
        "current_ratio": (1.0, 0.8, False),
        "fcf_per_share": (10.0, 3.0, False),
    },
    "DEFAULT": {
        "pe": (8.0, 15.0, True),
        "pbv": (1.0, 2.0, True),
        "roe_pct": (15.0, 8.0, False),
        "roa_pct": (7.0, 3.0, False),
        "debt_to_equity": (0.5, 1.0, True),
        "current_ratio": (1.5, 1.0, False),
        "fcf_per_share": (12.0, 4.0, False),
    },
}

GROWTH_FIELDS = {
    "revenue": "Revenue",
    "pat_equity_holders": "Profit After Tax",
    "equity_attributable_to_owners": "Total Equity",
    "basic_eps_cumulative": "EPS",
    "dps_per_share": "DPS",
}


def score_metric(metric: str, value: float | None, sector: str) -> str:
    """Return dark_green_1, light_yellow_1, light_red_berry_1, or N/A."""
    if value is None:
        return "N/A"
    rules = SECTOR_THRESHOLDS.get(sector.upper(), SECTOR_THRESHOLDS["DEFAULT"])
    if metric not in rules:
        return "N/A"

    good_edge, warn_edge, lower_is_better = rules[metric]
    if lower_is_better:
        if value <= 0 and metric in ("pe", "pbv"):
            return "light_red_berry_1"
        if value <= good_edge:
            return "dark_green_1"
        if value <= warn_edge:
            return "light_yellow_1"
        return "light_red_berry_1"
    else:
        if value >= good_edge:
            return "dark_green_1"
        if value >= warn_edge:
            return "light_yellow_1"
        return "light_red_berry_1"


def _scan_csv_for_symbol(csv_path: Path, symbol: str) -> dict | None:
    """Return best candidate row for `symbol` in a single CSV, or None."""
    if not csv_path.exists():
        return None

    target_full = symbol.upper().strip()
    target_short = target_full.split(".")[0]

    candidates: list[tuple[int, str, float, dict]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            norm = {k.strip().lower(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
            sym = (norm.get("symbol") or norm.get("security") or norm.get("code") or "").upper().strip()
            if not sym:
                continue

            if sym.startswith(f"{target_short}.X"):
                priority = 3
            elif sym == target_full:
                priority = 2
            elif sym.startswith(f"{target_short}.N"):
                priority = 1
            else:
                continue

            raw_price = (
                norm.get("close")
                or norm.get("last traded price")
                or norm.get("last")
                or norm.get("ltp")
                or norm.get("price")
                or norm.get("closing price")
            )
            if raw_price is None or raw_price == "":
                continue
            try:
                price = float(str(raw_price).replace(",", ""))
            except ValueError:
                continue
            candidates.append((priority, sym, price, norm))

    if not candidates:
        return None

    candidates.sort(key=lambda t: t[0], reverse=True)
    _, sym, price, norm = candidates[0]
    return {
        "symbol_matched": sym,
        "price": price,
        "raw_volume": norm.get("sharevolume") or norm.get("volume") or norm.get("qty"),
        "source_csv": csv_path.name,
    }


def load_price_from_csv(csv_path: Path, symbol: str) -> dict:
    """
    Find the closing/last traded price for `symbol` in a CSE daily trade summary CSV.
    Prefers .X0000 when present, otherwise exact match or .N0000.
    Falls back to prior trade summary CSVs, cached analysis JSON, or None (non-traded day).
    """
    hit = _scan_csv_for_symbol(csv_path, symbol)
    if hit:
        hit["price_stale"] = False
        hit["price_source"] = "trade_summary_csv"
        return hit

    # Fallback 1: most recent historical trade summary CSVs
    history_dir = DATA_DIR / "trade_summaries"
    if history_dir.exists():
        prior_csvs = sorted(
            [p for p in history_dir.glob("*.csv") if p.resolve() != csv_path.resolve()],
            reverse=True,
        )
        for prior in prior_csvs:
            hit = _scan_csv_for_symbol(prior, symbol)
            if hit:
                hit["price_stale"] = True
                hit["price_source"] = f"history:{prior.name}"
                return hit

    # Fallback 2: previously saved analyzed/<SHORT>_analysis.json
    short_code = symbol.upper().strip().split(".")[0]
    prev_analysis = OUTPUT_DIR / f"{short_code}_analysis.json"
    if prev_analysis.exists():
        try:
            prev_data = json.loads(prev_analysis.read_text(encoding="utf-8"))
            cached_price = prev_data.get("market_price")
            if cached_price is not None:
                return {
                    "symbol_matched": prev_data.get("symbol_matched_in_csv"),
                    "price": float(cached_price),
                    "raw_volume": None,
                    "source_csv": prev_data.get("market_source") or prev_analysis.name,
                    "price_stale": True,
                    "price_source": f"cache:{prev_analysis.name}",
                }
        except (OSError, ValueError, TypeError):
            pass

    # Fallback 3: no trades on last day and no prior price -> don't crash the pipeline
    return {
        "symbol_matched": None,
        "price": None,
        "raw_volume": None,
        "source_csv": csv_path.name if csv_path.exists() else None,
        "price_stale": True,
        "price_source": "no_recent_trades",
    }


def compute_ttm_flow(records: list[dict], field: str) -> float | None:
    """Compute TTM flow using FY + latest_interim - prior_year_same_interim."""
    valid = [r for r in records if r.get(field) is not None and r.get("period_end")]
    if not valid:
        return None
    valid.sort(key=lambda r: (r["period_end"], r["period_months"]), reverse=True)
    latest = valid[0]
    m = latest["period_months"]
    if m == 12:
        return round(latest[field], 2)

    end_year, end_md = latest["period_end"][:4], latest["period_end"][4:]
    prior_year = str(int(end_year) - 1)
    prior_same = next(
        (
            r
            for r in valid
            if r["period_months"] == m
            and r["period_end"].startswith(prior_year)
            and r["period_end"][4:] == end_md
        ),
        None,
    )
    prior_fy = next((r for r in valid if r["period_months"] == 12 and r["period_end"] < latest["period_end"]), None)

    if prior_same and prior_fy:
        return round(prior_fy[field] + latest[field] - prior_same[field], 2)
    return None


def safe_div(num: float | None, den: float | None, scale: float = 1.0) -> float | None:
    if num is None or den is None or den == 0:
        return None
    return round((num / den) * scale, 2)


def compute_cagr_pct(first_val: float | None, last_val: float | None, periods: int) -> float | None:
    if first_val is None or last_val is None or periods <= 0 or first_val <= 0 or last_val <= 0:
        return None
    return round(((last_val / first_val) ** (1.0 / periods) - 1.0) * 100.0, 2)


def build_5y_growth_and_charts(summary_5y: list[dict], statements: list[dict]) -> tuple[str, list[dict], dict, dict]:
    """
    Prefer `summary_5y` extracted from the latest annual report's 10Y/5Y summary table.
    Falls back to annual statements if `summary_5y` is empty.
    """
    source = "annual_summary_table"
    raw_years = [r for r in summary_5y if r.get("period_end")]

    if not raw_years:
        source = "annual_statements_fallback"
        annuals = [r for r in statements if r.get("report_type") == "ANNUAL" or r.get("period_months") == 12]
        by_end: dict[str, dict] = {}
        for r in sorted(annuals, key=lambda x: x.get("period_end", "")):
            if r.get("period_end"):
                by_end[r["period_end"]] = r
        raw_years = [by_end[k] for k in sorted(by_end.keys())[-5:]]

    series_5y = sorted(raw_years, key=lambda r: r.get("period_end", ""))[-5:]
    labels = [r.get("fiscal_year") or r["period_end"][:4] for r in series_5y]

    series_rows = []
    for idx, r in enumerate(series_5y):
        prev = series_5y[idx - 1] if idx > 0 else None
        row = {
            "fiscal_year": r.get("fiscal_year") or r["period_end"][:4],
            "period_end": r["period_end"],
            "revenue": r.get("revenue"),
            "pat_equity_holders": r.get("pat_equity_holders"),
            "equity_attributable_to_owners": r.get("equity_attributable_to_owners"),
            "basic_eps_cumulative": r.get("basic_eps_cumulative"),
            "dps_per_share": r.get("dps_per_share"),
            "yoy_pct": {},
        }
        for field in GROWTH_FIELDS:
            cur_v = r.get(field)
            prev_v = prev.get(field) if prev else None
            if cur_v is not None and prev_v not in (None, 0):
                row["yoy_pct"][field] = round(((cur_v - prev_v) / abs(prev_v)) * 100.0, 2)
            else:
                row["yoy_pct"][field] = None
        series_rows.append(row)

    growth_summary = {}
    n_intervals = max(len(series_5y) - 1, 0)
    for field, label in GROWTH_FIELDS.items():
        vals = [r.get(field) for r in series_5y]
        non_null = [v for v in vals if v is not None]
        first_v = non_null[0] if len(non_null) >= 2 else None
        last_v = non_null[-1] if len(non_null) >= 2 else None
        yoy_list = [row["yoy_pct"][field] for row in series_rows]
        growth_summary[field] = {
            "label": label,
            "years_analyzed": len(series_5y),
            "latest_yoy_pct": yoy_list[-1] if yoy_list else None,
            "cagr_pct": compute_cagr_pct(first_v, last_v, n_intervals) if n_intervals > 0 else None,
            "yoy_series_pct": yoy_list,
        }

    bar_charts = {
        "chart_type": "bar",
        "labels": labels,
        "absolute_bars": {
            field: {
                "label": label,
                "unit": "LKR_PER_SHARE" if field in ("basic_eps_cumulative", "dps_per_share") else "LKR",
                "values": [r.get(field) for r in series_5y],
            }
            for field, label in GROWTH_FIELDS.items()
        },
        "yoy_growth_bars": {
            field: {
                "label": f"{label} YoY %",
                "unit": "PERCENT",
                "values": [row["yoy_pct"][field] for row in series_rows],
            }
            for field, label in GROWTH_FIELDS.items()
        },
    }

    return source, series_rows, growth_summary, bar_charts


def analyze(symbol: str, csv_path: Path, sector: str = DEFAULT_SECTOR) -> dict:
    short_code = symbol.upper().split(".")[0]
    json_path = EXTRACTED_DIR / f"{short_code}_financials.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Run Brick #2 first: missing {json_path}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    statements = data.get("statements", [])
    summary_5y = data.get("summary_5y", [])
    if not statements:
        raise ValueError(f"No statements found in {json_path}")

    latest_bs = sorted(statements, key=lambda r: (r.get("period_end", ""), r.get("period_months", 0)), reverse=True)[0]
    market = load_price_from_csv(csv_path, symbol)
    price = market["price"]

    ttm_eps = data.get("ttm_summary", {}).get("ttm_eps")
    ttm_rev = compute_ttm_flow(statements, "revenue")
    ttm_pat = compute_ttm_flow(statements, "pat_equity_holders")
    ttm_ocf = compute_ttm_flow(statements, "operating_cash_flow")
    ttm_capex = compute_ttm_flow(statements, "capex_total")
    ttm_fcf = round(ttm_ocf - ttm_capex, 2) if (ttm_ocf is not None and ttm_capex is not None) else None

    navps = latest_bs.get("nav_per_share")
    eq_owners = latest_bs.get("equity_attributable_to_owners")
    tot_assets = latest_bs.get("total_assets")
    tot_debt = latest_bs.get("total_debt")
    cur_assets = latest_bs.get("current_assets")
    cur_liab = latest_bs.get("current_liabilities")

    metrics = {
        "pe": safe_div(price, ttm_eps),
        "pbv": safe_div(price, navps),
        "roe_pct": safe_div(ttm_pat, eq_owners, scale=100.0),
        "roa_pct": safe_div(ttm_pat, tot_assets, scale=100.0),
        "debt_to_equity": safe_div(tot_debt, eq_owners),
        "current_ratio": safe_div(cur_assets, cur_liab),
        "fcf_per_share": safe_div(ttm_fcf, latest_bs.get("implied_shares")),
    }

    colors = {k: score_metric(k, v, sector) for k, v in metrics.items()}
    growth_source, series_5y, growth_5y, bar_charts = build_5y_growth_and_charts(summary_5y, statements)

    result = {
        "symbol": symbol.upper(),
        "symbol_matched_in_csv": market["symbol_matched"],
        "sector": sector.upper(),
        "as_of_financials": latest_bs.get("period_end"),
        "market_price": price,
        "market_source": market["source_csv"],
        "price_stale": market["price_stale"],
        "price_source": market["price_source"],
        "ttm_eps": ttm_eps,
        "nav_per_share": navps,
        "ttm_flows_lkr": {
            "revenue": ttm_rev,
            "pat_equity_holders": ttm_pat,
            "operating_cash_flow": ttm_ocf,
            "capex_total": ttm_capex,
            "free_cash_flow": ttm_fcf,
        },
        "ratios": metrics,
        "color_tiers": colors,
        "growth_5y_source": growth_source,
        "series_5y": series_5y,
        "growth_5y": growth_5y,
        "bar_charts": bar_charts,
    }

    out_path = OUTPUT_DIR / f"{short_code}_analysis.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    symbol = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SYMBOL
    if len(sys.argv) < 3:
        print("Usage: py engine_cse.py <SYMBOL> <PATH_TO_TRADE_SUMMARY.csv> [SECTOR]")
        sys.exit(1)

    csv_path = Path(sys.argv[2])
    sector = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_SECTOR

    res = analyze(symbol, csv_path, sector)
    price_label = f"Rs. {res['market_price']}" if res["market_price"] is not None else "N/A (no recent trades)"
    print(f"\n=== {res['symbol']} ({res['sector']}) | Price: {price_label} | Source: {res['price_source']} ===")
    for k, v in res["ratios"].items():
        print(f"  {k:<16}: {str(v):<10}  [{res['color_tiers'][k]}]")
    print(f"  {'ttm_fcf (LKR)':<16}: {res['ttm_flows_lkr']['free_cash_flow']}")
    print(f"\n5Y Growth Source: {res['growth_5y_source']}")
    for field, info in res["growth_5y"].items():
        print(
            f"  {info['label']:<18}: n={info['years_analyzed']} "
            f"latest_YoY={info['latest_yoy_pct']}%  CAGR={info['cagr_pct']}%"
        )
    print(f"\nSaved analyzed/{symbol.split('.')[0].upper()}_analysis.json")


if __name__ == "__main__":
    main()
