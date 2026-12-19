import json
import os
import sys
import time
from pathlib import Path
from typing import Literal
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

OUT_DIR = Path("extracted")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "gemini-3.5-flash-lite"
DEFAULT_SYMBOL = "TPL.N0000"

CURRENCY_MULT = {
    "LKR": 1.0,
    "LKR_THOUSANDS": 1_000.0,
    "LKR_MILLIONS": 1_000_000.0,
    "UNKNOWN": 1.0,
}


class ConsolidatedStatement(BaseModel):
    report_type: Literal["ANNUAL", "QUARTERLY_INTERIM"]
    period_end: str = Field(description="Period end date in YYYY-MM-DD format")
    period_months: int = Field(description="Cumulative months covered: 3, 6, 9, or 12")
    currency_unit: Literal["LKR", "LKR_THOUSANDS", "LKR_MILLIONS", "UNKNOWN"]
    revenue: float | None = Field(default=None, description="Group revenue for the period")
    operating_profit_ebit: float | None = Field(
        default=None,
        description="Group operating profit / Results from operating activities / EBIT",
    )
    finance_costs: float | None = Field(
        default=None,
        description="Group finance expenses / finance costs (excluding lease interest if reported separately)",
    )
    lease_interest_expense: float | None = Field(
        default=None,
        description="Group interest paid on government and other leases, if shown separately",
    )
    profit_after_tax_group: float | None = Field(default=None, description="Group Profit After Tax (total)")
    pat_equity_holders: float | None = Field(
        default=None,
        description="Group Profit After Tax attributable to equity holders of the parent",
    )
    basic_eps_cumulative: float | None = Field(
        default=None,
        description="Group Basic EPS (LKR per share) for the cumulative period_months",
    )
    dps_per_share: float | None = Field(
        default=None,
        description="Dividend per share (LKR) for the period if disclosed",
    )
    total_assets: float | None = Field(default=None, description="Group Total Assets")
    total_equity: float | None = Field(
        default=None,
        description="Group Total Equity (including Stated Capital, Reserves, and Non-Controlling Interest if any)",
    )
    equity_attributable_to_owners: float | None = Field(
        default=None,
        description="Group Total Equity attributable to equity holders of the parent, including Stated Capital and all reserves",
    )
    total_debt: float | None = Field(
        default=None,
        description=(
            "Sum of ALL Group interest-bearing borrowings: non-current & current bank loans/borrowings, "
            "debentures, non-current & current lease liabilities, and bank overdrafts. "
            "Exclude trade payables, deferred income, deferred tax, and retirement benefit obligations."
        ),
    )
    current_assets: float | None = Field(default=None, description="Group Current Assets")
    current_liabilities: float | None = Field(default=None, description="Group Current Liabilities")
    nav_per_share: float | None = Field(default=None, description="Group Net Assets Value per share (LKR)")
    operating_cash_flow: float | None = Field(default=None, description="Group net cash from operating activities")
    field_development_expenditure: float | None = Field(
        default=None,
        description="Group field development / biological asset expenditure from investing cash flows (positive number), or null",
    )
    ppe_purchase: float | None = Field(
        default=None,
        description="Group purchase of property, plant & equipment and intangibles from investing cash flows (positive number), or null",
    )
    capex_total: float | None = Field(
        default=None,
        description="Total Group CapEx = field_development_expenditure + ppe_purchase (positive number)",
    )
    is_scanned_or_low_confidence: bool = Field(
        default=False,
        description="True if scanned/image-only, blurry, or missing key consolidated lines",
    )
    notes: str | None = Field(default=None, description="Restatements, unit notes, or caveats")


class MultiYearSummaryYear(BaseModel):
    fiscal_year: str = Field(description="Fiscal year label, e.g. 2025/26 or 2026")
    period_end: str = Field(description="Fiscal year-end date in YYYY-MM-DD format")
    revenue: float | None = Field(default=None, description="Raw Group revenue from summary table")
    pat_equity_holders: float | None = Field(
        default=None,
        description="Raw Group Profit After Tax (attributable to equity holders if split, else total PAT)",
    )
    equity_attributable_to_owners: float | None = Field(
        default=None,
        description="Raw Group Total Equity / Shareholders' Funds from summary table",
    )
    basic_eps_cumulative: float | None = Field(default=None, description="Basic EPS (LKR per share)")
    dps_per_share: float | None = Field(default=None, description="Dividend per share (LKR per share)")


class AnnualSummaryExtraction(BaseModel):
    source_table: Literal["TEN_YEAR_SUMMARY", "FIVE_YEAR_SUMMARY", "NONE"] = "NONE"
    currency_unit: Literal["LKR", "LKR_THOUSANDS", "LKR_MILLIONS", "UNKNOWN"] = "LKR_THOUSANDS"
    years: list[MultiYearSummaryYear] = Field(
        default_factory=list,
        description="Up to the 5 most recent annual summary rows, ordered oldest to newest",
    )


def normalize_to_lkr(stmt: ConsolidatedStatement) -> dict:
    """Convert monetary flows/balances to exact LKR deterministically (EPS, DPS & NAVPS stay per-share)."""
    mult = CURRENCY_MULT[stmt.currency_unit]
    money_fields = [
        "revenue",
        "operating_profit_ebit",
        "finance_costs",
        "lease_interest_expense",
        "profit_after_tax_group",
        "pat_equity_holders",
        "total_assets",
        "total_equity",
        "equity_attributable_to_owners",
        "total_debt",
        "current_assets",
        "current_liabilities",
        "operating_cash_flow",
        "field_development_expenditure",
        "ppe_purchase",
        "capex_total",
    ]
    data = stmt.model_dump()
    for f in money_fields:
        if data[f] is not None:
            data[f] = round(data[f] * mult, 2)
    data["scale_multiplier_applied"] = mult
    return data


def normalize_summary_5y(summary: AnnualSummaryExtraction, source_file: str) -> list[dict]:
    """Normalize up to 5 latest summary years to LKR for web bar charts."""
    mult = CURRENCY_MULT[summary.currency_unit]
    money_fields = ["revenue", "pat_equity_holders", "equity_attributable_to_owners"]

    rows = []
    for item in summary.years:
        d = item.model_dump()
        for f in money_fields:
            if d[f] is not None:
                d[f] = round(d[f] * mult, 2)
        d["currency_unit_raw"] = summary.currency_unit
        d["scale_multiplier_applied"] = mult
        d["source_table"] = summary.source_table
        d["source_file"] = source_file
        rows.append(d)

    rows.sort(key=lambda r: r.get("period_end", ""))
    return rows[-5:]


def run_sanity_checks(record: dict) -> list[str]:
    """Deterministic Python checks to catch AI extraction slips before saving."""
    warnings = []
    tot_eq = record.get("total_equity")
    eq_own = record.get("equity_attributable_to_owners")
    if tot_eq is not None and eq_own is not None and tot_eq + 1.0 < eq_own:
        warnings.append(f"total_equity ({tot_eq}) < equity_attributable_to_owners ({eq_own})")

    fd = record.get("field_development_expenditure") or 0.0
    ppe = record.get("ppe_purchase") or 0.0
    cap = record.get("capex_total")
    if cap is not None and (fd > 0 or ppe > 0):
        expected = fd + ppe
        tolerance = max(1_000.0, expected * 0.01)
        if abs(cap - expected) > tolerance:
            warnings.append(f"capex_total ({cap}) != field_dev + ppe_purchase ({expected})")

    nav = record.get("nav_per_share")
    if eq_own is not None and nav and nav > 0:
        record["implied_shares"] = round(eq_own / nav)
    else:
        record["implied_shares"] = None

    return warnings


def call_with_retry(client: genai.Client, contents: list, schema_cls, label: str):
    delays = [2, 5, 10, 20, 40]
    last_err = None
    for attempt, delay in enumerate([0] + delays, start=1):
        if delay:
            print(f"  503/busy — retrying {label} in {delay}s (attempt {attempt})...")
            time.sleep(delay)
        try:
            return client.models.generate_content(
                model=MODEL_ID,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                ),
            )
        except Exception as e:
            last_err = e
            msg = str(e)
            if "503" not in msg and "UNAVAILABLE" not in msg and "429" not in msg:
                raise
    raise last_err


def extract_pdf(client: genai.Client, pdf_path: Path) -> tuple[dict, list[dict]]:
    uploaded = client.files.upload(file=str(pdf_path))
    try:
        prompt = f"""
        Extract ONLY the GROUP (Consolidated) financial statement figures from this CSE PDF: {pdf_path.name}.
        Strict rules:
        - Never use Company-only columns if Group/Consolidated columns are present.
        - Report currency_unit accurately (LKR, LKR_THOUSANDS, or LKR_MILLIONS). Do NOT multiply currency fields yourself.
        - equity_attributable_to_owners MUST be Total Equity attributable to equity holders of the parent (INCLUDING Stated Capital and all reserves).
        - total_debt MUST be the sum of non-current & current bank loans/borrowings, debentures, non-current & current lease liabilities, and bank overdrafts. Exclude trade payables, deferred income, deferred tax, and retirement benefit obligations.
        - Keep basic_eps_cumulative, dps_per_share, and nav_per_share in LKR per share.
        - For CapEx, report field_development_expenditure, ppe_purchase, and capex_total as POSITIVE numbers from Cash Flows from Investing Activities.
        - Set is_scanned_or_low_confidence=true if pages are scanned images without selectable text or figures are ambiguous.
        """
        resp = call_with_retry(client, [uploaded, prompt], ConsolidatedStatement, pdf_path.name)
        parsed = ConsolidatedStatement.model_validate_json(resp.text)
        record = normalize_to_lkr(parsed)
        record["source_file"] = pdf_path.name
        record["sanity_warnings"] = run_sanity_checks(record)

        summary_5y = []
        if pdf_path.name.upper().startswith("ANNUAL_"):
            summary_prompt = f"""
            Locate the Ten-Year Summary (preferred) or Five-Year Summary table in this annual report: {pdf_path.name}.
            Extract ONLY the 5 MOST RECENT fiscal years of GROUP data into `years` (oldest to newest):
            - fiscal_year, period_end (YYYY-MM-DD)
            - revenue, pat_equity_holders, equity_attributable_to_owners (raw table numbers, do not multiply)
            - basic_eps_cumulative, dps_per_share (in LKR per share)
            Set source_table to TEN_YEAR_SUMMARY, FIVE_YEAR_SUMMARY, or NONE if absent.
            """
            s_resp = call_with_retry(
                client,
                [uploaded, summary_prompt],
                AnnualSummaryExtraction,
                f"{pdf_path.name} [5Y summary]",
            )
            s_parsed = AnnualSummaryExtraction.model_validate_json(s_resp.text)
            summary_5y = normalize_summary_5y(s_parsed, pdf_path.name)

        return record, summary_5y
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def compute_ttm_eps_from_records(records: list[dict]) -> dict:
    """Deterministic CSE TTM EPS: FY + latest_interim - prior_year_same_interim."""
    valid = [r for r in records if r.get("basic_eps_cumulative") is not None and r.get("period_end")]
    if not valid:
        return {"ttm_eps": None, "method": "missing_eps"}

    valid.sort(key=lambda r: (r["period_end"], r["period_months"]), reverse=True)
    latest = valid[0]
    m = latest["period_months"]
    latest_eps = latest["basic_eps_cumulative"]

    if m == 12:
        return {"ttm_eps": round(latest_eps, 2), "method": "latest_12m_annual", "as_of": latest["period_end"]}

    end_year, end_md = latest["period_end"][:4], latest["period_end"][4:]
    prior_year = str(int(end_year) - 1)

    prior_same_rec = next(
        (
            r
            for r in valid
            if r["period_months"] == m
            and r["period_end"].startswith(prior_year)
            and r["period_end"][4:] == end_md
        ),
        None,
    )
    prior_fy_rec = next(
        (r for r in valid if r["period_months"] == 12 and r["period_end"] < latest["period_end"]),
        None,
    )

    if prior_same_rec is not None and prior_fy_rec is not None:
        fy_eps = prior_fy_rec["basic_eps_cumulative"]
        prior_same_eps = prior_same_rec["basic_eps_cumulative"]
        ttm = round(fy_eps + latest_eps - prior_same_eps, 2)
        return {
            "ttm_eps": ttm,
            "method": f"FY + latest_{m}m - prior_{m}m",
            "formula_inputs": {
                "fy_eps": fy_eps,
                "fy_period_end": prior_fy_rec["period_end"],
                "latest_interim_eps": latest_eps,
                "latest_period_end": latest["period_end"],
                "prior_year_same_interim_eps": prior_same_eps,
                "prior_year_period_end": prior_same_rec["period_end"],
            },
            "as_of": latest["period_end"],
        }

    return {
        "ttm_eps": None,
        "method": "needs_prior_year_comparison_for_exact_ttm",
        "latest_interim_eps": latest_eps,
        "as_of": latest["period_end"],
        "has_prior_fy": prior_fy_rec is not None,
        "has_prior_same_interim": prior_same_rec is not None,
    }


def main():
    symbol = (sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SYMBOL).upper().strip()
    short_code = symbol.split(".")[0]
    pdf_dir = Path("downloads") / short_code
    out_path = OUT_DIR / f"{short_code}_financials.json"

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY before running extract_cse.py")

    client = genai.Client(api_key=api_key)
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {pdf_dir}. Run: py download_cse.py {symbol}")

    existing_by_file = {}
    summary_5y = []
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for r in prev.get("statements", []):
                if r.get("source_file"):
                    existing_by_file[r["source_file"]] = r
            summary_5y = prev.get("summary_5y", [])
        except Exception:
            pass

    results = []
    for pdf in pdf_files:
        if pdf.name in existing_by_file:
            print(f"Skipping {pdf.name} (already in {out_path.name})...")
            results.append(existing_by_file[pdf.name])
            continue
        print(f"Extracting {pdf.name}...")
        rec, extracted_5y = extract_pdf(client, pdf)
        if rec.get("sanity_warnings"):
            print(f"  [SANITY WARN] {pdf.name}: {rec['sanity_warnings']}")
        if extracted_5y:
            summary_5y = extracted_5y
        results.append(rec)
        payload = {
            "symbol": symbol,
            "ttm_summary": compute_ttm_eps_from_records(results),
            "summary_5y": summary_5y,
            "statements": results,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        time.sleep(2)

    payload = {
        "symbol": symbol,
        "ttm_summary": compute_ttm_eps_from_records(results),
        "summary_5y": summary_5y,
        "statements": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out_path} (5Y summary rows: {len(summary_5y)})")
    print("TTM summary:", payload["ttm_summary"])


if __name__ == "__main__":
    main()