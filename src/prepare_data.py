"""Build the cleaned quarterly iPhone series used in the estimation (Section 7.1).

Input : data/raw/iphone-quarterly.csv and data/raw/iphone-annual.csv, unchanged copies of
        https://github.com/datasets/apple-iphone-sales (also at
        https://datahub.io/core/apple-iphone-sales), compiled from Apple's 10-Q and 10-K
        filings on SEC EDGAR.
Output: data/iphone_quarterly_clean.csv, one row per fiscal quarter FY2010 Q1 to FY2018 Q4.

Net sales are taken as first reported (the basis the paper uses). Apple later restated
FY2012 and FY2018 iPhone net sales; the latest figures are kept in a separate column.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "iphone_quarterly_clean.csv"

# Apple fiscal quarter -> calendar quarter: FY Q1 = Oct-Dec of the previous calendar year
def calendar_label(fy, fq):
    q = int(fq[1])
    cal_q = (q + 2) % 4 + 1        # Q1->Q4, Q2->Q1, Q3->Q2, Q4->Q3
    cal_y = fy - 1 if q == 1 else fy
    return f"Q{cal_q} {cal_y}"


def load():
    rows = list(csv.DictReader(open(RAW / "iphone-quarterly.csv", newline="")))
    d = {(int(r["fiscal_year"]), r["fiscal_quarter"], r["measure"]): r for r in rows}
    out = []
    for fy in range(2010, 2019):
        for q in ("Q1", "Q2", "Q3", "Q4"):
            ns = d[(fy, q, "net_sales")]
            un = d[(fy, q, "units_sold")]
            units = float(un["value"])                       # thousands
            sales_first = float(ns["first_reported_value"])  # USD millions
            out.append(dict(
                fiscal_year=fy, fiscal_quarter=q, quarter_end=ns["quarter_end"],
                calendar_quarter=calendar_label(fy, q),
                units_thousands=int(units),
                net_sales_usd_m_first_reported=int(sales_first),
                net_sales_usd_m_latest=int(float(ns["value"])),
                asp_usd=round(sales_first / units * 1000, 2),
                units_derived_q4=un["derived"],
            ))
    return out


def units_before_fy2010():
    """Cumulative iPhone units FY2007-FY2009 (thousands), from the annual file."""
    rows = list(csv.DictReader(open(RAW / "iphone-annual.csv", newline="")))
    return sum(float(r["value"]) for r in rows
               if r["measure"] == "units_sold" and int(r["fiscal_year"]) <= 2009)


if __name__ == "__main__":
    out = load()
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(out)} quarters")
    print(f"units FY2007-FY2009: {units_before_fy2010() / 1000:.3f} million")
