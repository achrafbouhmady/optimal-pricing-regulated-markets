# Data

| File | What it is |
|---|---|
| `raw/iphone-quarterly.csv` | Unchanged copy of `data/iphone-quarterly.csv` from [datasets/apple-iphone-sales](https://github.com/datasets/apple-iphone-sales) (commit `03d817c`), also published at <https://datahub.io/core/apple-iphone-sales>. iPhone net sales and units by Apple fiscal quarter, each row linked to its SEC filing. |
| `raw/iphone-annual.csv` | Unchanged copy of `data/iphone-annual.csv` from the same source (used for units sold in FY2007-FY2009). |
| `iphone_quarterly_clean.csv` | Built by `src/prepare_data.py`: fiscal Q1 2010 to fiscal Q4 2018, with calendar quarter, units (thousands), net sales (USD millions, first reported and latest) and average selling price (net sales per unit, USD). |

**Original source.** Apple Inc., Forms 10-Q and 10-K, SEC EDGAR, CIK 0000320193:
<https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000320193>.

**License.** The figures are factual sales data from public SEC filings. The source dataset
labels them public domain (`other-pd`); the SEC states that information on sec.gov "may be
copied or further distributed by users of the web site without the SEC's permission", with
citation to the SEC as the source.

**Notes.**
- Apple reported iPhone unit sales until fiscal Q4 2018. Fiscal Q4 figures are derived as
  the fiscal-year figure minus Q1 to Q3 (column `units_derived_q4`).
- Net sales are used as first reported. Apple later restated iPhone net sales for FY2012
  and FY2018 (accessories and bundled services moved to other lines); the restated values
  are kept in `net_sales_usd_m_latest` and change the average selling price of those
  quarters by 1 to 3%. They do not affect units.
- Apple's fiscal year ends in late September, so fiscal Q1 is the October-December quarter.
