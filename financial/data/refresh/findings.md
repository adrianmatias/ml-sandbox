# Financial correlation refresh, 2026-12-07

The 2023 notebook is re-run on current official data. The comparison separates
three things: the notebook's own method, the effect of the backfill defect, and
the effect of new data and revisions.

## Data

- Panel: 1970-01 to 2026-11, 683 monthly rows.
- GDP: BEA NIPA A191RC, through 2026Q3.
- Fed funds, 2Y and 10Y: Federal Reserve H.15 monthly, through 2026-10.
- Fed balance sheet: H.4.1 total assets, weekly, through 2026-11.
- Bank assets: H.8 all commercial banks, monthly, through 2026-09.
- M2: H.6 monthly, through 2026-09; M2 velocity is GDP divided by quarterly average M2.
- Unemployment and CPI: BLS, through 2026-11 and 2026-10.
- Sticky CPI: Atlanta Fed core sticky 12-month rate, through 2026-10.
- Oil: EIA WTI spot, through 2026-12; S&P 500 and gold: Yahoo Finance, through 2026-12.

Revisions are real. 2022Q4 nominal GDP is 26,774.1 billion in the current BEA
vintage versus 26,132.5 billion in the 2023 snapshot. Unemployment for 2023-01
is 3.5 percent now versus 3.4 percent then. The 2023 CSV is a vintage, not ground
truth.

## Defects found in the 2023 notebook

1. **The balance sheet was mislabeled.** QBPBSTAS is FDIC-insured bank total
   assets, not the Federal Reserve balance sheet. The Fed series is H.4.1. The
   2023 text explains a 2019 repo-market effect, which is a Fed story, while the
   data measured banks. The refresh carries both `bank_assets` and `fed_assets`
   and tests them separately.
2. **Quarterly data leaked future values.** After merging quarterly series into
   a monthly spine, the notebook called `bfill()`. February and March received
   Q2's value. The refresh uses forward fill (last known value). For the active
   GDP and M2-velocity pairs the defect moves the median correlation by at most
   0.023. For the discontinued FDIC series it can flip the sign, which is one
   more reason to drop that series.
3. **The method is a double roll.** Each series is z-scored over a 120-month
   window, then correlated over a second 120-month window. This is not the same
   as a raw-level correlation. The refresh reproduces the double roll for
   comparability and reports raw Pearson and Spearman as robustness checks.

## The 2023 claims, re-tested

`2023` and `2026` are medians of 120-month rolling correlations, the notebook's
method. `2024-26` is the median over the last three years. `stable` is the share
of rolling windows whose sign matches the median.

| 2023 claim | 2023 | 2026 | 2024-26 | stable | verdict |
|---|---:|---:|---:|---:|---|
| high rates vs GDP 6m before | +0.75 | +0.73 | +0.44 | 1.00 | supported |
| high rates vs low unemployment | -0.74 | -0.72 | -0.39 | 0.92 | supported |
| high rates vs M2 velocity | +0.69 | +0.67 | +0.65 | 0.72 | supported |
| high rates vs sticky CPI 12m after | +0.60 | +0.57 | -0.34 | 0.84 | supported, then broken |
| inversion vs unemployment | +0.80 | +0.78 | +0.36 | 1.00 | supported |
| inversion vs GDP 6m before | -0.76 | -0.70 | -0.32 | 1.00 | sign error in the 2023 text |
| inversion vs GDP y/y 12m before | -0.70 | -0.68 | -0.56 | 1.00 | supported |
| bank assets vs GDP 6m before | +0.66 | +0.64 | -0.22 | 0.89 | supported, then broken |
| bank assets vs unemployment 6m before | -0.63 | -0.60 | +0.46 | 0.84 | supported, then broken |
| bank assets y/y vs GDP y/y | +0.23 | +0.18 | -0.49 | 0.60 | sign error and mislabeled variable |
| bank assets y/y vs unemployment 6m after | -0.31 | -0.29 | +0.37 | 0.81 | supported, then broken |
| bank assets y/y vs S&P 500 | +0.27 | +0.26 | +0.21 | 0.99 | weak support |
| Fed assets vs GDP 6m before | -0.17 | -0.17 | -0.18 | 1.00 | not supported |
| Fed assets vs unemployment 6m before | +0.62 | +0.58 | +0.51 | 1.00 | contradicted |
| Fed assets y/y vs GDP y/y | n/a | -0.55 | -0.55 | 1.00 | supported |
| Fed assets y/y vs unemployment 6m after | n/a | +0.29 | +0.28 | 1.00 | contradicted |
| rates vs oil | +0.16 | +0.22 | +0.37 | 0.71 | not supported |
| rates vs gold | -0.54 | -0.23 | -0.08 | 1.00 | contradicted in 2023, weaker in 2026 |

## The regime break after 2019

The median over 1970-2023 hides a break. The post-2019 sample is not a
temporary deviation; the 2026 extension confirms a different regime.

| pair | pre-2019 | post-2019 | change |
|---|---:|---:|---:|
| high rates vs GDP 6m before | +0.77 | +0.42 | -0.35 |
| high rates vs low unemployment | -0.76 | -0.49 | +0.27 |
| high rates vs M2 velocity | +0.73 | +0.58 | -0.15 |
| high rates vs sticky CPI 12m after | +0.62 | -0.12 | -0.74 |
| inversion vs unemployment | +0.81 | +0.46 | -0.36 |
| inversion vs GDP 6m before | -0.77 | -0.33 | +0.44 |
| inversion vs GDP y/y 12m before | -0.72 | -0.54 | +0.18 |
| bank assets vs GDP 6m before | +0.67 | -0.06 | -0.73 |
| bank assets vs unemployment 6m before | -0.64 | +0.36 | +1.00 |
| bank assets y/y vs GDP y/y | +0.25 | -0.51 | -0.76 |
| bank assets y/y vs unemployment 6m after | -0.33 | +0.36 | +0.68 |
| bank assets y/y vs S&P 500 | +0.28 | +0.21 | -0.07 |
| Fed assets vs GDP 6m before | +nan | -0.17 | +nan |
| Fed assets vs unemployment 6m before | +nan | +0.58 | +nan |
| Fed assets y/y vs GDP y/y | +nan | -0.55 | +nan |
| Fed assets y/y vs unemployment 6m after | +nan | +0.28 | +nan |
| rates vs oil | +0.35 | +0.08 | -0.28 |
| rates vs gold | +nan | -0.23 | +nan |

The largest breaks are the rates-to-sticky-CPI lead (from +0.62 to -0.12),
bank assets to GDP (from +0.67 to -0.06), bank assets to unemployment (from
-0.64 to +0.37), and bank-assets y/y to GDP y/y (from +0.25 to -0.51). The
inversion to unemployment and rates to GDP relations weaken but do not flip.

## What this can and cannot say about AI versus rates

The notebook contains no AI adoption series. It cannot attribute the 2022-2026
headcount and compensation contraction to AI or to rate hikes. What it can say:

- The 10Y-2Y inversion led the modest rise in unemployment from 3.4 percent in
  2023-01 to 4.0-4.2 percent in 2026, consistent with the historical
  inversion-to-unemployment relation. The relation is weaker than before 2019.
- The Fed funds rate is endogenous: the Fed hikes into a strong labor market,
  which is why the raw rates-to-unemployment correlation is negative. The
  inversion is the better leading indicator because it reflects expectations.
- The rates-to-sticky-CPI lead inverted after 2019. The 2022-2024 inflation
  episode does not follow the pre-2019 pattern.
- A causal AI-versus-rates decomposition needs occupation-level AI exposure and
  a difference-in-differences design. That is a separate project, not this
  notebook.

For the job search the practical reading is narrow: the macro backdrop is a
slow cooling, not a collapse, and the macro series do not tell you when to
apply. The controllable variable is the weekly channel system, not the date.

## Reproduction

```
uv run --with pandas --with openpyxl --with xlrd python refresh_data.py
uv run --with pandas python macro_analysis.py
uv run --with pandas python macro_report.py
```

Sources and fetch hashes: `data/refresh/sources.json` (15 series).
