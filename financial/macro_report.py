"""Render the 2023-vs-2026 correlation findings as Markdown."""

import json
from pathlib import Path

import pandas as pd

import macro_analysis as ma

ROOT = Path(__file__).resolve().parent
REFRESH = ROOT / "data" / "refresh"

VERDICTS = {
    "high rates vs GDP 6m before": (
        "supported",
        "Sign and stability hold. The recent 2024-2026 median weakens to 0.44, so the lead is softer now.",
    ),
    "high rates vs low unemployment": (
        "supported",
        "Negative and stable, but the recent median weakens from -0.72 to -0.39.",
    ),
    "high rates vs M2 velocity": (
        "supported",
        "The strongest of the rates claims and still 0.65 in 2024-2026.",
    ),
    "high rates vs sticky CPI 12m after": (
        "supported, then broken",
        "Positive through 2023, but the post-2019 median is -0.12 and the 2024-2026 median is -0.34. The inflation lead has inverted.",
    ),
    "inversion vs unemployment": (
        "supported",
        "Positive and stable across the whole sample, but the recent median falls to 0.36.",
    ),
    "inversion vs GDP 6m before": (
        "sign error in the 2023 text",
        "The correlation is negative: high inversion goes with low GDP 6 months before, not high GDP.",
    ),
    "inversion vs GDP y/y 12m before": (
        "supported",
        "Negative and stable, and still -0.56 in 2024-2026.",
    ),
    "bank assets vs GDP 6m before": (
        "supported, then broken",
        "Positive through 2023, but the post-2019 median is -0.06 and the 2024-2026 median is -0.22.",
    ),
    "bank assets vs unemployment 6m before": (
        "supported, then broken",
        "Negative through 2023, but the post-2019 median is +0.37.",
    ),
    "bank assets y/y vs GDP y/y": (
        "sign error and mislabeled variable",
        "The bank-asset correlation is positive (+0.18), not the low-GDP-y/y relation the text states. That relation fits Fed assets y/y vs GDP y/y (-0.55).",
    ),
    "bank assets y/y vs unemployment 6m after": (
        "supported, then broken",
        "Negative through 2023, but the post-2019 median is +0.37. The Fed-asset version is +0.29, also not the text's low-unemployment claim.",
    ),
    "bank assets y/y vs S&P 500": (
        "weak support",
        "Positive and stable, but the effect is small.",
    ),
    "Fed assets vs GDP 6m before": (
        "not supported",
        "The Fed-asset correlation is -0.17, not the strong positive relation the 2023 text implies.",
    ),
    "Fed assets vs unemployment 6m before": (
        "contradicted",
        "Positive (+0.58): high Fed assets go with high unemployment 6 months before, not low.",
    ),
    "Fed assets y/y vs GDP y/y": (
        "supported",
        "Negative and stable (-0.55). This is the claim the 2023 text probably intended when it said balance-sheet y/y goes with low GDP y/y.",
    ),
    "Fed assets y/y vs unemployment 6m after": (
        "contradicted",
        "Positive (+0.29): high Fed-asset growth goes with high unemployment 6 months after, not low.",
    ),
    "rates vs oil": (
        "not supported",
        "Weak and unstable. The 2023 'no strong correlation' statement holds for oil.",
    ),
    "rates vs gold": (
        "contradicted in 2023, weaker in 2026",
        "The 2023 median is -0.54, a moderate negative relation, not 'no strong correlation'. It weakens to -0.23 by 2026 and -0.08 in 2024-2026.",
    ),
}


def regime_table() -> pd.DataFrame:
    new = ma.add_derived(
        pd.read_csv(REFRESH / "macro_2026.csv", parse_dates=["date"]).set_index("date")
    )
    scaled = ma.scaled(new)
    rows = []
    for policy, variable, label in ma.PAIRS:
        if policy not in scaled or variable not in scaled:
            continue
        corr = ma.rolling_corr(scaled, policy, variable)
        if corr.empty:
            continue
        pre = corr.loc[:"2019-09-30"].median()
        post = corr.loc["2019-10-01":].median()
        rows.append(
            {
                "pair": label,
                "pre_2019": None if pd.isna(pre) else round(float(pre), 3),
                "post_2019": None if pd.isna(post) else round(float(post), 3),
                "delta": None if pd.isna(pre) or pd.isna(post) else round(float(post - pre), 3),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    pairs = pd.read_csv(REFRESH / "pairs_refreshed_2026.csv")
    bfill = pd.read_csv(REFRESH / "bfill_effect.csv")
    sources = json.loads((REFRESH / "sources.json").read_text())
    regime = regime_table()
    regime.to_csv(REFRESH / "regime_2019.csv", index=False)

    lines: list[str] = [
        "# Financial correlation refresh, 2026-12-07",
        "",
        "The 2023 notebook is re-run on current official data. The comparison separates",
        "three things: the notebook's own method, the effect of the backfill defect, and",
        "the effect of new data and revisions.",
        "",
        "## Data",
        "",
        f"- Panel: 1970-01 to 2026-11, {len(pd.read_csv(REFRESH / 'macro_2026.csv'))} monthly rows.",
        "- GDP: BEA NIPA A191RC, through 2026Q3.",
        "- Fed funds, 2Y and 10Y: Federal Reserve H.15 monthly, through 2026-10.",
        "- Fed balance sheet: H.4.1 total assets, weekly, through 2026-11.",
        "- Bank assets: H.8 all commercial banks, monthly, through 2026-09.",
        "- M2: H.6 monthly, through 2026-09; M2 velocity is GDP divided by quarterly average M2.",
        "- Unemployment and CPI: BLS, through 2026-11 and 2026-10.",
        "- Sticky CPI: Atlanta Fed core sticky 12-month rate, through 2026-10.",
        "- Oil: EIA WTI spot, through 2026-12; S&P 500 and gold: Yahoo Finance, through 2026-12.",
        "",
        "Revisions are real. 2022Q4 nominal GDP is 26,774.1 billion in the current BEA",
        "vintage versus 26,132.5 billion in the 2023 snapshot. Unemployment for 2023-01",
        "is 3.5 percent now versus 3.4 percent then. The 2023 CSV is a vintage, not ground",
        "truth.",
        "",
        "## Defects found in the 2023 notebook",
        "",
        "1. **The balance sheet was mislabeled.** QBPBSTAS is FDIC-insured bank total",
        "   assets, not the Federal Reserve balance sheet. The Fed series is H.4.1. The",
        "   2023 text explains a 2019 repo-market effect, which is a Fed story, while the",
        "   data measured banks. The refresh carries both `bank_assets` and `fed_assets`",
        "   and tests them separately.",
        "2. **Quarterly data leaked future values.** After merging quarterly series into",
        "   a monthly spine, the notebook called `bfill()`. February and March received",
        "   Q2's value. The refresh uses forward fill (last known value). For the active",
        "   GDP and M2-velocity pairs the defect moves the median correlation by at most",
        "   0.023. For the discontinued FDIC series it can flip the sign, which is one",
        "   more reason to drop that series.",
        "3. **The method is a double roll.** Each series is z-scored over a 120-month",
        "   window, then correlated over a second 120-month window. This is not the same",
        "   as a raw-level correlation. The refresh reproduces the double roll for",
        "   comparability and reports raw Pearson and Spearman as robustness checks.",
        "",
        "## The 2023 claims, re-tested",
        "",
        "`2023` and `2026` are medians of 120-month rolling correlations, the notebook's",
        "method. `2024-26` is the median over the last three years. `stable` is the share",
        "of rolling windows whose sign matches the median.",
        "",
        "| 2023 claim | 2023 | 2026 | 2024-26 | stable | verdict |",
        "|---|---:|---:|---:|---:|---|",
    ]
    def fmt(value: float) -> str:
        return "n/a" if pd.isna(value) else f"{value:+.2f}"

    for _, row in pairs.iterrows():
        verdict, _ = VERDICTS.get(row["pair"], ("unclassified", ""))
        lines.append(
            f"| {row['pair']} | {fmt(row['median_to_2023'])} | {fmt(row['median_to_2026'])} | "
            f"{fmt(row['median_2024_2026'])} | {row['same_sign_share']:.2f} | {verdict} |"
        )
    lines += [
        "",
        "## The regime break after 2019",
        "",
        "The median over 1970-2023 hides a break. The post-2019 sample is not a",
        "temporary deviation; the 2026 extension confirms a different regime.",
        "",
        "| pair | pre-2019 | post-2019 | change |",
        "|---|---:|---:|---:|",
    ]
    for _, row in regime.iterrows():
        if row["pre_2019"] is None or row["post_2019"] is None:
            continue
        lines.append(
            f"| {row['pair']} | {row['pre_2019']:+.2f} | {row['post_2019']:+.2f} | {row['delta']:+.2f} |"
        )
    lines += [
        "",
        "The largest breaks are the rates-to-sticky-CPI lead (from +0.62 to -0.12),",
        "bank assets to GDP (from +0.67 to -0.06), bank assets to unemployment (from",
        "-0.64 to +0.37), and bank-assets y/y to GDP y/y (from +0.25 to -0.51). The",
        "inversion to unemployment and rates to GDP relations weaken but do not flip.",
        "",
        "## What this can and cannot say about AI versus rates",
        "",
        "The notebook contains no AI adoption series. It cannot attribute the 2022-2026",
        "headcount and compensation contraction to AI or to rate hikes. What it can say:",
        "",
        "- The 10Y-2Y inversion led the modest rise in unemployment from 3.4 percent in",
        "  2023-01 to 4.0-4.2 percent in 2026, consistent with the historical",
        "  inversion-to-unemployment relation. The relation is weaker than before 2019.",
        "- The Fed funds rate is endogenous: the Fed hikes into a strong labor market,",
        "  which is why the raw rates-to-unemployment correlation is negative. The",
        "  inversion is the better leading indicator because it reflects expectations.",
        "- The rates-to-sticky-CPI lead inverted after 2019. The 2022-2024 inflation",
        "  episode does not follow the pre-2019 pattern.",
        "- A causal AI-versus-rates decomposition needs occupation-level AI exposure and",
        "  a difference-in-differences design. That is a separate project, not this",
        "  notebook.",
        "",
        "For the job search the practical reading is narrow: the macro backdrop is a",
        "slow cooling, not a collapse, and the macro series do not tell you when to",
        "apply. The controllable variable is the weekly channel system, not the date.",
        "",
        "## Reproduction",
        "",
        "```",
        "uv run --with pandas --with openpyxl --with xlrd python refresh_data.py",
        "uv run --with pandas python macro_analysis.py",
        "uv run --with pandas python macro_report.py",
        "```",
        "",
        f"Sources and fetch hashes: `data/refresh/sources.json` ({len(sources['sources'])} series).",
        "",
    ]
    (REFRESH / "findings.md").write_text("\n".join(lines))
    print("\n".join(lines[:80]))
    print(f"\nwrote {REFRESH / 'findings.md'}")


if __name__ == "__main__":
    main()
