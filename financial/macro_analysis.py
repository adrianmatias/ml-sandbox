"""Compare the 2023 financial-correlation conclusions against 2026 data.

Three pipelines are compared:
1. original: old CSVs, backfilled quarterly observations (the 2023 notebook).
2. fixed-old: old CSVs, forward-filled quarterly observations.
3. refreshed: official-release data through 2026, forward-filled.

The comparison separates the effect of the backfill defect from the effect of
new data and revisions. Correlations are descriptive: a median of 120-month
rolling Pearson correlations after rolling z-scoring, as in the notebook.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REFRESH = DATA / "refresh"
WINDOW = 120
OLD_END = pd.Timestamp("2023-02-01")
NEW_END = pd.Timestamp("2026-11-01")

POLICIES = [
    "fed_funds",
    "t10y2y",
    "fed_assets",
    "fed_assets_yoy",
    "bank_assets",
    "bank_assets_yoy",
    "fdic_assets",
    "fdic_assets_yoy",
]

SHIFT_COLS = [
    "gdp",
    "gdp_yoy",
    "oil",
    "oil_yoy",
    "sp500",
    "sp500_yoy",
    "unemployment",
    "sticky_cpi",
    "gold",
    "gold_yoy",
    "m2v",
    "fed_assets",
    "fed_assets_yoy",
    "bank_assets",
    "bank_assets_yoy",
    "fdic_assets",
    "fdic_assets_yoy",
]

PAIRS = [
    ("fed_funds", "gdp+6", "high rates vs GDP 6m before"),
    ("fed_funds", "unemployment", "high rates vs low unemployment"),
    ("fed_funds", "m2v", "high rates vs M2 velocity"),
    ("fed_funds", "sticky_cpi-12", "high rates vs sticky CPI 12m after"),
    ("t10y2y", "unemployment", "inversion vs unemployment"),
    ("t10y2y", "gdp+6", "inversion vs GDP 6m before"),
    ("t10y2y", "gdp_yoy+12", "inversion vs GDP y/y 12m before"),
    ("bank_assets", "gdp+6", "bank assets vs GDP 6m before"),
    ("bank_assets", "unemployment+6", "bank assets vs unemployment 6m before"),
    ("bank_assets_yoy", "gdp_yoy", "bank assets y/y vs GDP y/y"),
    ("bank_assets_yoy", "unemployment-6", "bank assets y/y vs unemployment 6m after"),
    ("bank_assets_yoy", "sp500", "bank assets y/y vs S&P 500"),
    ("fed_assets", "gdp+6", "Fed assets vs GDP 6m before"),
    ("fed_assets", "unemployment+6", "Fed assets vs unemployment 6m before"),
    ("fed_assets_yoy", "gdp_yoy", "Fed assets y/y vs GDP y/y"),
    ("fed_assets_yoy", "unemployment-6", "Fed assets y/y vs unemployment 6m after"),
    ("fed_funds", "oil", "rates vs oil"),
    ("fed_funds", "gold", "rates vs gold"),
]


def old_csv(name: str, date_col: str = "DATE") -> pd.Series:
    df = pd.read_csv(DATA / name)
    df[date_col] = pd.to_datetime(df[date_col])
    value_col = [c for c in df.columns if c != date_col][0]
    return pd.Series(
        pd.to_numeric(df[value_col], errors="coerce").to_numpy(),
        index=df[date_col],
        name=name,
    ).sort_index()


def monthly(series: pd.Series) -> pd.Series:
    return series.resample("MS").median().dropna()


def old_panel() -> pd.DataFrame:
    """The 2023 notebook's panel, including its backfill."""
    gold_old = old_csv("gold.csv", "date").rename("gold_old")
    gold_new = old_csv("gold_2023-02-22.csv", "Date").rename("gold_new")
    gold = pd.concat([gold_old, gold_new]).sort_index()
    gold.name = "gold"
    sp500 = old_csv("S&P 500 Historical Data.csv", "Date").rename("sp500")
    series = {
        "gdp": old_csv("GDP.csv"),
        "oil": old_csv("DCOILWTICO.csv"),
        "fed_funds": old_csv("RIFSPFFNB.csv"),
        "t10y2y": old_csv("T10Y2Y.csv"),
        "sticky_cpi": old_csv("CORESTICKM159SFRBATL.csv"),
        "m2v": old_csv("M2V.csv"),
        "unemployment": old_csv("UNRATE.csv"),
        "bank_assets": old_csv("QBPBSTAS.csv"),
        "gold": gold,
        "sp500": sp500,
    }
    spine = pd.date_range("1970-01-01", OLD_END, freq="MS")
    panel = pd.DataFrame(index=spine)
    panel.index.name = "date"
    for name, s in series.items():
        panel[name] = monthly(s).reindex(spine).bfill()
    return panel


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["gdp", "oil", "sp500", "fed_assets", "bank_assets", "fdic_assets", "gold"]:
        if col in out:
            out[f"{col}_yoy"] = out[col].pct_change(12) * 100.0
    for col in SHIFT_COLS:
        if col not in out:
            continue
        for period in [-24, -18, -12, -6, 6, 12, 18, 24]:
            out[f"{col}{period:+d}"] = out[col].shift(period)
    return out


def rolling_corr(frame: pd.DataFrame, policy: str, variable: str) -> pd.Series:
    """One 120-month rolling correlation series for a policy/variable pair."""
    both = pd.concat([frame[policy], frame[variable]], axis=1).dropna()
    if len(both) < WINDOW + 6:
        return pd.Series(dtype=float)
    return both.iloc[:, 0].rolling(WINDOW).corr(both.iloc[:, 1]).dropna()


def median_corr(frame: pd.DataFrame, policy: str, variable: str, end: pd.Timestamp) -> float | None:
    corr = rolling_corr(frame, policy, variable).loc[:end]
    return None if corr.empty else float(corr.median())


def stability(frame: pd.DataFrame, policy: str, variable: str, end: pd.Timestamp) -> dict[str, float] | None:
    corr = rolling_corr(frame, policy, variable).loc[:end]
    if corr.empty:
        return None
    med = float(corr.median())
    return {
        "median": med,
        "last": float(corr.iloc[-1]),
        "same_sign_share": float((corr * med > 0).mean()),
        "q25": float(corr.quantile(0.25)),
        "q75": float(corr.quantile(0.75)),
        "n_windows": int(len(corr)),
    }


def scaled(frame: pd.DataFrame) -> pd.DataFrame:
    mean = frame.rolling(WINDOW).mean()
    std = frame.rolling(WINDOW).std()
    return (frame - mean) / std


def top_table(new: pd.DataFrame, end: pd.Timestamp, top: int = 10) -> pd.DataFrame:
    rows = []
    for policy in POLICIES:
        if policy not in new:
            continue
        scored = []
        for variable in new.columns:
            if variable == policy or variable in POLICIES:
                continue
            value = median_corr(new, policy, variable, end)
            if value is not None:
                scored.append((variable, value))
        for variable, value in sorted(scored, key=lambda x: abs(x[1]), reverse=True)[:top]:
            rows.append({"policy": policy, "variable": variable, "median_corr": round(value, 4)})
    return pd.DataFrame(rows)


def pair_table(new: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy, variable, label in PAIRS:
        if policy not in new or variable not in new:
            continue
        corr = rolling_corr(new, policy, variable)
        old = corr.loc[:OLD_END].median() if not corr.empty else None
        now = corr.loc[:NEW_END].median() if not corr.empty else None
        recent = corr.loc["2023-12-01":NEW_END].median() if not corr.empty else None
        st = stability(new, policy, variable, NEW_END)
        rows.append(
            {
                "pair": label,
                "policy": policy,
                "variable": variable,
                "median_to_2023": None if pd.isna(old) else round(float(old), 4),
                "median_to_2026": None if pd.isna(now) else round(float(now), 4),
                "delta": None if pd.isna(old) or pd.isna(now) else round(float(now - old), 4),
                "median_2024_2026": None if pd.isna(recent) else round(float(recent), 4),
                "same_sign_share": None if st is None else round(st["same_sign_share"], 3),
                "last": None if st is None else round(st["last"], 4),
            }
        )
    return pd.DataFrame(rows)


def bfill_effect() -> pd.DataFrame:
    new = add_derived(pd.read_csv(REFRESH / "macro_2026.csv", parse_dates=["date"]).set_index("date"))
    filled = new.copy()
    for col in ["gdp", "m2v", "fdic_assets"]:
        if col not in filled:
            continue
        quarterly = filled[col].dropna()
        quarterly = quarterly[quarterly.index.month.isin([1, 4, 7, 10])]
        monthly = quarterly.reindex(filled.index).bfill()
        filled[col] = monthly
    new_scaled = scaled(new)
    filled_scaled = scaled(filled)
    rows = []
    for policy, variable, label in PAIRS:
        if policy not in new or variable not in new:
            continue
        ffill_value = median_corr(new_scaled, policy, variable, NEW_END)
        bfill_value = median_corr(filled_scaled, policy, variable, NEW_END)
        if ffill_value is None or bfill_value is None:
            continue
        rows.append(
            {
                "pair": label,
                "ffill": round(ffill_value, 4),
                "bfill": round(bfill_value, 4),
                "delta": round(bfill_value - ffill_value, 4),
            }
        )
    return pd.DataFrame(rows)


def full_sample(new: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy, variable, label in PAIRS:
        if policy not in new or variable not in new:
            continue
        both = new[[policy, variable]].dropna()
        both = both.loc[both.index >= "2000-01-01"]
        if len(both) < 60:
            continue
        pearson = both[policy].corr(both[variable])
        spearman = both[policy].rank().corr(both[variable].rank())
        rows.append(
            {
                "pair": label,
                "pearson_2000_2026": round(float(pearson), 4),
                "spearman_2000_2026": round(float(spearman), 4),
                "n": int(len(both)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    new_raw = pd.read_csv(REFRESH / "macro_2026.csv", parse_dates=["date"]).set_index("date")
    new = add_derived(new_raw)
    old = add_derived(old_panel())

    # The notebook scales each series with a 120-month rolling z-score and then
    # correlates the scaled series over another 120-month window. Reproduce that
    # double-rolling method everywhere; raw-level correlations do not match it.
    old_scaled = scaled(old)
    new_scaled = scaled(new)
    old_pairs = pair_table(old_scaled)
    new_pairs = pair_table(new_scaled)
    top_now = top_table(new_scaled, NEW_END, top=10)
    top_old = top_table(new_scaled, OLD_END, top=10)
    bf = bfill_effect()
    full = full_sample(new)

    old_pairs.to_csv(REFRESH / "pairs_original_2023.csv", index=False)
    new_pairs.to_csv(REFRESH / "pairs_refreshed_2026.csv", index=False)
    top_now.to_csv(REFRESH / "top_2026.csv", index=False)
    top_old.to_csv(REFRESH / "top_2023.csv", index=False)
    bf.to_csv(REFRESH / "bfill_effect.csv", index=False)
    full.to_csv(REFRESH / "full_sample_2000_2026.csv", index=False)

    summary = {
        "window_months": WINDOW,
        "old_end": str(OLD_END.date()),
        "new_end": str(NEW_END.date()),
        "old_pairs": old_pairs.to_dict(orient="records"),
        "new_pairs": new_pairs.to_dict(orient="records"),
        "bfill_effect": bf.to_dict(orient="records"),
        "full_sample": full.to_dict(orient="records"),
    }
    (REFRESH / "analysis.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("=== original pipeline, old data ===")
    print(old_pairs.to_string(index=False))
    print("\n=== refreshed pipeline, old end vs new end ===")
    print(new_pairs.to_string(index=False))
    print("\n=== bfill vs ffill on refreshed data ===")
    print(bf.to_string(index=False))
    print("\n=== full sample 2000-2026 Pearson / Spearman ===")
    print(full.to_string(index=False))
    print("\n=== top correlations, 2026 ===")
    print(top_now.to_string(index=False))
    print("\n=== top correlations, 2023 ===")
    print(top_old.to_string(index=False))


if __name__ == "__main__":
    main()
