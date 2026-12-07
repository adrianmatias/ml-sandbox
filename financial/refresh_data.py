"""Refresh the financial-correlation dataset from official releases.

The 2023 notebook read static CSVs through February 2023. This script rebuilds
them through the latest release available on the run date, records the source
and fetch time for every series, and writes a tidy monthly panel.

Corrections carried into the refresh:
- QBPBSTAS is FDIC-insured bank total assets, not the Federal Reserve balance
  sheet. The Fed balance sheet is H.4.1 total assets (2002-12 onward).
- Quarterly observations are forward-filled (last known value), never
  backfilled. The 2023 notebook backfilled them, leaking future quarters into
  earlier months.
"""

import csv
import datetime as dt
import hashlib
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REFRESH = DATA / "refresh"
RAW = REFRESH / "raw"
UA = "Mozilla/5.0 (X11; Linux x86_64) financial-correlation-refresh/1.0"
TODAY = dt.date.today().isoformat()

SOURCES: list[dict[str, object]] = []


def record(name: str, url: str, rows: int, start: str, end: str, sha: str) -> None:
    SOURCES.append(
        {"series": name, "url": url, "rows": rows, "start": start, "end": end, "sha256": sha}
    )


def get(url: str, data: bytes | None = None, headers: dict[str, str] | None = None) -> bytes:
    h = {"User-Agent": UA}
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=data, headers=h)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def dbnomics(series: str) -> pd.Series:
    url = f"https://api.db.nomics.world/v22/series/{series}?observations=1"
    raw = get(url)
    doc = json.loads(raw)["series"]["docs"][0]
    idx = pd.to_datetime([p[:10] for p in doc["period"]])
    vals = pd.to_numeric(pd.Series(doc["value"]), errors="coerce")
    out = pd.Series(vals.to_numpy(), index=idx, name=series.split("/")[-1]).sort_index()
    record(series, url, len(out), str(out.index[0].date()), str(out.index[-1].date()), digest(raw))
    return out


def bls_chunk(lo: int, hi: int) -> tuple[bytes, dict]:
    """Read one decade chunk from the raw snapshot, or fetch and save it."""
    path = RAW / "bls" / f"chunk_{lo}_{hi}.json"
    if path.exists():
        raw = path.read_bytes()
    else:
        body = json.dumps(
            {"seriesid": ["LNS14000000", "CUUR0000SA0", "CUUR0000SA0L1E"],
             "startyear": str(lo), "endyear": str(hi)}
        ).encode()
        raw = get(
            "https://api.bls.gov/publicAPI/v1/timeseries/data/",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw, json.loads(raw)


def bls(series_id: str, start: int, end: int) -> pd.Series:
    frames: list[pd.Series] = []
    digests: list[str] = []
    for lo in range(start, end + 1, 10):
        hi = min(lo + 9, end)
        raw, doc = bls_chunk(lo, hi)
        digests.append(digest(raw))
        series = [
            s for s in doc.get("Results", {}).get("series", [])
            if s.get("seriesID") == series_id
        ]
        if not series or not series[0].get("data"):
            continue
        rows = series[0]["data"]
        idx = pd.to_datetime(
            [f"{r['year']}-{r['period'][1:]}-01" for r in rows]
        )
        vals = pd.to_numeric(pd.Series([r["value"] for r in rows]), errors="coerce")
        frames.append(pd.Series(vals.to_numpy(), index=idx, name=series_id))
    if not frames:
        raise RuntimeError(f"BLS returned no data for {series_id} {start}-{end}")
    out = pd.concat(frames).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    record(
        series_id,
        "https://api.bls.gov/publicAPI/v1/timeseries/data/ (cached in data/refresh/raw/bls)",
        len(out),
        str(out.index[0].date()),
        str(out.index[-1].date()),
        digest("".join(digests).encode()),
    )
    return out


def bea_gdp() -> pd.Series:
    url = "https://apps.bea.gov/national/Release/TXT/NipaDataQ.txt"
    raw = get(url)
    rows: list[tuple[str, str]] = []
    for line in io.StringIO(raw.decode("utf-8-sig", errors="ignore")):
        if not line.startswith("A191RC,"):
            continue
        _, period, value = next(csv.reader([line]))
        year, quarter = period.split("Q")
        month = (int(quarter) - 1) * 3 + 1
        rows.append((f"{year}-{month:02d}-01", value.replace(",", "")))
    out = pd.Series(
        pd.to_numeric(pd.Series([v for _, v in rows]), errors="coerce").to_numpy(),
        index=pd.to_datetime([d for d, _ in rows]),
        name="GDP",
    ).sort_index()
    record("BEA NIPA A191RC (nominal GDP)", url, len(out), str(out.index[0].date()), str(out.index[-1].date()), digest(raw))
    return out


def atlanta_sticky() -> pd.DataFrame:
    url = "https://www.atlantafed.org/-/media/Project/Atlanta/FRBA/Documents/research-and-data/data/sticky-price/sticky-price-data.xlsx"
    raw = get(url)
    sheet = pd.read_excel(io.BytesIO(raw), sheet_name="Data")
    sheet["Date"] = pd.to_datetime(sheet["Date"])
    sheet = sheet.set_index("Date").sort_index()
    cols = {c: str(c).strip() for c in sheet.columns}
    sheet = sheet.rename(columns=cols)
    # Block 4 is Core Sticky CPI: monthly change, 1-mo annualized, 3-mo a.r.,
    # 12-month rate. The old FRED CSV is the 12-month rate.
    out = pd.DataFrame(
        {
            "sticky_change": pd.to_numeric(sheet["Core Sticky CPI (monthly)"], errors="coerce"),
            "sticky_12mo": pd.to_numeric(sheet["12mo.3"], errors="coerce"),
        }
    )
    record("Atlanta Fed core sticky CPI", url, len(out), str(out.index[0].date()), str(out.index[-1].date()), digest(raw))
    return out


def eia_wti() -> pd.Series:
    url = "https://www.eia.gov/dnav/pet/hist_xls/RWTCd.xls"
    raw = get(url)
    df = pd.read_excel(io.BytesIO(raw), sheet_name="Data 1", skiprows=3)
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    out = pd.Series(
        pd.to_numeric(df["value"], errors="coerce").to_numpy(),
        index=df["date"],
        name="WTI",
    ).sort_index()
    record("EIA RWTC daily WTI spot", url, len(out), str(out.index[0].date()), str(out.index[-1].date()), digest(raw))
    return out


def yahoo(symbol: str) -> pd.Series:
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        + urllib.parse.quote(symbol, safe="")
        + f"?period1=0&period2={int(dt.datetime.now().timestamp())}&interval=1d"
    )
    raw = get(url)
    result = json.loads(raw)["chart"]["result"][0]
    ts = result["timestamp"]
    closes = result["indicators"]["quote"][0]["close"]
    idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None)
    out = pd.Series(
        pd.to_numeric(pd.Series(closes), errors="coerce").to_numpy(),
        index=idx,
        name=symbol,
    )
    out = out[~out.index.duplicated(keep="last")].sort_index()
    record(f"Yahoo {symbol}", url, len(out), str(out.index[0].date()), str(out.index[-1].date()), digest(raw))
    return out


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
    out = series.resample("MS").median()
    return out.dropna()


def quarter_start(series: pd.Series) -> pd.Series:
    out = series.copy()
    out.index = out.index.to_period("Q").to_timestamp()
    return out.groupby(level=0).median().sort_index()


def align(spine: pd.DatetimeIndex, series: pd.Series, step: bool = False) -> pd.Series:
    out = series.reindex(spine)
    return out.ffill() if step else out.ffill(limit=3)


def main() -> None:
    REFRESH.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    fed_funds = dbnomics("FED/H15/RIFSPFF_N.M")
    two_year = dbnomics("FED/H15/RIFLGFCY02_N.M")
    ten_year = dbnomics("FED/H15/RIFLGFCY10_N.M")
    fed_assets = dbnomics("FED/H41/RESPPA_N.WW")
    m2 = dbnomics("FED/H6_H6_M2/M2.M")
    bank_assets = dbnomics("FED/H8/B1151NCBAM")

    unemployment = bls("LNS14000000", 1970, 2026)
    cpi = bls("CUUR0000SA0", 1970, 2026)
    # DBnomics BLS is indexed only through 2025-01; splice its 1957-2025
    # history with the cached API 2020-2026 chunk for the latest months.
    core_hist = dbnomics("BLS/cu/CUUR0000SA0L1E")
    core_recent = bls("CUUR0000SA0L1E", 2020, 2026)
    core_cpi = pd.concat([core_hist, core_recent]).sort_index()
    core_cpi = core_cpi[~core_cpi.index.duplicated(keep="last")]
    core_cpi.name = "CUUR0000SA0L1E"

    gdp = bea_gdp() / 1000.0  # BEA millions -> billions
    gdp.name = "GDP"
    sticky = atlanta_sticky()
    wti = eia_wti()
    gold = yahoo("GC=F")
    sp500 = yahoo("^GSPC")

    # The old FRED CSV is the 12-month core sticky CPI rate, not a price index.
    # The Atlanta Fed publishes the same 12-month rate directly.
    level = sticky["sticky_12mo"].dropna()
    level.name = "STICKY_CPI"

    # M2 velocity: nominal GDP divided by the quarterly average of M2.
    m2_q = m2.resample("QS").mean()
    gdp_q = quarter_start(gdp)
    m2v = (gdp_q / m2_q).dropna()
    m2v.name = "M2V"

    # 10Y-2Y term spread, monthly.
    spread = (ten_year - two_year).dropna()
    spread.name = "T10Y2Y"

    # Monthly panel starts where the original analysis starts.
    spine = pd.date_range("1970-01-01", "2026-11-01", freq="MS")
    panel = pd.DataFrame(index=spine)
    panel.index.name = "date"
    panel["fed_funds"] = align(spine, monthly(fed_funds))
    panel["t10y2y"] = align(spine, monthly(spread))
    panel["fed_assets"] = align(spine, monthly(fed_assets))
    panel["bank_assets"] = align(spine, monthly(bank_assets))
    panel["fdic_assets"] = align(spine, quarter_start(old_csv("QBPBSTAS.csv")), step=False)
    panel["oil"] = align(spine, monthly(wti))
    panel["sticky_cpi"] = align(spine, monthly(level))
    panel["cpi_yoy"] = align(spine, monthly(cpi.pct_change(12) * 100.0))
    panel["core_cpi_yoy"] = align(spine, monthly(core_cpi.pct_change(12) * 100.0))
    panel["m2v"] = align(spine, quarter_start(m2v), step=True)
    panel["unemployment"] = align(spine, monthly(unemployment))
    panel["gdp"] = align(spine, quarter_start(gdp), step=True)
    panel["gold"] = align(spine, monthly(gold))
    panel["sp500"] = align(spine, monthly(sp500))

    panel.to_csv(REFRESH / "macro_2026.csv", date_format="%Y-%m-%d")
    for name, series in {
        "fed_funds": fed_funds,
        "two_year": two_year,
        "ten_year": ten_year,
        "fed_assets": fed_assets,
        "bank_assets": bank_assets,
        "fdic_assets": old_csv("QBPBSTAS.csv"),
        "m2": m2,
        "unemployment": unemployment,
        "cpi": cpi,
        "core_cpi": core_cpi,
        "gdp": gdp,
        "sticky_cpi": level,
        "wti": wti,
        "gold": gold,
        "sp500": sp500,
    }.items():
        series.rename(name).to_csv(REFRESH / f"{name}.csv", date_format="%Y-%m-%d")

    (REFRESH / "sources.json").write_text(
        json.dumps({"fetched_at": TODAY, "sources": SOURCES}, indent=2) + "\n"
    )

    print(f"panel: {panel.shape}, {panel.index[0].date()} -> {panel.index[-1].date()}")
    print(panel.tail(3).to_string())
    print(f"sources: {len(SOURCES)}")
    old_sticky = old_csv("CORESTICKM159SFRBATL.csv")
    print(f"sticky check: 2023-01-01={level.get(pd.Timestamp('2023-01-01'))}, old={old_sticky.get(pd.Timestamp('2023-01-01'))}")
    print(f"gdp check: BEA 2022-10-01={gdp.get(pd.Timestamp('2022-10-01'))}, old={old_csv('GDP.csv').get(pd.Timestamp('2022-10-01'))}")
    print(f"fed funds check: 2023-01-01={monthly(fed_funds).get(pd.Timestamp('2023-01-01'))}, old={monthly(old_csv('RIFSPFFNB.csv')).get(pd.Timestamp('2023-01-01'))}")
    print(f"spread check: 2023-01-01={monthly(spread).get(pd.Timestamp('2023-01-01'))}, old={old_csv('T10Y2Y.csv').get(pd.Timestamp('2023-01-01'))}")
    print(f"unemployment check: 2023-01-01={unemployment.get(pd.Timestamp('2023-01-01'))}, old={old_csv('UNRATE.csv').get(pd.Timestamp('2023-01-01'))}")
    print(f"wti check: 2023-02-13={wti.get(pd.Timestamp('2023-02-13'))}, old={old_csv('DCOILWTICO.csv').get(pd.Timestamp('2023-02-13'))}")
    old_bank = old_csv("QBPBSTAS.csv")
    j = bank_assets.index.intersection(old_bank.index)
    print(f"bank assets overlap {len(j)} quarters, H8 2014-01={bank_assets.get(pd.Timestamp('2014-01-31'))}, old 2014-01={old_bank.get(pd.Timestamp('2014-01-01'))}")
    print(f"m2v check: 2022-10-01={m2v.get(pd.Timestamp('2022-10-01'))}, old={old_csv('M2V.csv').get(pd.Timestamp('2022-10-01'))}")


if __name__ == "__main__":
    main()
