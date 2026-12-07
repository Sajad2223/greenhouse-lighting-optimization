import os
import time
from pathlib import Path
import requests
import pandas as pd

# =========================
# Settings
# =========================
API_KEY = os.getenv("NREL_API_KEY", "")   # <-- recommended: set env var
EMAIL   = os.getenv("NREL_EMAIL",   "sahmadi@clemson.edu")     # required by API

# # Clemson, SC (city center-ish)
# LAT, LON = 34.684930, -82.814777
# Hampton Roads Agricultural Research and Extension Center (HRAREC) in Virginia Beach, VA
LAT, LON = 36.89284, -76.17712



START_YEAR = 2018
END_YEAR   = 2025

INTERVAL_MIN = 5           # allowed: 5, 15, 30, 60 :contentReference[oaicite:1]{index=1}
UTC = "false"              # "false" => local standard time (no DST) :contentReference[oaicite:2]{index=2}
LEAP_DAY = "true"          # include Feb 29 where applicable :contentReference[oaicite:3]{index=3}

ATTRIBUTES = ",".join([
    "ghi","dni","dhi",
    "air_temperature","relative_humidity",
    "wind_speed","wind_direction",
    "solar_zenith_angle"
])

OUT_DIR = Path("nsrdb_AREC_5min")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = (
    "https://developer.nrel.gov/api/nsrdb/v2/solar/"
    "nsrdb-GOES-conus-v4-0-0-download.csv"
)

def download_year(year: int) -> Path | None:
    """Download one year to CSV. Returns the saved path, or None if unavailable/error."""
    params = {
        "api_key": API_KEY,
        "wkt": f"POINT({LON} {LAT})",  # single point => direct CSV streaming supported :contentReference[oaicite:4]{index=4}
        "names": str(year),
        "interval": str(INTERVAL_MIN),
        "utc": UTC,
        "leap_day": LEAP_DAY,
        "email": EMAIL,
        "attributes": ATTRIBUTES,
    }

    out_path = OUT_DIR / f"AREC_nsrdb_goesconus_5min_{year}.csv"

    r = requests.get(BASE_URL, params=params, timeout=180)

    # Common failure modes: invalid key, year not supported, etc.
    if r.status_code != 200:
        print(f"[WARN] {year}: HTTP {r.status_code}")
        print(r.text[:400])
        return None

    # Sometimes APIs return an error message as text even with 200; do a quick sanity check
    if "errors" in r.text[:200].lower() and "api_key" in r.text[:500].lower():
        print(f"[WARN] {year}: looks like an API key / request error.")
        print(r.text[:500])
        return None

    out_path.write_bytes(r.content)
    print(f"[OK] Saved {out_path}")
    return out_path

def nsrdb_csv_to_df(path: Path) -> pd.DataFrame:
    """
    NSRDB CSV has 2 metadata lines, then a header line starting with 'Year,Month,...'
    We'll skip everything until that header.
    """
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    header_idx = None
    for i, line in enumerate(lines[:50]):  # header is near the top
        if line.strip().startswith("Year,Month,Day,Hour,Minute"):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"Could not find data header in {path}")

    df = pd.read_csv(path, skiprows=header_idx)
    # Make a proper timestamp (local standard time if UTC=false)
    df["timestamp"] = pd.to_datetime(
        dict(year=df["Year"], month=df["Month"], day=df["Day"], hour=df["Hour"], minute=df["Minute"])
    )
    df = df.drop(columns=["Year","Month","Day","Hour","Minute"])
    df.insert(0, "year", int(path.stem.split("_")[-1]))
    return df

def main():
    saved = []
    for year in range(START_YEAR, END_YEAR + 1):
        p = download_year(year)
        if p:
            saved.append(p)
        time.sleep(1.1)  # be nice to the service (CSV endpoint has its own rate limits) :contentReference[oaicite:5]{index=5}

    # Optional: merge into one file
    if saved:
        dfs = []
        for p in saved:
            try:
                dfs.append(nsrdb_csv_to_df(p))
            except Exception as e:
                print(f"[WARN] Could not parse {p.name}: {e}")

        if dfs:
            big = pd.concat(dfs, ignore_index=True).sort_values("timestamp")
            merged_csv = OUT_DIR / "AREC_nsrdb_goesconus_5min_2018_2025_merged.csv"
            big.to_csv(merged_csv, index=False)
            print(f"[OK] Merged CSV: {merged_csv}")

if __name__ == "__main__":
    main()
