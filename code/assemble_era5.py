#!/usr/bin/env python3
"""
assemble_era5.py -- merge the per-year area-weighted ERA5 county-day files written by
era5_county_daily.py into the single parquet the panel builder reads.

    python code/assemble_era5.py --src <dir with era5_county_daily_YYYY.csv.gz> \
                                 --out data/era5_county_daily_areaweighted_1996_2026.parquet

Each yearly file is produced from that year's ERA5 zip alone. Because ERA5 total precipitation
at hour 00 UTC is the accumulation over the previous hour, era5_county_daily.py assigns it to the
previous calendar day, so 31 December of year Y appears in BOTH file Y (23 hours of precipitation,
all 24 instantaneous hours) and file Y+1 (the last hour of precipitation only, with no
instantaneous fields: n_hours_inst = 0 and sentinel temperatures). This script combines the two:
precipitation is summed; the instantaneous statistics (temperature, wind) are taken from the rows
that carry instantaneous hours (weighted by n_hours_inst; maxima over those rows).

Columns out: day (int YYYYMMDD), fips, precip_mm, temp_mean_c, temp_max_c, wind_mean_ms, wind_max_ms
(float32, zstd-compressed, sorted by day then fips).
"""
import argparse, glob, os, re
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq

def load_year(path):
    d = pd.read_csv(path, dtype={"day": "int32", "fips": "int32"})
    return d

def combine(d):
    d = d.copy()
    inst = d.n_hours_inst.clip(lower=0).astype(float)
    for c in ["temp_mean_c", "wind_mean_ms"]: d[c + "_w"] = d[c] * inst
    for c in ["temp_max_c", "wind_max_ms"]: d[c] = np.where(inst > 0, d[c], -np.inf)
    d["inst"] = inst
    g = d.groupby(["day", "fips"], sort=True).agg(precip_mm=("precip_mm", "sum"), inst=("inst", "sum"),
        tmw=("temp_mean_c_w", "sum"), wmw=("wind_mean_ms_w", "sum"), temp_max_c=("temp_max_c", "max"), wind_max_ms=("wind_max_ms", "max"))
    g["temp_mean_c"] = g.tmw / g.inst.replace(0, np.nan); g["wind_mean_ms"] = g.wmw / g.inst.replace(0, np.nan)
    g = g.replace(-np.inf, np.nan).reset_index()
    return g[["day", "fips", "precip_mm", "temp_mean_c", "temp_max_c", "wind_mean_ms", "wind_max_ms"]]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.src, "era5_county_daily_*.csv.gz")), key=lambda p: int(re.search(r"(\d{4})", os.path.basename(p)).group(1)))
    assert files, "no era5_county_daily_YYYY.csv.gz files found"
    schema = pa.schema([("day", pa.int32()), ("fips", pa.int32())] + [(c, pa.float32()) for c in ["precip_mm", "temp_mean_c", "temp_max_c", "wind_mean_ms", "wind_max_ms"]])
    writer = pq.ParquetWriter(a.out, schema, compression="zstd")
    carry = None                      # rows of year Y's last day that spill into file Y+1
    for i, f in enumerate(files):
        d = load_year(f); year = int(re.search(r"(\d{4})", os.path.basename(f)).group(1))
        prev_day = int(f"{year-1}1231")
        spill = d[d.day == prev_day]; d = d[d.day != prev_day]
        if carry is not None:
            merged = combine(pd.concat([carry, spill], ignore_index=True))
            out = merged
        else:
            out = combine(spill) if len(spill) else None
        last_day = int(d.day.max()); carry = d[d.day == last_day]; body = combine(d[d.day != last_day])
        chunks = [x for x in [out, body] if x is not None and len(x)]
        if chunks:
            t = pa.Table.from_pandas(pd.concat(chunks, ignore_index=True).astype({c: "float32" for c in ["precip_mm", "temp_mean_c", "temp_max_c", "wind_mean_ms", "wind_max_ms"]}), schema=schema, preserve_index=False)
            writer.write_table(t)
        print(f"  {os.path.basename(f)}: {len(d):,} rows", flush=True)
    if carry is not None and len(carry):
        t = pa.Table.from_pandas(combine(carry).astype({c: "float32" for c in ["precip_mm", "temp_mean_c", "temp_max_c", "wind_mean_ms", "wind_max_ms"]}), schema=schema, preserve_index=False); writer.write_table(t)
    writer.close(); print(f"  wrote {a.out}")

if __name__ == "__main__":
    main()
