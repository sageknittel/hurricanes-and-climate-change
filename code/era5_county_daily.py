#!/usr/bin/env python3
"""
era5_county_daily.py -- area-weighted county-day weather from ERA5 hourly single-level GRIB.

Streams one yearly ERA5 zip (data.grib inside) message by message WITHOUT extracting it,
crops to the U.S. box, accumulates per-grid-cell daily statistics (UTC days), and at the end
of each day projects onto counties with precomputed area weights (county x 0.25-deg cell).

Resumable: processes for at most --budget seconds, checkpoints (message count, partial-day
accumulators, output row count), and continues on the next invocation. Skipping already
processed messages only inflates the stream (no decode), ~250 MB/s.

Output (one CSV.gz per year, appended): day, fips, precip_mm, temp_mean_c, temp_max_c,
wind_mean_ms, wind_max_ms, n_hours_inst, n_hours_tp
  precip_mm    = sum over the UTC day of hourly total precipitation (m -> mm), area-weighted
  temp_*       = 2 m temperature (K -> C): mean of hourly means / mean of hourly max per cell
  wind_*       = 10 m wind speed sqrt(u^2+v^2): daily mean / daily max per cell, area-weighted
Days with n_hours < 24 (year edges) should be dropped or merged downstream.
"""
import argparse, io, json, os, struct, sys, time, zipfile, gzip
import numpy as np
import eccodes as ec

NI, NJ = 581, 238
LAT = 71 - 0.25 * np.arange(NJ); LON = -180 + 0.25 * np.arange(NI)
JJ = np.where((LAT <= 50.5) & (LAT >= 17))[0]; II = np.where((LON >= -125) & (LON <= -64))[0]
NCELL = len(JJ) * len(II)

def cell_index(j, i):                      # (j,i) in full grid -> index into cropped flat vector
    return (np.searchsorted(JJ, j) * len(II) + np.searchsorted(II, i))

def load_weights(path):
    import csv
    fips, cidx, w = [], [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            fips.append(int(r["fips"])); cidx.append(cell_index(int(r["j"]), int(r["i"]))); w.append(float(r["w"]))
    fips = np.array(fips); cidx = np.array(cidx); w = np.array(w)
    ufips, finv = np.unique(fips, return_inverse=True)
    return ufips, finv, cidx, w

def project(vals, ufips, finv, cidx, w):   # county value = sum_cells w * cell value
    return np.bincount(finv, weights=w * vals[cidx], minlength=len(ufips))

def read_message(f):
    """Read one GRIB message (edition 1 or 2) from a stream; return bytes or None at EOF."""
    head = f.read(16)
    if len(head) < 16: return None
    while head[:4] != b"GRIB":                      # resync (should not happen)
        nxt = f.read(1)
        if not nxt: return None
        head = head[1:] + nxt
    ed = head[7]
    if ed == 2: total = struct.unpack(">Q", head[8:16])[0]
    else:       total = int.from_bytes(head[4:7], "big")
    rest = f.read(total - 16)
    if len(rest) < total - 16: return None
    return head + rest

class DayAcc:
    __slots__ = ("u", "t_sum", "t_max", "w_sum", "w_max", "n_inst", "tp", "n_tp")
    def __init__(self):
        self.u = {}                                   # hour -> u vector, waiting for v
        self.t_sum = np.zeros(NCELL); self.t_max = np.full(NCELL, -1e9)
        self.w_sum = np.zeros(NCELL); self.w_max = np.zeros(NCELL); self.n_inst = 0
        self.tp = np.zeros(NCELL); self.n_tp = 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True); ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=150.0)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    state_p = os.path.join(a.out, f"state_{a.year}.json"); acc_p = os.path.join(a.out, f"acc_{a.year}.npz")
    out_p = os.path.join(a.out, f"era5_county_daily_{a.year}.csv.gz")
    ufips, finv, cidx, w = load_weights(a.weights)

    state = json.load(open(state_p)) if os.path.exists(state_p) else {"n_done": 0, "finished": False, "days_written": 0}
    if state["finished"]:
        print(f"{a.year}: already finished ({state['days_written']} county-days)"); return
    days = {}                                          # dayint -> DayAcc (partial)
    if os.path.exists(acc_p):
        z = np.load(acc_p, allow_pickle=True)
        for k in z.files:
            if k.startswith("day_"):
                d = int(k[4:]); arr = z[k].item(); acc = DayAcc()
                for s in ("t_sum", "t_max", "w_sum", "w_max", "n_inst", "tp", "n_tp"): setattr(acc, s, arr[s])
                acc.u = {int(h): v for h, v in arr["u"].items()}
                days[d] = acc

    zf = zipfile.ZipFile(a.zip); member = [m for m in zf.infolist() if m.filename.endswith(".grib")][0]
    f = zf.open(member)
    # skip already processed messages (inflate only)
    for _ in range(state["n_done"]):
        if read_message(f) is None: break
    n = state["n_done"]; rows = []; wrote = 0

    def flush_day(d):
        acc = days.pop(d)
        ni = max(acc.n_inst, 1)
        vals = dict(precip_mm=project(acc.tp * 1000.0, ufips, finv, cidx, w),
                    temp_mean_c=project(acc.t_sum / ni - 273.15, ufips, finv, cidx, w),
                    temp_max_c=project(acc.t_max - 273.15, ufips, finv, cidx, w),
                    wind_mean_ms=project(acc.w_sum / ni, ufips, finv, cidx, w),
                    wind_max_ms=project(acc.w_max, ufips, finv, cidx, w))
        for k in range(len(ufips)):
            rows.append(f"{d},{ufips[k]},{vals['precip_mm'][k]:.3f},{vals['temp_mean_c'][k]:.3f},{vals['temp_max_c'][k]:.3f},"
                        f"{vals['wind_mean_ms'][k]:.3f},{vals['wind_max_ms'][k]:.3f},{acc.n_inst},{acc.n_tp}")

    def checkpoint(finished=False):
        nonlocal rows, wrote
        mode = "at" if os.path.exists(out_p) else "wt"
        with gzip.open(out_p, mode) as g:
            if mode == "wt": g.write("day,fips,precip_mm,temp_mean_c,temp_max_c,wind_mean_ms,wind_max_ms,n_hours_inst,n_hours_tp\n")
            g.write("\n".join(rows) + ("\n" if rows else ""))
        wrote += len(rows); rows = []
        if finished:                                    # flush partial edge days too, flagged by n_hours
            for d in sorted(days): flush_day(d)
            with gzip.open(out_p, "at") as g: g.write("\n".join(rows) + ("\n" if rows else ""))
            wrote += len(rows); rows = []
            if os.path.exists(acc_p): os.remove(acc_p)
        else:
            np.savez(acc_p, **{f"day_{d}": np.array({"t_sum": acc.t_sum, "t_max": acc.t_max, "w_sum": acc.w_sum, "w_max": acc.w_max,
                        "n_inst": acc.n_inst, "tp": acc.tp, "n_tp": acc.n_tp, "u": acc.u}, dtype=object) for d, acc in days.items()})
        state.update(n_done=n, finished=finished, days_written=state["days_written"] + wrote)
        json.dump(state, open(state_p, "w"))

    while True:
        if time.time() - t0 > a.budget:
            checkpoint(False); print(f"{a.year}: paused at message {n}, {state['days_written']} county-days written, {len(days)} partial days"); return
        msg = read_message(f)
        if msg is None: break
        n += 1
        gid = ec.codes_new_from_message(msg)
        try:
            sn = ec.codes_get(gid, "shortName"); vd = int(ec.codes_get(gid, "validityDate")); vt = int(ec.codes_get(gid, "validityTime"))
            hour = vt // 100
            if sn == "tp":                                 # 1-h accumulation ending at validity time; assign to the day it ends in,
                if hour == 0: vd_prev = int(_prev_day(vd)); key = vd_prev  # hour 0 belongs to the previous day's last hour
                else: key = vd
            else: key = vd
            acc = days.get(key)
            if acc is None: acc = days[key] = DayAcc()
            v = ec.codes_get_values(gid).reshape(NJ, NI)[np.ix_(JJ, II)].ravel()
        finally:
            ec.codes_release(gid)
        if sn == "tp":
            acc.tp += np.maximum(v, 0.0); acc.n_tp += 1
        elif sn == "2t":
            acc.t_sum += v; np.maximum(acc.t_max, v, out=acc.t_max)
        elif sn == "10u":
            if hour in acc.u:  # v arrived first
                ws = np.sqrt(v ** 2 + acc.u.pop(hour) ** 2); acc.w_sum += ws; np.maximum(acc.w_max, ws, out=acc.w_max); acc.n_inst += 1
            else: acc.u[hour] = v
        elif sn == "10v":
            if hour in acc.u:
                ws = np.sqrt(v ** 2 + acc.u.pop(hour) ** 2); acc.w_sum += ws; np.maximum(acc.w_max, ws, out=acc.w_max); acc.n_inst += 1
            else: acc.u[hour] = v
        # flush days that are complete (24 instant hours and 24 tp hours) and older than the newest day
        newest = max(days)
        for d in [d for d in days if d < newest and days[d].n_inst >= 24 and days[d].n_tp >= 24 and not days[d].u]:
            flush_day(d)
        if len(rows) > 400_000: checkpoint(False)
    checkpoint(True)
    print(f"{a.year}: finished, {n} messages, {state['days_written']} county-days, {time.time()-t0:.0f}s")

def _prev_day(vd):
    import datetime as dt
    d = dt.date(vd // 10000, (vd // 100) % 100, vd % 100) - dt.timedelta(days=1)
    return d.year * 10000 + d.month * 100 + d.day

if __name__ == "__main__":
    main()
