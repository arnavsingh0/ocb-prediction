"""
Hemisphere offset test (READ-ONLY diagnostic).

Scientific question: Southern-hemisphere sector models show cyclical UT features
dominating SHAP importance far more than the North, plus lower/more-variable ECPC
alpha and higher target variance. Two competing explanations:
  (1) GEOMETRIC/PHYSICAL  -- larger geomagnetic pole offset in the South makes
      |MLat| of the boundary genuinely vary with UT at fixed driving.
  (2) SAMPLING ALIASING   -- the South samples a different MLT distribution, so
      MLT-|MLat| structure is misattributed to UT.

Decisive test: condition on matched MLT (1-h resolution) and matched driver state,
then ask whether the southern UT-dependence and within-bin scatter of observed
|MLat| persist on a common densely-sampled MLT band (-> geometry) or collapse
toward northern values (-> aliasing).

pandas/numpy/scipy only. Read-only on repo data. seed=0.
"""

import os
import numpy as np
import pandas as pd

np.random.seed(0)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PROC = os.path.join(REPO, "data", "processed")
OUT_CSV = os.path.join(REPO, "outputs", "diagnostics", "hemisphere_offset_test.csv")

# ---- conceptual -> actual column mapping (verified by header inspection) ----
COL_MLAT = "ocb_mlat"                 # signed OCB magnetic latitude (target)
COL_MLT = "ocb_mlt"                   # magnetic local time, 0-24 h
COL_HEMI = "is_northern_hemisphere"   # explicit hemisphere flag (1=N,0=S)
COL_DT = "datetime"                   # crossing timestamp -> hour of day (UT)
COL_BZ = "BZ__GSM_nT"                 # IMF Bz GSM (nT)
COL_SPEED = "FLOW_SPEED__GSE_km/s"    # bulk solar-wind flow speed (km/s)
COL_SYMH = "SYM/H_INDEX_nT"          # SYM/H (nT)
COL_UTSIN = "UT_sin"
COL_UTCOS = "UT_cos"

USECOLS = [COL_DT, COL_MLAT, COL_MLT, COL_HEMI, COL_BZ, COL_SPEED, COL_SYMH,
           COL_UTSIN, COL_UTCOS]

NORTH_FILES = [f"{s}_global_north.csv" for s in ("train", "val", "test")]
SOUTH_FILES = [f"{s}_global_south.csv" for s in ("train", "val", "test")]


def load(files):
    frames = []
    used = []
    for f in files:
        p = os.path.join(PROC, f)
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, usecols=lambda c: c in USECOLS, low_memory=False)
        frames.append(df)
        used.append((f, len(df)))
    return pd.concat(frames, ignore_index=True), used


def hr(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# =====================================================================
# STEP 0 -- discover data & columns
# =====================================================================
hr("STEP 0 -- DATA & COLUMN DISCOVERY")

north, used_n = load(NORTH_FILES)
south, used_s = load(SOUTH_FILES)

print("Files used (North):")
for f, n in used_n:
    print(f"   {f:30s} rows={n:,}")
print("Files used (South):")
for f, n in used_s:
    print(f"   {f:30s} rows={n:,}")

print(f"\nRaw row counts: North={len(north):,}  South={len(south):,}  "
      f"Total={len(north)+len(south):,}  (expected ~410k N + ~500k S = ~910k)")

print("\ndf.columns (North):")
print(list(north.columns))
print("\ndf.dtypes (North):")
print(north.dtypes)

print("\nCONCEPTUAL -> ACTUAL column mapping:")
mapping = [
    ("OCB MLat / target", COL_MLAT, "signed deg; sign also encodes hemisphere"),
    ("MLT (0-24 h)", COL_MLT, "ocb_mlt is the boundary magnetic local time"),
    ("Hemisphere", COL_HEMI, "explicit flag 1=N/0=S; cross-checked vs sign(ocb_mlat)"),
    ("UT (hour-of-day)", COL_DT, "parse timestamp -> hour; fallback UT_sin/UT_cos"),
    ("IMF Bz GSM (nT)", COL_BZ, "only column with BZ & GSM"),
    ("Flow speed (km/s)", COL_SPEED, "bulk FLOW_SPEED, not a VX/VY/VZ component"),
    ("SYM/H (nT)", COL_SYMH, "only column containing SYM"),
]
for concept, col, why in mapping:
    print(f"   {concept:22s} -> {col:22s} | {why}")

# ---- UT hour-of-day: prefer timestamp, fallback to UT_sin/UT_cos ----
def add_ut(df):
    dt = pd.to_datetime(df[COL_DT], errors="coerce")
    ut = dt.dt.hour + dt.dt.minute / 60.0 + dt.dt.second / 3600.0
    if ut.notna().mean() < 0.5:  # fallback
        ut = (np.arctan2(df[COL_UTSIN], df[COL_UTCOS]) % (2 * np.pi)) / (2 * np.pi) * 24.0
        df["_ut_src"] = "UT_sin/cos"
    else:
        df["_ut_src"] = "timestamp"
    df["ut_hours"] = ut
    return df

north = add_ut(north)
south = add_ut(south)
print(f"\nUT source: North={north['_ut_src'].iloc[0]}, South={south['_ut_src'].iloc[0]}")

# cross-check hemisphere flag vs sign of mlat
for name, df in (("North", north), ("South", south)):
    if COL_HEMI in df.columns:
        agree = ((df[COL_HEMI] == 1) == (df[COL_MLAT] > 0)).mean()
        print(f"   {name}: hemisphere-flag vs sign(ocb_mlat) agreement = {agree:.4f}")

# ---- sanity-check physical ranges ----
hr("STEP 0b -- PHYSICAL RANGE SANITY CHECK")
both = pd.concat([north, south], ignore_index=True)
for col, lo, hi in [(COL_BZ, -20, 20), (COL_SPEED, 250, 900), (COL_SYMH, -150, 50)]:
    s = both[col]
    print(f"   {col:22s} mean={s.mean():8.2f} std={s.std():8.2f} "
          f"min={s.min():8.2f} p1={s.quantile(.01):8.2f} "
          f"p99={s.quantile(.99):8.2f} max={s.max():8.2f} "
          f"[expect ~{lo}..{hi}]")
    if abs(s.mean()) < 0.5 and abs(s.std() - 1.0) < 0.3:
        print(f"   !! WARNING: {col} looks STANDARDIZED (mean~0,std~1).")

# ---- absmlat + drop NaN in used columns ----
USED = [COL_MLAT, COL_MLT, COL_BZ, COL_SPEED, COL_SYMH, "ut_hours"]
for df in (north, south):
    df["absmlat"] = df[COL_MLAT].abs()
north = north.dropna(subset=USED).reset_index(drop=True)
south = south.dropna(subset=USED).reset_index(drop=True)
print(f"\nAfter dropna on used cols: North={len(north):,}  South={len(south):,}")

# =====================================================================
# STEP 1 -- common, densely sampled MLT band
# =====================================================================
hr("STEP 1 -- COMMON DENSE MLT BAND")

mlt_edges = np.arange(0, 25, 1)  # 24 1-h bins
def mlt_hist(df):
    h, _ = np.histogram(df[COL_MLT] % 24, bins=mlt_edges)
    return h

hn = mlt_hist(north)
hs = mlt_hist(south)
med_n = np.median(hn[hn > 0])
med_s = np.median(hs[hs > 0])
thr_n = 0.5 * med_n
thr_s = 0.5 * med_s
dense = (hn >= thr_n) & (hs >= thr_s)
dense_hours = np.where(dense)[0]

print(f"Per-bin median count: North={med_n:.0f} (thr={thr_n:.0f})  "
      f"South={med_s:.0f} (thr={thr_s:.0f})")
print("\n MLT-bin   North_n   South_n   in-band?")
for h in range(24):
    print(f"  [{h:02d}-{h+1:02d})  {hn[h]:8d}  {hs[h]:8d}     "
          f"{'YES' if dense[h] else '.'}")
print(f"\nCommon dense band MLT hours: {list(dense_hours)}")
print(f"In-band counts: North={hn[dense].sum():,}  South={hs[dense].sum():,}")

band_set = set(dense_hours.tolist())
def in_band(df):
    return (np.floor(df[COL_MLT] % 24).astype(int)).isin(band_set)

# =====================================================================
# STEP 2 -- METRIC A: UT modulation of |MLat| at fixed MLT + quiet activity
# =====================================================================
hr("STEP 2 -- METRIC A: UT MODULATION OF |MLat| (fixed MLT, quiet)")

QUIET = 20.0          # |SYM/H| < 20 nT
MIN_UT = 30           # min crossings per UT bin
ut_edges = np.arange(0, 24.0001, 2.0)  # 12 bins of 2h

def metric_a(df, restrict_band):
    """Per 1-h MLT bin: UT curve of mean(absmlat); amplitude & std; count-weighted avg."""
    d = df[df[COL_SYMH].abs() < QUIET].copy()
    if restrict_band:
        d = d[in_band(d)]
    d["mltbin"] = np.floor(d[COL_MLT] % 24).astype(int)
    d["utbin"] = np.clip(np.floor(d["ut_hours"].values / 2.0).astype(int), 0, 11)

    amps, stds, wts = [], [], []
    for mb, g in d.groupby("mltbin"):
        means = g.groupby("utbin")["absmlat"].agg(["mean", "count"])
        means = means[means["count"] >= MIN_UT]
        if len(means) < 2:
            continue
        m = means["mean"].values
        amps.append(m.max() - m.min())
        stds.append(m.std(ddof=0))
        wts.append(int(means["count"].sum()))
    if not amps:
        return np.nan, np.nan, 0
    amps = np.array(amps); stds = np.array(stds); wts = np.array(wts, float)
    amp = np.average(amps, weights=wts)
    std = np.average(stds, weights=wts)
    return amp, std, int(wts.sum())

rows_a = []
print(f"{'hemi':6s} {'range':8s} {'UT_amp(deg)':>12s} {'UT_std(deg)':>12s} {'n':>10s}")
for name, df in (("North", north), ("South", south)):
    for label, rb in (("full", False), ("common", True)):
        amp, std, n = metric_a(df, rb)
        rows_a.append(dict(metric="A", hemi=name, range=label,
                           ut_amp_deg=amp, ut_std_deg=std, n=n))
        print(f"{name:6s} {label:8s} {amp:12.3f} {std:12.3f} {n:10,d}")

# =====================================================================
# STEP 3 -- METRIC B: within-bin |MLat| scatter at matched driver state
# =====================================================================
hr("STEP 3 -- METRIC B: WITHIN-BIN |MLat| SCATTER (matched driver state)")

def assign_driver_bins(df, bz_w, sp_w, sy_w):
    bz = np.floor(df[COL_BZ].values / bz_w).astype(int)
    sp = np.floor(df[COL_SPEED].values / sp_w).astype(int)
    sy = np.floor(df[COL_SYMH].values / sy_w).astype(int)
    return list(zip(bz, sp, sy))

MIN_CELL = 50

def metric_b(restrict_band, bz_w=2.0, sp_w=50.0, sy_w=10.0):
    dn = north[in_band(north)] if restrict_band else north
    ds = south[in_band(south)] if restrict_band else south
    dn = dn.copy(); ds = ds.copy()
    dn["cell"] = assign_driver_bins(dn, bz_w, sp_w, sy_w)
    ds["cell"] = assign_driver_bins(ds, bz_w, sp_w, sy_w)

    gn = dn.groupby("cell")["absmlat"].agg(["std", "count"])
    gs = ds.groupby("cell")["absmlat"].agg(["std", "count"])
    gn = gn[gn["count"] >= MIN_CELL]
    gs = gs[gs["count"] >= MIN_CELL]
    common = gn.index.intersection(gs.index)
    sN = gn.loc[common, "std"].values
    sS = gs.loc[common, "std"].values
    diff = sS - sN
    return common, sN, sS, diff, (bz_w, sp_w, sy_w)

rows_b = []
print(f"{'range':8s} {'cells':>7s} {'medSigN':>9s} {'medSigS':>9s} "
      f"{'medDsig':>9s} {'IQR_Dsig':>18s}  bins(Bz,V,SYMH)")
for label, rb in (("full", False), ("common", True)):
    bz_w, sp_w, sy_w = 2.0, 50.0, 10.0
    common, sN, sS, diff, widths = metric_b(rb, bz_w, sp_w, sy_w)
    if len(common) < 20:  # coarsen x2 if too sparse
        bz_w, sp_w, sy_w = 4.0, 100.0, 20.0
        common, sN, sS, diff, widths = metric_b(rb, bz_w, sp_w, sy_w)
    if len(common) == 0:
        print(f"{label:8s}  no matched cells")
        rows_b.append(dict(metric="B", range=label, n_cells=0))
        continue
    q1, q3 = np.percentile(diff, [25, 75])
    medN, medS, medD = np.median(sN), np.median(sS), np.median(diff)
    rows_b.append(dict(metric="B", range=label, n_cells=int(len(common)),
                       med_sigma_N=medN, med_sigma_S=medS, med_dsigma=medD,
                       dsigma_q1=q1, dsigma_q3=q3,
                       bins=f"{widths[0]}/{widths[1]}/{widths[2]}"))
    print(f"{label:8s} {len(common):7d} {medN:9.3f} {medS:9.3f} {medD:9.3f} "
          f"[{q1:7.3f},{q3:7.3f}]  {widths[0]}/{widths[1]}/{widths[2]}")

# =====================================================================
# STEP 4 -- summary
# =====================================================================
A = {(r["hemi"], r["range"]): r for r in rows_a}
B = {r["range"]: r for r in rows_b}

# interpretation logic
aN_full = A[("North", "full")]["ut_amp_deg"]
aS_full = A[("South", "full")]["ut_amp_deg"]
aN_com = A[("North", "common")]["ut_amp_deg"]
aS_com = A[("South", "common")]["ut_amp_deg"]
dS_full = B["full"].get("med_dsigma", np.nan)
dS_com = B["common"].get("med_dsigma", np.nan)

# excess of South over North on common band, relative to full-band excess
ut_excess_full = aS_full - aN_full
ut_excess_com = aS_com - aN_com
ut_retained = ut_excess_com / ut_excess_full if ut_excess_full else np.nan

sig_excess_full = dS_full
sig_excess_com = dS_com
sig_retained = (sig_excess_com / sig_excess_full
                if sig_excess_full not in (0, np.nan) and not np.isnan(sig_excess_full)
                else np.nan)

def verdict(retained):
    if np.isnan(retained):
        return "indeterminate"
    if retained >= 0.6:
        return "PERSISTS"
    if retained <= 0.3:
        return "COLLAPSES"
    return "PARTIAL"

ut_v = verdict(ut_retained)
sig_v = verdict(sig_retained)

if ut_v == "PERSISTS" and sig_v in ("PERSISTS", "PARTIAL"):
    interp = ("Southern UT amplitude and within-bin scatter excess PERSIST on the "
              "common densely-sampled MLT band at matched driver state. This points to "
              "LARGELY REAL GEOMETRIC (pole-offset) MODULATION; sampling aliasing is "
              "secondary.")
elif ut_v == "COLLAPSES" and sig_v in ("COLLAPSES", "PARTIAL"):
    interp = ("Southern UT amplitude and scatter excess COLLAPSE toward northern values "
              "once restricted to the common MLT band, so the apparent UT dominance is "
              "LARGELY SAMPLING ALIASING (different MLT sampling misattributed to UT).")
else:
    interp = (f"MIXED result: UT-amplitude excess {ut_v} (retains "
              f"{ut_retained:.0%} of full-band excess) while scatter excess {sig_v} "
              f"(retains {sig_retained:.0%}). The dominant driver is "
              f"{'geometry' if ut_retained and ut_retained>0.5 else 'aliasing'}, "
              f"but the other contributes materially.")

hr("HEMISPHERE OFFSET TEST -- SUMMARY")
print("COLUMN MAPPING:")
for concept, col, why in mapping:
    print(f"   {concept:22s} -> {col}")
print(f"   UT source: timestamp ({COL_DT}) -> hour-of-day")

print(f"\nROW COUNTS (after dropna): North={len(north):,}  South={len(south):,}  "
      f"Total={len(north)+len(south):,}")
print(f"COMMON MLT BAND (hours): {list(dense_hours)}")

print("\nMETRIC A -- UT amplitude of mean(|MLat|) at fixed 1-h MLT, quiet |SYM/H|<20:")
print(f"   FULL   MLT: North={aN_full:.3f} deg   South={aS_full:.3f} deg   "
      f"(S-N excess={ut_excess_full:+.3f})")
print(f"   COMMON MLT: North={aN_com:.3f} deg   South={aS_com:.3f} deg   "
      f"(S-N excess={ut_excess_com:+.3f})")
print(f"   -> South UT-amplitude excess retained on common band: {ut_retained:.0%}  [{ut_v}]")

print("\nMETRIC B -- within-bin std(|MLat|) at matched driver cells:")
print(f"   FULL   MLT: medSigN={B['full'].get('med_sigma_N',np.nan):.3f}  "
      f"medSigS={B['full'].get('med_sigma_S',np.nan):.3f}  "
      f"medDsig(S-N)={dS_full:+.3f}  ({B['full'].get('n_cells',0)} cells)")
print(f"   COMMON MLT: medSigN={B['common'].get('med_sigma_N',np.nan):.3f}  "
      f"medSigS={B['common'].get('med_sigma_S',np.nan):.3f}  "
      f"medDsig(S-N)={dS_com:+.3f}  ({B['common'].get('n_cells',0)} cells)")
print(f"   -> South scatter excess retained on common band: "
      f"{sig_retained if not np.isnan(sig_retained) else float('nan'):.0%}  [{sig_v}]")

print("\nINTERPRETATION:")
print("   " + interp)
print("=" * 78)

# ---- write csv ----
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
out = pd.DataFrame(rows_a + rows_b)
out.to_csv(OUT_CSV, index=False)
print(f"\nWrote {OUT_CSV}")
