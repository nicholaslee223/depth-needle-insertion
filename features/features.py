"""
Feature extraction: turns one simulated insertion (raw A-line, force and needle-travel arrays) into a short,
fixed-length feature vector.

Only signals a real system could measure are used. The simulator's ground truth (true fat thickness, tissue
stiffness, true tip position) is never a feature; it is only used for the labels and for grouping by phantom.

  Task 1 features (13): ultrasound only
  Task 2 features (15): ultrasound + force + needle travel
"""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, hilbert

from simulator.params import P

C, FS = P["planner.c_assumed_m_s"], P["us.fs_Hz"]      # 1540 m/s assumed sound speed; 60 MHz sampling
FALLBACK = P["planner.fallback_boundary_mm"]           # depth the rule uses when it finds no echo (14 mm)


def load(path):
    """Read one simulated dataset folder: episodes.csv (one row per insertion) and dataset.npz (raw signals)."""
    return pd.read_csv(f"{path}/episodes.csv"), np.load(f"{path}/dataset.npz")


def us_features(meta, d):
    """13 ultrasound features: the rule's estimate, its quality, and the 4 strongest echoes below the skin."""
    t = np.arange(d["us_rf"].shape[1]) / FS                      # sample times (s)
    env = np.abs(hilbert(d["us_rf"].astype(float), axis=1))     # echo envelope of each A-line
    # time the pulse reaches the skin, after crossing the gel standoff
    t_surf = (meta.gap_est_mm.to_numpy() - P["cad.probe_ahead_of_tip_mm"]) * 2e-3 / P["standoff.c_m_s"]
    rows = []
    for i in range(len(meta)):
        depth = (t - t_surf[i]) * C / 2 * 1e3                      # mm below the skin surface, at 1540 m/s
        win = (depth > 4.0) & (depth < 40.0)                        # skip the skin ring-down
        e, z = env[i][win], depth[win]
        pk, _ = find_peaks(e, distance=40)                          # 40 samples = 0.5 mm
        top = pk[np.argsort(e[pk])[::-1][:4]] if len(pk) else np.array([], int)   # 4 tallest echoes
        r = {}
        for k in range(4):
            r[f"echo{k + 1}_mm"] = z[top[k]] if k < len(top) else np.nan
            r[f"echo{k + 1}_amp"] = np.log10(e[top[k]] + 1e-4) if k < len(top) else np.nan
        rows.append(r)
    # the rule's own estimate; when it found no echo it falls back to a fixed 14 mm
    det = meta.us_detected.to_numpy().astype(bool)
    X = pd.DataFrame(dict(rule_est_mm=np.where(det, meta.us_boundary_est_mm, FALLBACK), snr=meta.us_snr,
                          missed=(~det).astype(float), scans=meta.us_scans, gap_est_mm=meta.gap_est_mm))
    return pd.concat([X, pd.DataFrame(rows)], axis=1)


def force_features(meta, d):
    """Force and stage features: contact, puncture drops, final force, travel after each event."""
    rows = []
    for i in range(len(meta)):
        n = d["n_samples"][i]
        s, f = d["stage_mm"][i, :n].astype(float), d["force_N"][i, :n].astype(float)
        stop = int(np.argmax(s)) + 1                                # end of the forward stroke
        s, fm, fd = s[:stop], f[:stop], f[stop:]                    # fd = force during the dwell after stopping
        fs = np.convolve(fm, np.ones(25) / 25, mode="same")         # light smoothing of the load cell signal
        contact = s[np.argmax(fs > 0.03)]                           # skin contact: force first rises above 0.03 N
        pk, pr = find_peaks(fs, prominence=0.05)                    # a puncture = force peak followed by a drop
        drops = [p for p in pk if s[p] > contact]
        drop_size = [fs[p] - fs[p:min(p + 400, len(fs))].min() for p in drops]
        last = s[drops[-1]] if drops else contact
        rows.append(dict(peak_N=fs.max(), final_N=fs[s > s[-1] - 1.0].mean(),
                         dwell_N=fd[-100:].mean() if len(fd) else np.nan, n_drops=len(drops),
                         max_drop_N=max(drop_size) if drops else 0.0,
                         first_drop_mm=(s[drops[0]] - contact) if drops else np.nan,
                         travel_after_contact_mm=s[-1] - contact, travel_after_last_drop_mm=s[-1] - last,
                         contact_minus_gap_mm=contact - meta.gap_est_mm[i]))
    F = pd.DataFrame(rows)
    F["commanded_travel_mm"] = meta.commanded_travel_mm
    F["planned_depth_mm"] = meta.planned_depth_mm
    return F


def featurize(path):
    """Build both feature matrices for a dataset folder. Returns (meta, X1 for Task 1, X2 for Task 2)."""
    meta, d = load(path)
    U = us_features(meta, d)
    F = force_features(meta, d)
    X1 = U                                                          # Task 1: 13 ultrasound features
    X2 = pd.concat([U[["rule_est_mm", "snr", "missed"]], F, U[["gap_est_mm"]]], axis=1)   # Task 2: 15 features
    return meta, X1, X2


def impute(Xtr, Xte):
    """Fill missing values (for example a missing echo) with the training medians, so test data never leaks in."""
    med = Xtr.median()
    return Xtr.fillna(med), Xte.fillna(med)
