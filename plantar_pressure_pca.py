"""
Plantar-pressure feature extraction and PCA/LDA for WearGaitPD.
================================================================
Feature plan per task (228 features) - REWRITTEN to use OVER-TIME /
time-domain features (peak, loading/unloading rate, duty cycle, CV, CoP
path/velocity/ellipse) instead of plain mean/std, per plantar-pressure &
CoP literature for PD gait. Units are standardised (z-score) in
run_pca_lda() before PCA, so the mismatched units are handled there.
  A. 32 pressure channels (LPressure1-16, RPressure1-16)
     x 6: peak, mean, duty_active, loading_rate, unloading_rate, cv
     = 192 features

  B. CoP channels (LCoP_X/Y, RCoP_X/Y)
     Per-axis: range, rms, mean_velocity        (4 channels x 3 = 12)
     2D combined: path_length, mean_velocity, rms_dist, ellipse_area
                  (L+R x 4 = 8)
     = 20 features

  C. Total force (LTotalForce, RTotalForce)
     x 6: peak, mean, loading_rate, unloading_rate, dom_freq, cv
     = 12 features

  D. L/R Asymmetry (derived)
     pressure_asym, cop_x_asym, cop_y_asym, totalforce_asym
     = 4 features

Total: 228 per task x 5 tasks x ~175 subjects

Usage from the repository root:
  python plantar_pressure_pca.py
  python plantar_pressure_pca.py --tasks tug selfpace tandemgait
  python plantar_pressure_pca.py --task tug --groups pressure cop
  python plantar_pressure_pca.py --data-dir path/to/download_data
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis
from scipy.signal import welch
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

# -- Config --------------------------------------------------------------------

DATA_DIR    = "./download_data"
CONTROL_DIR = os.path.join(DATA_DIR, "Control")
PD_DIR      = os.path.join(DATA_DIR, "PD")
RESULTS_DIR = "./results"
FS          = 100   # Hz
MIN_SAMPLES = 100   # minimum valid (non-NaN) samples to compute features

ALL_TASKS = [
    "tug", "selfpace", "hurriedpace", "selfpace_matturn", "tandemgait",
]

# Channel groups
PRESSURE_L = [f"LPressure{i}" for i in range(1, 17)]
PRESSURE_R = [f"RPressure{i}" for i in range(1, 17)]
COP_COLS   = ["LCoP_X", "LCoP_Y", "RCoP_X", "RCoP_Y"]
TOTAL_COLS = ["LTotalForce", "RTotalForce"]

# Feature names (for interpretability)
# --- REWRITTEN: time-domain / over-time features instead of plain mean/var ---
# Rationale (literature on plantar-pressure & CoP for PD gait):
#   * mean/std collapse the time axis. Peak, loading/unloading rate, duty
#     cycle, CV, CoP path/velocity/ellipse capture HOW the signal evolves
#     over time, which is what discriminates PD gait.
#   * StandardScaler in run_pca_lda() already z-scores every column, so the
#     mismatched units (pressure, N, metres, s^-1) are handled before PCA.
PRESSURE_STATS = ["peak", "mean", "duty_active", "loading_rate",
                  "unloading_rate", "cv"]
COP_AXIS_STATS = ["range", "rms", "mean_velocity"]
COP_2D_STATS   = ["path_length", "mean_velocity", "rms_dist", "ellipse_area"]
TOTAL_STATS    = ["peak", "mean", "loading_rate", "unloading_rate",
                  "dom_freq", "cv"]
ASYM_NAMES     = ["pressure_asym", "cop_x_asym", "cop_y_asym", "totalforce_asym"]

N_FEAT_PER_TASK = (
    len(PRESSURE_L + PRESSURE_R) * len(PRESSURE_STATS) +  # 192
    len(COP_COLS) * len(COP_AXIS_STATS) +                  # 12
    2 * len(COP_2D_STATS) +                                # 8  (L + R)
    len(TOTAL_COLS) * len(TOTAL_STATS) +                   # 12
    len(ASYM_NAMES)                                        # 4
)  # = 228


# ===============================================================================
# Helper: get clean numeric array (NaN-aware)
# ===============================================================================

def to_clean(series) -> np.ndarray:
    """Convert column to float array, preserving NaNs."""
    return pd.to_numeric(series, errors="coerce").values.astype(float)


def dropna(arr: np.ndarray) -> np.ndarray:
    return arr[~np.isnan(arr)]


# ===============================================================================
# A. Pressure sensor over-time features (6 per channel)
# ===============================================================================

def pressure_stats(arr: np.ndarray) -> list:
    """
    Over-time features from ONE pressure channel (16 per foot).
    NaN padding is dropped first (interior NaNs are negligible here).

      peak           : max pressure at this sensor (peak loading)
      mean           : average load (kept as a magnitude baseline)
      duty_active    : fraction of time the sensor is loaded (>5% of its
                       own peak) -> how LONG this region bears load
      loading_rate   : max positive slope (pressure/s) -> how fast it loads
      unloading_rate : max negative slope (pressure/s) -> how fast it unloads
      cv             : std/mean -> stride-to-stride variability (PD marker)
    """
    valid = dropna(arr)
    if len(valid) < MIN_SAMPLES:
        return [np.nan] * 6
    peak = float(np.max(valid))
    mean_v = float(np.mean(valid))
    duty = float(np.mean(valid > 0.05 * peak)) if peak > 0 else 0.0
    d = np.diff(valid) * FS
    loading_rate = float(np.max(d)) if d.size else 0.0
    unloading_rate = float(np.min(d)) if d.size else 0.0
    cv = float(np.std(valid) / mean_v) if mean_v > 1e-9 else 0.0
    return [peak, mean_v, duty, loading_rate, unloading_rate, cv]


# ===============================================================================
# B. CoP features
# ===============================================================================

def cop_axis_stats(arr: np.ndarray) -> list:
    """
    3 per-axis CoP features (X or Y of one foot):
      range        : sway amplitude (max - min)
      rms          : RMS displacement about the mean (dispersion)
      mean_velocity: mean |delta| per second along this axis (CoP speed)
    """
    valid = dropna(arr)
    if len(valid) < MIN_SAMPLES:
        return [np.nan] * 3
    rng = float(np.max(valid) - np.min(valid))
    centred = valid - np.mean(valid)
    rms = float(np.sqrt(np.mean(centred ** 2)))
    mean_velocity = float(np.mean(np.abs(np.diff(valid))) * FS)
    return [rng, rms, mean_velocity]


def cop_2d_stats(x_arr: np.ndarray, y_arr: np.ndarray) -> list:
    """
    4 2D CoP-trajectory features (the posturography gold standard).
    Drops NaN pairs first (need a contiguous trajectory).
      path_length  : total length of the CoP path
      mean_velocity: mean speed of the CoP (path per second)
      rms_dist     : RMS distance from the mean CoP position
      ellipse_area : 95% confidence-ellipse (sway) area
    """
    mask  = ~(np.isnan(x_arr) | np.isnan(y_arr))
    x, y  = x_arr[mask], y_arr[mask]
    if len(x) < MIN_SAMPLES:
        return [np.nan] * 4

    # Path length: sum of Euclidean distances between consecutive points
    dx = np.diff(x)
    dy = np.diff(y)
    step_dists   = np.sqrt(dx ** 2 + dy ** 2)
    path_length  = float(np.sum(step_dists))

    # Mean velocity (distance per sample, then convert to per second)
    mean_velocity = float(np.mean(step_dists) * FS)

    # RMS distance from mean position
    cx, cy   = np.mean(x), np.mean(y)
    rms_dist = float(np.sqrt(np.mean((x - cx) ** 2 + (y - cy) ** 2)))

    # 95% confidence ellipse area = pi * chi2_2(0.95) * sqrt(det(cov))
    # chi2 with 2 dof at 0.95 = 5.991
    cov = np.cov(x, y)
    det = float(np.linalg.det(cov))
    ellipse_area = float(np.pi * 5.991 * np.sqrt(det)) if det > 0 else 0.0

    return [path_length, mean_velocity, rms_dist, ellipse_area]


# ===============================================================================
# C. Total force over-time features (6 per channel)
# ===============================================================================

def total_force_stats(arr: np.ndarray) -> list:
    """
    6 over-time features from one TotalForce channel:
      peak           : max total force (peak GRF-like loading)
      mean           : average force (magnitude baseline)
      loading_rate   : max positive slope (force/s) -> impact / rate of loading
      unloading_rate : max negative slope (force/s) -> rate of push-off release
      dom_freq       : dominant frequency (step rhythm / cadence)
      cv             : std/mean -> step-to-step force variability
    """
    valid = dropna(arr)
    if len(valid) < MIN_SAMPLES:
        return [np.nan] * 6

    peak = float(np.max(valid))
    mean_v = float(np.mean(valid))

    d = np.diff(valid) * FS
    loading_rate = float(np.max(d)) if d.size else 0.0
    unloading_rate = float(np.min(d)) if d.size else 0.0

    # Dominant frequency (step rhythm) - needs clean contiguous signal
    try:
        freqs, psd = welch(valid, fs=FS, nperseg=min(256, len(valid)))
        dom_freq   = float(freqs[np.argmax(psd)])
    except Exception:
        dom_freq = np.nan

    cv = float(np.std(valid) / mean_v) if mean_v > 1e-9 else 0.0

    return [peak, mean_v, loading_rate, unloading_rate, dom_freq, cv]


# ===============================================================================
# D. L/R Asymmetry (4 derived features)
# ===============================================================================

def asymmetry_features(df: pd.DataFrame) -> list:
    """4 asymmetry features derived from L vs R signals."""
    def safe_asym_ratio(l_arr, r_arr):
        lv, rv = dropna(to_clean(l_arr)), dropna(to_clean(r_arr))
        if len(lv) < MIN_SAMPLES or len(rv) < MIN_SAMPLES:
            return np.nan
        ml, mr = np.mean(lv), np.mean(rv)
        denom = ml + mr
        return float(abs(ml - mr) / denom) if denom > 0 else np.nan

    def safe_diff(l_arr, r_arr):
        lv, rv = dropna(to_clean(l_arr)), dropna(to_clean(r_arr))
        if len(lv) < MIN_SAMPLES or len(rv) < MIN_SAMPLES:
            return np.nan
        return float(abs(np.mean(lv) - np.mean(rv)))

    # Pressure asymmetry: mean of all L sensors vs mean of all R sensors
    l_pres = np.concatenate([dropna(to_clean(df[c])) for c in PRESSURE_L if c in df.columns])
    r_pres = np.concatenate([dropna(to_clean(df[c])) for c in PRESSURE_R if c in df.columns])
    if len(l_pres) > 0 and len(r_pres) > 0:
        ml, mr = np.mean(l_pres), np.mean(r_pres)
        pres_asym = float(abs(ml - mr) / (ml + mr)) if (ml + mr) > 0 else np.nan
    else:
        pres_asym = np.nan

    cop_x_asym = safe_diff(
        df["LCoP_X"] if "LCoP_X" in df.columns else pd.Series(dtype=float),
        df["RCoP_X"] if "RCoP_X" in df.columns else pd.Series(dtype=float),
    )
    cop_y_asym = safe_diff(
        df["LCoP_Y"] if "LCoP_Y" in df.columns else pd.Series(dtype=float),
        df["RCoP_Y"] if "RCoP_Y" in df.columns else pd.Series(dtype=float),
    )
    tf_asym = safe_asym_ratio(
        df["LTotalForce"] if "LTotalForce" in df.columns else pd.Series(dtype=float),
        df["RTotalForce"] if "RTotalForce" in df.columns else pd.Series(dtype=float),
    )

    return [pres_asym, cop_x_asym, cop_y_asym, tf_asym]


# ===============================================================================
# Main feature extractor for one CSV file
# ===============================================================================

def extract_features(df: pd.DataFrame):
    """
    Extract pressure features from one dataframe.
    Returns None if LPressure1 not present (file lacks insole data).
    """
    # -- Data quality gate: must have insole data ------------------------------
    if "LPressure1" not in df.columns:
        return None

    features = []

    # -- A. Pressure sensors ---------------------------------------------------
    for col in PRESSURE_L + PRESSURE_R:
        if col in df.columns:
            features.extend(pressure_stats(to_clean(df[col])))
        else:
            features.extend([np.nan] * len(PRESSURE_STATS))

    # -- B. CoP per-axis -------------------------------------------------------
    for col in COP_COLS:
        if col in df.columns:
            features.extend(cop_axis_stats(to_clean(df[col])))
        else:
            features.extend([np.nan] * len(COP_AXIS_STATS))

    # -- B. CoP 2D (L and R separately) ---------------------------------------
    for x_col, y_col in [("LCoP_X", "LCoP_Y"), ("RCoP_X", "RCoP_Y")]:
        if x_col in df.columns and y_col in df.columns:
            features.extend(cop_2d_stats(to_clean(df[x_col]), to_clean(df[y_col])))
        else:
            features.extend([np.nan] * len(COP_2D_STATS))

    # -- C. Total force --------------------------------------------------------
    for col in TOTAL_COLS:
        if col in df.columns:
            features.extend(total_force_stats(to_clean(df[col])))
        else:
            features.extend([np.nan] * len(TOTAL_STATS))

    # -- D. Asymmetry ----------------------------------------------------------
    features.extend(asymmetry_features(df))

    return np.array(features, dtype=float)


# ===============================================================================
# File helpers
# ===============================================================================

def find_file(subject_id: str, task: str, group: str):
    folder = CONTROL_DIR if group == "Control" else PD_DIR
    path   = os.path.join(folder, f"{subject_id}_{task}.csv")
    if os.path.exists(path):
        return path
    matches = [m for m in glob.glob(os.path.join(folder, f"*{subject_id}*{task}*.csv"))
               if "_mat" not in os.path.basename(m) or task.endswith("_mat")]
    return matches[0] if matches else None


def discover_subjects():
    subjects = []
    for folder, group in [(CONTROL_DIR, "Control"), (PD_DIR, "PD")]:
        for fpath in sorted(glob.glob(os.path.join(folder, "*.csv"))):
            fname   = os.path.basename(fpath).replace(".csv", "")
            stripped = fname
            for task in sorted(ALL_TASKS, key=len, reverse=True):
                if stripped.endswith("_" + task):
                    sid = stripped[: -(len(task) + 1)].strip()
                    if not any(s["subject_id"] == sid for s in subjects):
                        subjects.append({"subject_id": sid, "group": group})
                    break
    return subjects


# ===============================================================================
# Build feature matrix
# ===============================================================================

def feature_names_for_tasks(tasks):
    """Return feature names in exactly the same order as extracted values."""
    names = []
    for task in tasks:
        for channel in PRESSURE_L + PRESSURE_R:
            names.extend(
                f"{task}__pres__{channel}_{stat}" for stat in PRESSURE_STATS
            )
        for channel in COP_COLS:
            names.extend(
                f"{task}__cop_ax__{channel}_{stat}" for stat in COP_AXIS_STATS
            )
        for side in ("L", "R"):
            names.extend(
                f"{task}__cop2d__{side}_{stat}" for stat in COP_2D_STATS
            )
        for side in ("L", "R"):
            names.extend(
                f"{task}__total__{side}_{stat}" for stat in TOTAL_STATS
            )
        names.extend(f"{task}__asym__{name}" for name in ASYM_NAMES)
    return names


def build_matrix(tasks):
    subjects   = discover_subjects()
    nan_block  = np.full(N_FEAT_PER_TASK, np.nan)
    coverage   = {t: 0 for t in tasks}
    rows, labels, subj_ids = [], [], []

    n_total   = len(subjects)
    n_no_insole = 0

    print(f"\n  Subjects: {len(subjects)} | Tasks: {tasks}")
    print(f"  Features per task: {N_FEAT_PER_TASK} | Total: {N_FEAT_PER_TASK * len(tasks)}")

    for s in subjects:
        parts      = []
        has_valid  = False

        for task in tasks:
            path = find_file(s["subject_id"], task, s["group"])
            if path is None:
                parts.append(nan_block.copy())
                continue
            try:
                df = pd.read_csv(path, low_memory=False)
            except Exception:
                parts.append(nan_block.copy())
                continue

            feat = extract_features(df)
            if feat is None:
                parts.append(nan_block.copy())
                continue

            parts.append(feat)
            coverage[task] += 1
            has_valid = True

        if not has_valid:
            n_no_insole += 1
            continue

        rows.append(np.concatenate(parts))
        labels.append(s["group"])
        subj_ids.append(s["subject_id"])

    print(f"\n  Skipped (no insole): {n_no_insole}/{n_total}")
    print(f"  Used in analysis  : {len(rows)}")
    print(f"\n  Task coverage:")
    for t, n in coverage.items():
        print(f"    {t:<25}: {n}/{len(rows)}")

    X          = np.vstack(rows)
    y          = np.array(labels)
    feat_names = feature_names_for_tasks(tasks)

    return X, y, subj_ids, feat_names


# ===============================================================================
# QC
# ===============================================================================

def qc_filter(X, y, subj_ids,
              max_nan_col=0.3, max_nan_row=0.5):
    n_feat = X.shape[1]
    keep_c = np.isnan(X).mean(axis=0) <= max_nan_col
    X      = X[:, keep_c]
    print(f"\n  QC: dropped {(~keep_c).sum()}/{n_feat} columns (>{max_nan_col*100:.0f}% NaN)")

    keep_r = np.isnan(X).mean(axis=1) <= max_nan_row
    dropped = [subj_ids[i] for i in range(len(subj_ids)) if not keep_r[i]]
    if dropped:
        print(f"  QC: dropped {len(dropped)} subjects: {dropped}")
    X        = X[keep_r]
    y        = y[keep_r]
    subj_ids = [s for s, k in zip(subj_ids, keep_r) if k]

    print(f"  After QC: {X.shape[0]} subjects x {X.shape[1]} features")
    print(f"  Classes : HC={np.sum(y=='Control')}, PD={np.sum(y=='PD')}")
    return X, y, subj_ids


# ===============================================================================
# PCA + LDA
# ===============================================================================

def run_pca_lda(X, y, subj_ids, label,
                var_thresh=0.80, n_comp_max=40, n_folds=5, n_pcs=None):
    imputer = SimpleImputer(strategy="median")
    X_imp   = imputer.fit_transform(X)
    scaler  = StandardScaler()
    X_sc    = scaler.fit_transform(X_imp)

    n_comp     = min(n_comp_max, X_sc.shape[0] - 1, X_sc.shape[1])
    pca        = PCA(n_components=n_comp)
    X_pca_full = pca.fit_transform(X_sc)

    cum_var = np.cumsum(pca.explained_variance_ratio_)
    cv     = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

    # -- majority-class baseline: the number LDA must beat to mean anything --
    base = max(np.mean(y == "PD"), np.mean(y == "Control"))
    print(f"\n  Majority-class baseline (always-guess-bigger-class): {base:.3f}")

    # -- how many PCs to feed LDA --
    if n_pcs is not None:                       # explicit override (--lda-pcs)
        n_keep = min(n_pcs, n_comp)
        rule = f"fixed --lda-pcs={n_pcs}"
    else:                                        # variance rule (--variance)
        n_keep = min(int(np.searchsorted(cum_var, var_thresh)) + 1, n_comp)
        rule = f"{var_thresh*100:.0f}% cumulative variance"
    X_pca   = X_pca_full[:, :n_keep]
    n_95 = min(int(np.searchsorted(cum_var, 0.95)) + 1, n_comp)
    print(f"\n  PCA variance thresholds:")
    print(f"    80% -> {min(int(np.searchsorted(cum_var,0.80))+1, n_comp)} PCs")
    print(f"    90% -> {min(int(np.searchsorted(cum_var,0.90))+1, n_comp)} PCs")
    print(f"    95% -> {n_95} PCs")
    print(f"    99% -> {min(int(np.searchsorted(cum_var,0.99))+1, n_comp)} PCs")
    print(f"  -> LDA uses {n_keep} PCs  (rule: {rule})")

    # -- scan: 5-fold CV vs #PCs, so you can SEE how the choice matters --
    print("\n  CV vs #PCs (pick the knee, not the max):")
    for c in [n for n in (5, 10, 15, 20, 25, 30, 35, 40) if n <= n_comp]:
        sc = cross_val_score(LinearDiscriminantAnalysis(),
                             X_pca_full[:, :c], y, cv=cv, scoring="accuracy")
        flag = "  <- current" if c == n_keep else ""
        print(f"    {c:3d} PCs: {sc.mean():.3f} +/- {sc.std():.3f}{flag}")

    lda   = LinearDiscriminantAnalysis(n_components=1)
    X_lda = lda.fit_transform(X_pca, y)

    scores = cross_val_score(LinearDiscriminantAnalysis(), X_pca, y,
                             cv=cv, scoring="accuracy")
    print(f"\n  {n_folds}-fold CV: {scores.mean():.3f} +/- {scores.std():.3f}"
          f"  (baseline {base:.3f})")
    print(f"  Per fold: {[f'{s:.3f}' for s in scores]}")

    acc = scores.mean()
    verdict = ("excellent" if acc >= 0.85 else
               "good" if acc >= 0.70 else
               "marginal" if acc >= 0.60 else "poor")
    print(f"  Result: {verdict}")

    return dict(imputer=imputer, scaler=scaler, pca=pca, lda=lda,
                X_pca=X_pca, X_pca_full=X_pca_full, X_lda=X_lda,
                y=y, subject_ids=subj_ids, cv_scores=scores,
                n_components_kept=n_keep, n_95=n_95)


# ===============================================================================
# Plots
# ===============================================================================

_C = {"Control": "#2196F3", "PD": "#F44336"}
_M = {"Control": "o",       "PD": "s"}


def plot_pca(result, label, path):
    Xp, y, pca = result["X_pca_full"], result["y"], result["pca"]
    ev = pca.explained_variance_ratio_ * 100
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"PCA - {label}", fontsize=13, fontweight="bold")
    for lbl in np.unique(y):
        m = y == lbl
        ax.scatter(Xp[m,0], Xp[m,1], c=_C[lbl], marker=_M[lbl],
                   label=lbl, alpha=0.8, edgecolors="white", s=65)
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({ev[1]:.1f}%)")
    ax.set_title("PC1 vs PC2"); ax.legend(); ax.grid(True, alpha=0.3)
    n = min(len(ev), 30)
    ax2.bar(range(1, n+1), ev[:n], color="#7E57C2", alpha=0.8)
    ax2.plot(range(1, n+1), np.cumsum(ev[:n]), "o-", color="#FF7043",
             markersize=4, label="Cumulative")
    ax2.axhline(80, color="gray", lw=0.8, ls="--")
    ax2.set_title("Scree Plot"); ax2.legend(); ax2.grid(True, alpha=0.3, axis="y")
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved -> {path}")


def plot_lda(result, label, path):
    Xl, y, sc = result["X_lda"], result["y"], result["cv_scores"]
    ctrl, pd_ = Xl[y=="Control",0], Xl[y=="PD",0]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"LDA - {label}  |  CV: {sc.mean():.1%} +/- {sc.std():.1%}",
                 fontsize=13, fontweight="bold")
    ax.hist(ctrl, bins=20, alpha=0.55, color=_C["Control"],
            label=f"Control (n={len(ctrl)}, mean={ctrl.mean():.2f})")
    ax.hist(pd_,  bins=20, alpha=0.55, color=_C["PD"],
            label=f"PD (n={len(pd_)}, mean={pd_.mean():.2f})")
    ax.axvline(ctrl.mean(), color="#1565C0", lw=2, ls="--")
    ax.axvline(pd_.mean(),  color="#B71C1C", lw=2, ls="--")
    ax.set_title("LD1 Distribution"); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    np.random.seed(0)
    jc = np.random.uniform(-0.18, 0.18, len(ctrl))
    jp = np.random.uniform(-0.18, 0.18, len(pd_))
    ax2.scatter(ctrl, jc,    c=_C["Control"], alpha=0.75, s=55, label="Control")
    ax2.scatter(pd_,  1+jp,  c=_C["PD"],      alpha=0.75, s=55, marker="s", label="PD")
    ax2.set_yticks([0,1]); ax2.set_yticklabels(["Control","PD"])
    ax2.set_title("Per-subject LD1"); ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3, axis="x")
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved -> {path}")


def save_pca_loadings(result, feat_names, prefix, n_top=20, min_pc_var=1.0):
    """
    Save the top feature loadings per PC and the complete loading matrix.
    """
    pca = result["pca"]
    ev  = pca.explained_variance_ratio_ * 100
    cum = np.cumsum(ev)
    n_pc = pca.n_components_

    # Only print PCs that individually explain at least min_pc_var%.
    print(f"\n  -- PCA loadings: top {n_top} features per PC --")
    n_show = int(np.sum(ev >= min_pc_var))
    n_show = max(1, min(n_show, n_pc))
    print(
        f"  Showing {n_show} PCs that each explain at least "
        f"{min_pc_var:.0f}% variance"
    )
    for pc_idx in range(n_show):
        loadings = pca.components_[pc_idx]
        top_idx  = np.argsort(np.abs(loadings))[::-1][:n_top]
        print(
            f"\n  PC{pc_idx+1} ({ev[pc_idx]:.1f}% variance, "
            f"{cum[pc_idx]:.1f}% cumulative):"
        )
        for rank, idx in enumerate(top_idx):
            name = feat_names[idx] if idx < len(feat_names) else f"feat_{idx}"
            sign = "+" if loadings[idx] > 0 else "-"
            print(f"    #{rank+1:<2}  {sign}{abs(loadings[idx]):.4f}  {name}")

    # Top feature ranking for every PC.
    rows = []
    for pc_idx in range(n_pc):
        loadings = pca.components_[pc_idx]
        top_idx  = np.argsort(np.abs(loadings))[::-1][:n_top]
        for rank, idx in enumerate(top_idx):
            name = feat_names[idx] if idx < len(feat_names) else f"feat_{idx}"
            rows.append({
                "PC":        f"PC{pc_idx+1}",
                "variance%": round(ev[pc_idx], 2),
                "cum_var%":  round(cum[pc_idx], 2),
                "rank":      rank + 1,
                "feature":   name,
                "loading":   round(loadings[idx], 6),
                "abs_loading": round(abs(loadings[idx]), 6),
            })
    df_top = pd.DataFrame(rows)
    path1  = os.path.join(RESULTS_DIR, prefix, "pca_top_loadings.csv")
    df_top.to_csv(path1, index=False)
    print(f"\n  Saved -> {path1}  ({len(df_top)} rows: {n_pc} PCs x top{n_top})")

    # Complete feature-by-PC loading matrix.
    fn_list  = [feat_names[i] if i < len(feat_names) else f"feat_{i}"
                for i in range(pca.components_.shape[1])]
    pc_names = [f"PC{i+1}_({ev[i]:.1f}%)" for i in range(n_pc)]
    df_full  = pd.DataFrame(pca.components_.T,
                             index=fn_list, columns=pc_names)
    path2    = os.path.join(RESULTS_DIR, prefix, "pca_full_loadings.csv")
    df_full.to_csv(path2)
    print(f"  Saved -> {path2}  ({df_full.shape[0]} features x {df_full.shape[1]} PCs)")


def save_loading_families(result, feat_names, prefix, min_pc_var=1.0):
    """
    Quantify "which feature family drives each PC" -- the formal version of
    eyeballing the top-loading lists.

    Each PC loading vector is unit-norm, so sum(loading**2) over a family of
    features = that family's SHARE of the PC. We report it as a percentage,
    which (unlike counting how often a feature appears in a top-N list)
    correctly accounts for the fact that there are 192 pressure features but
    only a handful of CoP / total-force ones.

    Two decompositions are saved:
      * by statistic family (peak, mean, duty_active, loading_rate,
        unloading_rate, cv, range, rms, mean_velocity, path_length,
        rms_dist, ellipse_area, *_asym)  -> "which kind of quantity varies"
      * by signal family (pres, cop_ax, cop2d, total, asym)
        -> "which kind of sensor varies"
    """
    pca = result["pca"]
    ev  = pca.explained_variance_ratio_ * 100
    n_pc = pca.n_components_
    comp2 = pca.components_ ** 2          # (n_pc, n_feat); each row sums to 1

    def stat_of(name):
        tail = name.split("__")[-1]
        if tail[:2] in ("L_", "R_"):     # strip side prefix on total / cop2d
            tail = tail[2:]
        return tail

    def signal_of(name):
        parts = name.split("__")
        return parts[1] if len(parts) > 1 else "other"

    def build_table(groups):
        uniq = sorted(set(groups))
        idx  = {g: [i for i, gg in enumerate(groups) if gg == g] for g in uniq}
        rows = []
        for k in range(n_pc):
            row = {"PC": f"PC{k+1}", "variance%": round(ev[k], 2)}
            for g in uniq:
                row[g] = round(100.0 * comp2[k, idx[g]].sum(), 1)
            rows.append(row)
        return pd.DataFrame(rows)

    stats = [stat_of(n) for n in feat_names]
    sigs  = [signal_of(n) for n in feat_names]
    df_stat = build_table(stats)
    df_sig  = build_table(sigs)
    df_stat.to_csv(
        os.path.join(RESULTS_DIR, prefix, "pc_by_stat_family.csv"),
        index=False,
    )
    df_sig.to_csv(
        os.path.join(RESULTS_DIR, prefix, "pc_by_signal_family.csv"),
        index=False,
    )

    # Console: dominant statistic family per PC (only PCs >= min_pc_var%)
    print(
        "\n  -- Dominant feature families per PC "
        f"(squared-loading share; PCs >= {min_pc_var:.0f}% variance) --"
    )
    drop_cols = ["PC", "variance%"]
    for k in range(n_pc):
        if ev[k] < min_pc_var:
            break
        row = df_stat.iloc[k].drop(labels=drop_cols).astype(float)
        top = row.sort_values(ascending=False).head(3)
        desc = ", ".join(f"{name} {val:.0f}%" for name, val in top.items())
        print(f"  PC{k+1} ({ev[k]:.1f}%): {desc}")
    print(f"  Saved -> {os.path.join(RESULTS_DIR, prefix, 'pc_by_stat_family.csv')}")
    print(f"  Saved -> {os.path.join(RESULTS_DIR, prefix, 'pc_by_signal_family.csv')}")


def plot_loading_distribution(result, feat_names, prefix, n_pc_show=4):
    """
    Plot each PC's absolute loadings in descending order to show the elbow.
    """
    pca = result["pca"]
    ev  = pca.explained_variance_ratio_ * 100
    cum = np.cumsum(ev)
    n_pc_95 = min(int(np.searchsorted(cum, 95.0)) + 1, pca.n_components_)
    n_show  = min(n_pc_show, n_pc_95)

    fig, axes = plt.subplots(1, n_show, figsize=(5 * n_show, 5))
    if n_show == 1:
        axes = [axes]
    fig.suptitle("Loading distributions by PC (elbow diagnostic)",
                 fontsize=12, fontweight="bold")

    for i, ax in enumerate(axes):
        loadings_sorted = np.sort(np.abs(pca.components_[i]))[::-1]
        ax.plot(range(1, len(loadings_sorted) + 1), loadings_sorted,
                color="#7E57C2", lw=1.5)
        ax.set_xlabel("Feature rank")
        ax.set_ylabel("|Loading|")
        ax.set_title(f"PC{i+1}  ({ev[i]:.1f}%)\n{cum[i]:.1f}% cumulative")
        ax.grid(True, alpha=0.3)
        # Mark common top-N cutoffs.
        if len(loadings_sorted) >= 10:
            ax.axvline(10,  color="orange", lw=1, ls="--", label="Top10")
        if len(loadings_sorted) >= 30:
            ax.axvline(30,  color="red",    lw=1, ls="--", label="Top30")
        ax.legend(fontsize=7)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, prefix, "pca_loading_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved -> {path}  (first {n_show} PCs)")


def plot_pca_loadings_heatmap(result, feat_names, prefix, n_feat=30, n_pc=8):
    """Plot a loading heatmap for the top features and PCs."""
    pca = result["pca"]
    ev  = pca.explained_variance_ratio_ * 100

    # cap to actual feature count (e.g. asym only has 20)
    n_feat = min(n_feat, pca.components_.shape[1])
    n_pc   = min(n_pc,   pca.n_components_)

    # Select features with the largest absolute loadings across the shown PCs.
    abs_sum = np.abs(pca.components_[:n_pc]).sum(axis=0)
    top_idx = np.argsort(abs_sum)[::-1][:n_feat]
    names   = [feat_names[i] if i < len(feat_names) else f"f{i}" for i in top_idx]
    short   = [n.replace("__", "\n") for n in names]

    matrix  = pca.components_[:n_pc][:, top_idx]  # (n_pc, n_feat)
    vmax    = np.abs(matrix).max()

    fig, ax = plt.subplots(figsize=(max(14, n_feat*0.5), n_pc * 0.8 + 1.5))
    im = ax.imshow(matrix, aspect="auto", cmap="RdBu_r",
                   vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(n_feat)); ax.set_xticklabels(short, fontsize=5, rotation=90)
    ax.set_yticks(range(n_pc))
    ax.set_yticklabels([f"PC{i+1}\n({ev[i]:.1f}%)" for i in range(n_pc)], fontsize=8)
    ax.set_title(f"PCA loadings heatmap - top {n_feat} features x top {n_pc} PCs",
                 fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, shrink=0.6, label="Loading")
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, prefix, "pca_loadings_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved -> {path}")


def plot_top_features(result, feat_names, label, path, n_top=20):
    pca, lda, nk = result["pca"], result["lda"], result["n_components_kept"]
    lda_orig = lda.coef_[0] @ pca.components_[:nk]
    top      = np.argsort(np.abs(lda_orig))[::-1][:n_top]
    names    = [feat_names[i] if i < len(feat_names) else f"f{i}" for i in top]
    short    = [n.replace("__", "\n") for n in names]
    coeffs   = lda_orig[top]
    colors   = ["#F44336" if c > 0 else "#2196F3" for c in coeffs]
    fig, ax  = plt.subplots(figsize=(12, 0.45*n_top + 2))
    ax.barh(range(n_top), np.abs(coeffs), color=colors, alpha=0.8)
    ax.set_yticks(range(n_top)); ax.set_yticklabels(short, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("|LD1 coefficient|")
    ax.set_title(f"Top {n_top} features - {label}\nRed=toward PD, Blue=toward Control",
                 fontsize=10)
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout(); plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved -> {path}")


# ===============================================================================
# Main
# ===============================================================================

def _group_of(name):
    """Map a feature name to its signal group: pressure / cop / total / asym."""
    sig = name.split("__")[1] if "__" in name else ""
    if sig == "pres":
        return "pressure"
    if sig in ("cop_ax", "cop2d"):
        return "cop"
    if sig == "total":
        return "total"
    if sig == "asym":
        return "asym"
    return "other"


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Extract plantar-pressure, CoP, total-force, and asymmetry "
            "features from WearGaitPD recordings, then run PCA and LDA."
        )
    )
    task_group = parser.add_mutually_exclusive_group()
    task_group.add_argument("--task", default=None)
    task_group.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument(
        "--data-dir",
        default="./download_data",
        help="folder containing Control/ and PD/ subfolders",
    )
    parser.add_argument(
        "--output-dir",
        default="./results",
        help="folder for generated tables and plots (default: ./results)",
    )
    parser.add_argument(
        "--sampling-rate",
        type=float,
        default=100.0,
        help="recording sampling rate in Hz (default: 100)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=100,
        help="minimum valid samples required for a feature (default: 100)",
    )
    parser.add_argument("--variance", type=float, default=0.80,
                        help="cumulative-variance rule for #PCs into LDA")
    parser.add_argument("--lda-pcs",  type=int, default=None, dest="lda_pcs",
                        help="fixed #PCs into LDA (overrides --variance)")
    parser.add_argument("--groups",   nargs="+", default=None,
                        choices=["pressure", "cop", "total", "asym"],
                        help="restrict to these feature groups (default: all)")
    args = parser.parse_args()

    global DATA_DIR, CONTROL_DIR, PD_DIR, RESULTS_DIR, FS, MIN_SAMPLES
    DATA_DIR = os.path.abspath(args.data_dir)
    CONTROL_DIR = os.path.join(DATA_DIR, "Control")
    PD_DIR = os.path.join(DATA_DIR, "PD")
    RESULTS_DIR = os.path.abspath(args.output_dir)
    FS = args.sampling_rate
    MIN_SAMPLES = args.min_samples

    missing = [path for path in (CONTROL_DIR, PD_DIR) if not os.path.isdir(path)]
    if missing:
        parser.error(
            "expected both Control/ and PD/ inside --data-dir; missing: "
            + ", ".join(missing)
        )
    if not 0.0 < args.variance <= 1.0:
        parser.error("--variance must be in the interval (0, 1]")
    if FS <= 0:
        parser.error("--sampling-rate must be positive")
    if MIN_SAMPLES < 2:
        parser.error("--min-samples must be at least 2")

    if args.task:
        tasks, label, prefix = [args.task], args.task, f"pres_{args.task}"
    elif args.tasks:
        tasks  = args.tasks
        label  = "+".join(tasks)
        prefix = "pres_" + "_".join(tasks)
    else:
        tasks, label, prefix = ALL_TASKS, "all tasks", "pres_all"

    # group filter changes the output set -> reflect it in the folder name
    if args.groups:
        prefix = prefix + "__" + "_".join(sorted(args.groups))

    print("=" * 65)
    print(f"  Pressure PCA - WearGaitPD - {label}")
    print("=" * 65)

    # each run gets its own results subfolder so outputs don't pile up
    output_dir = os.path.join(RESULTS_DIR, prefix)
    os.makedirs(output_dir, exist_ok=True)

    X, y, subj_ids, feat_names = build_matrix(tasks)

    # -- optional feature-group filter (e.g. pressure-only) --
    if args.groups:
        sel  = set(args.groups)
        keep = [i for i, n in enumerate(feat_names) if _group_of(n) in sel]
        X = X[:, keep]
        feat_names = [feat_names[i] for i in keep]
        print(f"\n  Group filter {sorted(sel)}: kept {len(keep)} features")

    X, y, subj_ids = qc_filter(X, y, subj_ids)

    if len(np.unique(y)) < 2 or X.shape[0] < 10:
        print("  Not enough data. Aborting.")
        return

    result = run_pca_lda(X, y, subj_ids, label,
                         var_thresh=args.variance, n_pcs=args.lda_pcs)

    plot_pca(result, label, os.path.join(output_dir, "pca.png"))
    plot_lda(result, label, os.path.join(output_dir, "lda.png"))
    plot_top_features(result, feat_names, label,
                      os.path.join(output_dir, "top_features.png"))
    # Number of PCs required for 95% cumulative explained variance.
    cum_var = np.cumsum(result["pca"].explained_variance_ratio_)
    n_pc_95 = int(np.searchsorted(cum_var, 0.95)) + 1
    n_pc_95 = min(n_pc_95, result["pca"].n_components_)

    save_pca_loadings(result, feat_names, prefix, n_top=20, min_pc_var=1.0)
    save_loading_families(result, feat_names, prefix, min_pc_var=1.0)
    plot_loading_distribution(result, feat_names, prefix, n_pc_show=4)
    plot_pca_loadings_heatmap(result, feat_names, prefix,
                              n_feat=30, n_pc=n_pc_95)

    # Save LDA coefficients
    pca, lda, nk = result["pca"], result["lda"], result["n_components_kept"]
    lda_orig = lda.coef_[0] @ pca.components_[:nk]
    fn = (feat_names + [f"feat_{i}" for i in range(len(lda_orig))])[:len(lda_orig)]
    pd.DataFrame({"feature": fn, "LD1_coef": lda_orig,
                  "LD1_abs": np.abs(lda_orig)}) \
      .sort_values("LD1_abs", ascending=False) \
      .to_csv(os.path.join(output_dir, "lda_coefficients.csv"), index=False)
    print(f"  Saved -> {os.path.join(output_dir, 'lda_coefficients.csv')}")

    # -- Save PC scores (95% variance) as CSV: rows=subjects, cols=PC1..PCK --
    n_95   = result["n_95"]
    scores = result["X_pca_full"][:, :n_95]          # (N, K)
    sids   = result["subject_ids"]
    df_scores = pd.DataFrame(
        scores,
        index=sids,
        columns=[f"PC{i+1}" for i in range(n_95)],
    )
    df_scores.index.name = "subject_id"
    scores_path = os.path.join(output_dir, "pc_scores_95pct.csv")
    df_scores.to_csv(scores_path)
    print(f"\n  PC scores (95% var, {n_95} PCs x {len(sids)} subjects) -> {scores_path}")

    print("\n" + "=" * 65)
    print("  Done.")
    print("=" * 65)


if __name__ == "__main__":
    main()
