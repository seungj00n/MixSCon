"""
WSI-level clustered bootstrap for tile-level macro-AUC

Steps
  0. Check: tile-level macro-AUC vs. the manuscript (printed only). Any |diff| > 0.01 -> stop
     (exit code 2) unless --skip-verify.
  1. Clustered bootstrap per cohort: resample WSIs with replacement, keep all of
     their tiles; the same resample is applied to all 7 models in each iteration.
     Classes absent from a resample are left out of that replicate's macro average.
  2. CSV: full-cohort AUC, bootstrap mean, 95% percentile CI.
  3. Fig: 3 rows (cohorts) x 7 boxplots (models) of bootstrap macro-AUC.

"""
import argparse
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

CLASSES = ["1_acinar", "2_cribriform", "3_lepidic", "4_micropapillary", "5_papillary", "6_solid"]
PROB_COLS = [f"prob_{c}" for c in CLASSES]

# (display name, file model name) in manuscript order
MODELS = [
    ("ResNet-50", "ResNet50"),
    ("ViT-16", "ViT-16 [37]"),
    ("Ding", "Ding et al. [13]"),
    ("Alsubaie", "Alsubaie et al. [12]"),
    ("Al-Rubaian", "Al-Rubaian et al. [16]"),
    ("MixSCon e2e/CE", "MixScon (e2e-CE)"),
    ("MixSCon e2e/FL", "MixScon (e2e-FL)"),
]
EVAL_MODELS = ["resnet50", "vit16", "ding", "alsubaie", "cellomaps", "mixscon_ce", "mixscon_fl"]
EVAL_PROBS = ["prob_" + c.split("_", 1)[1] for c in CLASSES]
MODEL_NAMES = [m[0] for m in MODELS]
COHORTS = ["AMC", "TCGA", "DHMC"]

# Manuscript tile-level macro-AUC, model order as MODELS
EXPECTED_AUC = {
    "AMC": [0.88, 0.77, 0.93, 0.91, 0.67, 0.94, 0.92],
    "TCGA": [0.72, 0.78, 0.72, 0.79, 0.56, 0.84, 0.82],
    "DHMC": [0.70, 0.75, 0.68, 0.79, 0.48, 0.76, 0.81],
}
TOL = 0.01

WSI_RE = re.compile(r"^(.*?)_(acinar|cribriform|lepidic|micropapillary|papillary|solid)_x", re.I)

OUT_CSV = "macroAUC_mean_CI.csv"
OUT_FIG = "WSI_cluster_bootstrap_macroAUC.png"


# ----------------------------------------------------------------------------- loading
def wsi_from_filename(fn):
    m = WSI_RE.match(fn)
    if not m or not m.group(1).strip():
        raise ValueError("Cannot parse WSI ID. Use original WSI_class_x... filenames or supply wsi_id.")
    return m.group(1)


def load_cohort(cohort, prediction_dir, input_format):
    """Align the seven models by sample ID (evaluate.py) or original filename."""
    folder = prediction_dir / cohort
    public = input_format == "evaluate"
    key = "sample_id" if public else "filename"
    cols = EVAL_PROBS if public else PROB_COLS
    probs = {}
    ref = None
    for (disp, fname), model in zip(MODELS, EVAL_MODELS):
        path = folder / (f"{model}_tile_predictions.csv" if public
                         else f"{cohort}_{fname}_pred-results.csv")
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df.columns = df.columns.str.strip().str.lower()
        required = {key, "true", *cols}
        if df.columns.has_duplicates or not required.issubset(df):
            raise ValueError(f"{path.name}: check headers, missing {sorted(required - set(df))}")
        if df[key].str.strip().eq("").any() or df[key].duplicated().any():
            raise ValueError(f"{path.name}: empty or duplicate {key}")
        df = df.set_index(key)
        if ref is not None:
            if len(df) != len(ref) or not ref.index.isin(df.index).all():
                raise ValueError(f"{path.name}: tile set differs from the first model")
            df = df.loc[ref.index]
        if not df["true"].isin(CLASSES).all():
            raise ValueError(f"{path.name}: expected the six fixed class names in true")
        if cohort == "TCGA" and df["true"].eq("2_cribriform").any():
            raise ValueError("TCGA has no Cribriform reference labels")
        if public and "wsi_id" in df and df["wsi_id"].str.strip().ne("").any():
            ids = df["wsi_id"].str.strip()
            if ids.eq("").any():
                raise ValueError(f"{path.name}: incomplete wsi_id")
        elif not public:
            ids = df.index.to_series().map(wsi_from_filename)
        elif model == "cellomaps" and ref is not None:
            # A cell map can have a different filename for the same sample_id.
            ids = ref["wsi_id"]
        else:
            ids = df["filename"].map(wsi_from_filename)
        df["wsi_id"] = ids
        if ref is None:
            ref = df[["true", "wsi_id"]].copy()
        elif not df[["true", "wsi_id"]].equals(ref):
            raise ValueError(f"{path.name}: labels or WSI assignments differ across models")
        values = df[cols].to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError(f"{path.name}: invalid probabilities")
        probs[disp] = values
    if ref["wsi_id"].nunique() < 2 or ref["true"].nunique() < 2:
        raise ValueError(f"{cohort}: need at least two WSIs and two classes")
    return ref["true"].to_numpy(), ref["wsi_id"].to_numpy(), probs


# ----------------------------------------------------------------------------- metrics
def macro_auc(y, P, classes_present=None):
    """Mean of OvR AUCs over classes that have both positives and negatives in y."""
    aucs = []
    for k, c in enumerate(CLASSES):
        if classes_present is not None and c not in classes_present:
            continue
        pos = (y == c)
        npos = pos.sum()
        if npos == 0 or npos == len(y):
            continue
        aucs.append(roc_auc_score(pos, P[:, k]))
    return float(np.mean(aucs)) if aucs else np.nan


# ----------------------------------------------------------------------------- step 0
def verify(data):
    rows = []
    for cohort in COHORTS:
        y, _, probs = data[cohort]
        present = [c for c in CLASSES if (y == c).any()]
        for i, m in enumerate(MODEL_NAMES):
            auc = macro_auc(y, probs[m], present)
            exp = EXPECTED_AUC[cohort][i]
            rows.append(dict(cohort=cohort, model=m, AUC=auc, AUC_manuscript=exp,
                             AUC_diff=auc - exp, within_tol=abs(auc - exp) <= TOL))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- step 1
def cluster_bootstrap(y, wsi, probs, B, rng):
    wsi_ids = np.unique(wsi)
    idx_by_wsi = [np.flatnonzero(wsi == w) for w in wsi_ids]
    cohort_classes = [c for c in CLASSES if (y == c).any()]
    aucs = np.full((B, len(MODEL_NAMES)), np.nan)
    for b in range(B):
        pick = rng.integers(0, len(wsi_ids), len(wsi_ids))
        idx = np.concatenate([idx_by_wsi[j] for j in pick])
        yb = y[idx]
        present = [c for c in cohort_classes if (yb == c).any() and not (yb == c).all()]
        for k, m in enumerate(MODEL_NAMES):
            aucs[b, k] = macro_auc(yb, probs[m][idx], present)
    return aucs


# ----------------------------------------------------------------------------- step 3 (boxplot)
def make_figure(boot, point, path, panel_titles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#9aa5b1"] * 5 + ["#d1495b", "#edae49"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 11), sharex=True)
    for ax, cohort in zip(axes, COHORTS):
        A = boot[cohort]
        bp = ax.boxplot([A[:, k][~np.isnan(A[:, k])] for k in range(len(MODEL_NAMES))],
                        widths=0.6, patch_artist=True, showfliers=True,
                        flierprops=dict(marker=".", markersize=2, alpha=0.4),
                        medianprops=dict(color="black"))
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
            patch.set_alpha(0.85)
        ax.scatter(range(1, len(MODEL_NAMES) + 1), point[cohort], marker="D", s=18,
                   color="black", zorder=3, label="Full-cohort estimate")
        ax.set_ylabel("Macro-AUC")
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.arange(0.0, 1.01, 0.2))
        ax.set_title(panel_titles[cohort], loc="left", fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    axes[-1].set_xticks(range(1, len(MODEL_NAMES) + 1))
    axes[-1].set_xticklabels(MODEL_NAMES, rotation=20, ha="right")
    fig.suptitle("WSI-level clustered bootstrap macro-AUC distributions", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prediction-dir", type=Path, required=True,
                    help="Root containing AMC/, TCGA/ and DHMC/ prediction CSVs.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--input-format", choices=["evaluate", "original"], default="evaluate",
                    help="evaluate: <model>_tile_predictions.csv, original: <cohort>_<model>_pred-results.csv")
    ap.add_argument("--replicates", "--B", dest="B", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--skip-verify", action="store_true",
                    help="continue even if the tile-level AUC check fails")
    args = ap.parse_args()
    if args.B < 1 or args.seed < 0:
        ap.error("replicates must be positive and seed must be nonnegative")

    data = {c: load_cohort(c, args.prediction_dir, args.input_format) for c in COHORTS}

    # ---- step 0 (printed only, no file)
    ver = verify(data)
    if not ver["within_tol"].all():
        bad = ver[~ver["within_tol"]]
        print("[STOP] Tile-level AUC differs from the manuscript by more than 0.01:")
        print(bad[["cohort", "model", "AUC", "AUC_manuscript", "AUC_diff"]].round(4).to_string(index=False))
        if not args.skip_verify:
            sys.exit(2)
        print("--skip-verify given: continuing.")

    # ---- steps 1-2
    boot, point, titles, rows = {}, {}, {}, []
    for ci, cohort in enumerate(COHORTS):
        y, wsi, probs = data[cohort]
        rng = np.random.default_rng(args.seed + ci)
        A = cluster_bootstrap(y, wsi, probs, args.B, rng)
        boot[cohort] = A
        point[cohort] = [macro_auc(y, probs[m]) for m in MODEL_NAMES]
        n_wsi = len(np.unique(wsi))
        titles[cohort] = f"{cohort} (n = {n_wsi} WSIs, {len(y)} tiles)"
        for k, m in enumerate(MODEL_NAMES):
            a = A[:, k]
            valid = int(np.isfinite(a).sum())
            if not valid:
                raise ValueError(f"{cohort}: no bootstrap sample has a defined macro-AUC")
            rows.append(dict(cohort=cohort, model=m, n_wsi=n_wsi, n_tiles=len(y), B=args.B,
                             valid_replicates=valid, seed=args.seed + ci,
                             AUC=point[cohort][k], boot_mean=np.nanmean(a),
                             CI_lower=np.nanpercentile(a, 2.5), CI_upper=np.nanpercentile(a, 97.5)))

    out_df = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.output_dir / OUT_CSV
    out_df.to_csv(out_csv, index=False, float_format="%.4f")

    # ---- step 3
    out_fig = args.output_dir / OUT_FIG
    make_figure(boot, point, out_fig, titles)

    print(out_df.round(4).to_string(index=False))
    print("\nsaved:", out_csv)
    print("saved:", out_fig)
