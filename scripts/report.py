"""Phase 6: plots for the README.  Output: outputs/plots/*.png"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.features import ROOT, kw_column  # noqa: E402

PLOTS, RES = ROOT / "outputs" / "plots", ROOT / "outputs" / "results"
GREY, BLUE, RED = "#9aa0a6", "#1a73e8", "#d93025"
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def keyword_weights():
    b = joblib.load(ROOT / "outputs" / "model.joblib")
    lr = b["model"].named_steps["logisticregression"]
    w = pd.Series(lr.coef_[0], index=b["columns"])
    names = {kw_column(k): k for k in b["keywords"]}
    kw = w[list(names)].rename(index=names).sort_values()
    sel = pd.concat([kw.head(12), kw.tail(15)])
    fig, ax = plt.subplots(figsize=(7, 7.5))
    ax.barh(sel.index, sel.values, color=[RED if v < 0 else BLUE for v in sel.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Title keywords that raise (blue) or lower (red) the virality score", loc="left")
    ax.set_xlabel("Logistic regression weight (per standard deviation)")
    fig.tight_layout(); fig.savefig(PLOTS / "keyword_weights.png"); plt.close(fig)


def lift_by_decile():
    t = pd.read_csv(RES / "test_predictions.csv")
    t["decile"] = pd.qcut(t.p_viral.rank(method="first"), 10, labels=range(1, 11))
    rate = t.groupby("decile", observed=True).viral.mean() * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(rate.index.astype(int), rate.values, color=[BLUE if d == 10 else GREY for d in rate.index.astype(int)])
    ax.axhline(t.viral.mean() * 100, color="black", ls="--", lw=1)
    ax.text(1, t.viral.mean() * 100 + 0.6, f"average {t.viral.mean():.0%}", fontsize=9)
    for d, v in zip(rate.index.astype(int), rate.values):
        ax.text(d, v + 0.4, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Model score decile on unseen channels (1 = lowest, 10 = highest)")
    ax.set_ylabel("Actually viral (%)")
    ax.set_title(f"Top-scored 10% of titles go viral {rate.iloc[-1] / (t.viral.mean() * 100):.1f}x as often as average", loc="left")
    fig.tight_layout(); fig.savefig(PLOTS / "lift_by_decile.png"); plt.close(fig)


def model_comparison():
    cv = pd.read_csv(RES / "cv_comparison.csv")
    cv["label"] = cv.features + "\n" + cv.model
    cv = cv.sort_values("cv_roc_auc")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(cv.label, cv.cv_roc_auc, color=[BLUE if f == "keywords + structure" and m == "Logistic regression" else GREY
                                            for f, m in zip(cv.features, cv.model)])
    ax.set_xlim(0.5, max(0.65, cv.cv_roc_auc.max() + 0.01))
    for y, v in enumerate(cv.cv_roc_auc):
        ax.text(v + 0.001, y, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("ROC-AUC, 5-fold cross-validation grouped by channel (0.5 = chance)")
    ax.set_title("A short keyword list matches using every word", loc="left")
    fig.tight_layout(); fig.savefig(PLOTS / "model_comparison.png"); plt.close(fig)


def label_explainer():
    df = pd.read_parquet(ROOT / "data" / "labelled.parquet")
    thr = df.loc[df.viral == 1, "performance"].min()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(df.performance.clip(-3, 3), bins=80, color=GREY)
    ax.hist(df.loc[df.viral == 1, "performance"].clip(-3, 3), bins=40, color=BLUE)
    ax.axvline(thr, color="black", ls="--", lw=1)
    ax.text(thr + 0.05, ax.get_ylim()[1] * 0.85, f"viral: {10 ** thr:.1f}x the channel's\ntypical views (top 10%)", fontsize=9)
    ax.set_xlabel("Performance = log10(views / channel's typical views), age-corrected")
    ax.set_ylabel("Videos")
    ax.set_title("Each video is compared with its own channel, not with everyone", loc="left")
    fig.tight_layout(); fig.savefig(PLOTS / "virality_label.png"); plt.close(fig)


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    keyword_weights(); lift_by_decile(); model_comparison(); label_explainer()
    print("Saved:", ", ".join(p.name for p in sorted(PLOTS.glob("*.png"))))
    print(json.load(open(RES / "summary.json")))


if __name__ == "__main__":
    main()
