"""Score a YouTube title for virality.

    python predict.py "Machine Learning Full Course for Beginners (2026)"
    python predict.py --short "How to use ChatGPT Astra in 30 seconds"

The score (0-100) is a percentile: 80 means the model rates this title higher
than 80% of the 51,848 real AI-education titles it learned from. "Viral" here
means 5x+ the views of the channel's typical video, so the score is about the
TITLE, not channel size.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from scripts.features import build_matrix, kw_column, ngrams  # noqa: E402

_bundle = None


def bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(ROOT / "outputs" / "model.joblib")
    return _bundle


def score(title, is_short=False):
    b = bundle()
    X = build_matrix([title], [is_short], b["keywords"])[b["columns"]]
    p = float(b["model"].predict_proba(X)[0, 1])
    pct = float(np.searchsorted(b["reference"], p) / len(b["reference"]) * 100)

    # Explain with the logistic-regression weights: contribution = weight x scaled value.
    contributions = []
    pipe = b["model"]
    if hasattr(pipe, "named_steps") and "logisticregression" in pipe.named_steps:
        scaler, lr = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
        z = (X.values[0] - scaler.mean_) / scaler.scale_
        contrib = lr.coef_[0] * z
        grams = ngrams(title)
        for kw in b["keywords"]:
            if kw in grams:
                i = b["columns"].index(kw_column(kw))
                contributions.append((kw, float(contrib[i])))
        contributions.sort(key=lambda t: -abs(t[1]))
    return {"title": title, "format": "short" if is_short else "long", "probability_viral": p,
            "base_rate": b["base_rate"], "virality_score": round(pct), "keywords_found": contributions}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("title", nargs="+")
    ap.add_argument("--short", action="store_true", help="the video is a Short (3 minutes or less)")
    args = ap.parse_args()
    r = score(" ".join(args.title), args.short)
    print(f"Title: {r['title']}  [{r['format']}]")
    print(f"Virality score: {r['virality_score']}/100")
    print(f"Chance of beating the channel's usual views by 5x: {r['probability_viral']:.0%} "
          f"(average title: {r['base_rate']:.0%})")
    if r["keywords_found"]:
        print("Keywords found (+ helps, - hurts):")
        for kw, c in r["keywords_found"]:
            print(f"  {'+' if c > 0 else '-'} {kw}")
    else:
        print("No tracked keywords found; score comes from the title's structure only.")


if __name__ == "__main__":
    main()
