"""Phase 4: which title STRUCTURES go with virality (training channels only).

For each 0/1 pattern (question, how-to, number, ...) compare the viral rate of
titles with and without it (chi-square test). For counts (words, characters,
sentiment) compare viral vs non-viral with a Mann-Whitney U test. Separate
results for long videos and Shorts. p-values are corrected for testing many
patterns at once (Benjamini-Hochberg).
Output: outputs/results/structure_analysis.csv
"""
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.extract_features import bh_qvalues  # noqa: E402
from scripts.features import ROOT, STRUCTURE_COLUMNS, structure  # noqa: E402

BINARY = ["has_number", "starts_with_number", "is_listicle", "is_howto", "is_question", "has_exclaim",
          "has_pipe_or_dash", "has_brackets", "has_year", "has_i", "has_you"]
NUMERIC = ["n_words", "n_chars", "n_caps_words", "n_emoji", "n_hashtags", "n_power_words", "sentiment"]


def main():
    df = pd.read_parquet(ROOT / "data" / "labelled.parquet").merge(
        pd.read_parquet(ROOT / "data" / "split.parquet")[["video_id", "split"]], on="video_id")
    df = df[df.split == "train"].reset_index(drop=True)
    feats = pd.DataFrame([structure(t, f == "short") for t, f in zip(df.title, df.format)])
    df = pd.concat([df, feats.drop(columns="is_short")], axis=1)

    rows = []
    for fmt, g in df.groupby("format"):
        base = g.viral.mean()
        for col in BINARY:
            has = g[col] == 1
            if has.sum() < 50 or (~has).sum() < 50:
                continue
            table = pd.crosstab(has, g.viral)
            rows.append({"format": fmt, "pattern": col, "type": "yes/no", "share_of_titles": has.mean(),
                         "viral_rate_with": g.viral[has].mean(), "viral_rate_without": g.viral[~has].mean(),
                         "lift": g.viral[has].mean() / base, "p": chi2_contingency(table)[1]})
        for col in NUMERIC:
            v, n = g.loc[g.viral == 1, col], g.loc[g.viral == 0, col]
            rows.append({"format": fmt, "pattern": col, "type": "number", "median_viral": v.median(),
                         "median_not_viral": n.median(), "mean_viral": v.mean(), "mean_not_viral": n.mean(),
                         "p": mannwhitneyu(v, n).pvalue})
    out = pd.DataFrame(rows)
    out["q"] = bh_qvalues(out["p"])
    out["significant"] = out["q"] < 0.05
    out.to_csv(ROOT / "outputs" / "results" / "structure_analysis.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
