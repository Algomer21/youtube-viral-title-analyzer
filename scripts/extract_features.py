"""Phase 3: choose the keywords that matter and split train/test by channel.

1. Hold out 20% of CHANNELS as a final test set. The model is judged on channels
   it never saw, the same situation as scoring a new creator's title.
2. On the training channels only, list candidate words and two-word phrases that
   appear in at least MIN_TITLES titles. Filler words (the, a, of, ...) are dropped,
   and so are channel-branding words (mostly used by one channel).
3. Keep a candidate only if its viral rate differs from the average by a
   statistically reliable amount (chi-square test, Benjamini-Hochberg false
   discovery rate 5%). That gives a short list instead of every word.

Outputs:
    keywords.txt                           editable list the model uses
    outputs/results/keyword_candidates.csv every candidate with its lift and q-value
    data/split.parquet                     which channel is train / test
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.features import KEYWORDS_FILE, ROOT, ngrams  # noqa: E402

MIN_TITLES = 150            # a keyword must appear in at least this many training titles
MAX_ONE_CHANNEL_SHARE = 0.3 # drop words where one channel writes >30% of the uses (branding)
FDR = 0.05
REDUNDANT_SHARE = 0.5  # drop a word if half its uses are inside a chosen phrase
STOP = set(ENGLISH_STOP_WORDS) | {"s", "t", "vs", "amp"}


def is_filler(gram):
    parts = gram.split()
    return all(p in STOP for p in parts) or (len(parts) == 2 and (parts[0] in STOP or parts[1] in STOP))


def bh_qvalues(p):
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def main():
    df = pd.read_parquet(ROOT / "data" / "labelled.parquet")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df, groups=df["channel_id"]))
    df["split"] = "train"
    df.iloc[test_idx, df.columns.get_loc("split")] = "test"
    df[["video_id", "channel_id", "split"]].to_parquet(ROOT / "data" / "split.parquet", index=False)
    train = df[df.split == "train"]

    grams = [ngrams(t) for t in train["title"]]
    counts = Counter(g for gs in grams for g in gs)
    base_rate = train["viral"].mean()
    n_viral, n_all = train["viral"].sum(), len(train)
    rows = []
    for g, n in counts.items():
        if n < MIN_TITLES or is_filler(g):
            continue
        has = np.fromiter((g in gs for gs in grams), bool, len(grams))
        top_share = train.loc[has, "channel_id"].value_counts(normalize=True).iloc[0]
        v = int(train.loc[has, "viral"].sum())
        table = [[v, n - v], [n_viral - v, n_all - n - (n_viral - v)]]
        p = chi2_contingency(table)[1]
        rows.append({"keyword": g, "titles": n, "channels": train.loc[has, "channel_id"].nunique(),
                     "top_channel_share": round(top_share, 3), "viral_rate": v / n,
                     "lift": (v / n) / base_rate, "p": p})
    cand = pd.DataFrame(rows)
    cand["q"] = bh_qvalues(cand["p"])
    cand["branding"] = cand["top_channel_share"] > MAX_ONE_CHANNEL_SHARE
    cand["selected"] = (cand["q"] < FDR) & ~cand["branding"]
    # Drop a single word that mostly appears inside a chosen two-word phrase
    # ("machine" inside "machine learning"): keeping both splits one signal in two
    # and gives confusing opposite weights.
    sel_bi = [g for g in cand.loc[cand.selected, "keyword"] if " " in g]
    for i, row in cand[cand.selected & ~cand.keyword.str.contains(" ")].iterrows():
        u = row["keyword"]
        with_u = [gs for gs in grams if u in gs]
        for bgram in sel_bi:
            if u in bgram.split() and sum(bgram in gs for gs in with_u) / len(with_u) >= REDUNDANT_SHARE:
                cand.loc[i, "selected"] = False
                cand.loc[i, "redundant_with"] = bgram
                break
    cand = cand.sort_values("lift", ascending=False)
    (ROOT / "outputs" / "results").mkdir(parents=True, exist_ok=True)
    cand.to_csv(ROOT / "outputs" / "results" / "keyword_candidates.csv", index=False)

    chosen = cand[cand.selected]
    header = [
        "# Keywords the virality model looks for in a title (one per line).",
        "# Chosen automatically from training titles: appear in 150+ titles, not filler,",
        "# not one channel's branding, and viral rate reliably different from average",
        "# (chi-square, 5% false discovery rate). '<num>' means any number.",
        "# Add or delete lines, then re-run: python scripts/model.py",
        "#",
        "# Format: keyword    # lift (viral rate / average) in training data",
    ]
    lines = [f"{k}    # lift {l:.2f}" for k, l in zip(chosen["keyword"], chosen["lift"])]
    KEYWORDS_FILE.write_text("\n".join(header + lines) + "\n")

    print(f"Train: {len(train):,} videos / {train.channel_id.nunique()} channels; "
          f"test: {(df.split == 'test').sum():,} videos / {df[df.split == 'test'].channel_id.nunique()} channels")
    print(f"Candidates: {len(cand)}  branding dropped: {cand.branding.sum()}  selected: {len(chosen)}")
    print("Boosting keywords:", ", ".join(chosen[chosen.lift > 1]["keyword"].head(25)))
    print("Dragging keywords:", ", ".join(chosen[chosen.lift < 1]["keyword"].tail(25)))


if __name__ == "__main__":
    main()
