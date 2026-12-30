"""Phase 5: train and compare models that predict 'viral' from a title.

Every model is scored with 5-fold cross-validation grouped by channel (no channel
is in both the training and the checking part), then once on the held-out test
channels. Metrics:
    ROC-AUC         0.5 = coin flip, 1.0 = perfect ranking
    PR-AUC          area under precision-recall; a random model scores 0.10 here
    precision@10%   of the 10% of titles the model rates highest, how many were viral
                    (random = ~10%)

Saves the chosen model to outputs/model.joblib for predict.py and the app.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.features import STRUCTURE_COLUMNS, build_matrix, load_keywords, ROOT  # noqa: E402

RESULTS = ROOT / "outputs" / "results"


def precision_at(y, p, frac=0.10):
    k = max(1, int(len(y) * frac))
    return float(np.asarray(y)[np.argsort(-p)[:k]].mean())


def metrics(y, p):
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "precision_at_10": precision_at(y, p)}


def models():
    pos_weight = 9.0  # ~10% viral -> weigh viral rows 9x so the model doesn't ignore them
    return {
        "Logistic regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")),
        "Random forest": lambda: RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=-1, random_state=0),
        "XGBoost": lambda: XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=10, scale_pos_weight=pos_weight, eval_metric="logloss", n_jobs=-1, random_state=0),
    }


def cross_validate(make, X, y, groups):
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=5).split(X, y, groups):
        m = make()
        m.fit(X.iloc[tr] if hasattr(X, "iloc") else X[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va] if hasattr(X, "iloc") else X[va])[:, 1]
    return metrics(y, oof)


def main():
    df = pd.read_parquet(ROOT / "data" / "labelled.parquet").merge(
        pd.read_parquet(ROOT / "data" / "split.parquet")[["video_id", "split"]], on="video_id")
    train, test = df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    keywords = load_keywords()
    print(f"Using {len(keywords)} keywords from keywords.txt")

    Xtr = build_matrix(train.title, train.format == "short", keywords)
    Xte = build_matrix(test.title, test.format == "short", keywords)
    ytr, yte, groups = train.viral.values, test.viral.values, train.channel_id.values
    kw_cols = [c for c in Xtr.columns if c.startswith("kw: ")]
    feature_sets = {"structure only": STRUCTURE_COLUMNS, "keywords only": ["is_short"] + kw_cols,
                    "keywords + structure": list(Xtr.columns)}

    rows = []
    for fs_name, cols in feature_sets.items():
        for m_name, make in models().items():
            cv = cross_validate(make, Xtr[cols], ytr, groups)
            rows.append({"features": fs_name, "model": m_name, **{f"cv_{k}": v for k, v in cv.items()}})
            print(f"  {fs_name:22s} {m_name:20s} CV ROC-AUC {cv['roc_auc']:.3f}  PR-AUC {cv['pr_auc']:.3f}  P@10% {cv['precision_at_10']:.3f}")

    # Baseline: every word (TF-IDF), to check whether a short keyword list loses anything.
    tfidf = lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True),
                                  LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced"))
    titles = (train.title + np.where(train.format == "short", " __short__", " __long__")).values
    cv = cross_validate(tfidf, titles, ytr, groups)
    n_vocab = len(tfidf().fit(titles, ytr).named_steps["tfidfvectorizer"].vocabulary_)
    rows.append({"features": f"every word (TF-IDF, {n_vocab:,} terms)", "model": "Logistic regression",
                 **{f"cv_{k}": v for k, v in cv.items()}})
    print(f"  every word ({n_vocab:,} terms)  Logistic regression  CV ROC-AUC {cv['roc_auc']:.3f}  PR-AUC {cv['pr_auc']:.3f}")

    table = pd.DataFrame(rows)
    best = table[table.features == "keywords + structure"].sort_values("cv_roc_auc", ascending=False).iloc[0]
    print(f"\nBest on CV: {best.model}")

    # Final check on held-out channels for every keyword+structure model and the TF-IDF baseline.
    test_rows = []
    for m_name, make in models().items():
        m = make().fit(Xtr, ytr)
        test_rows.append({"model": m_name, **metrics(yte, m.predict_proba(Xte)[:, 1])})
    tt = (test.title + np.where(test.format == "short", " __short__", " __long__")).values
    test_rows.append({"model": "Every word TF-IDF (baseline)", **metrics(yte, tfidf().fit(titles, ytr).predict_proba(tt)[:, 1])})
    test_table = pd.DataFrame(test_rows)
    print("\nHeld-out test channels:")
    print(test_table.round(3).to_string(index=False))

    final = models()[best.model]().fit(Xtr, ytr)
    p_train = final.predict_proba(Xtr)[:, 1]
    p_test = final.predict_proba(Xte)[:, 1]
    # Virality score = percentile of the title's predicted probability among real titles.
    reference = np.sort(np.concatenate([p_train, p_test]))
    joblib.dump({"model": final, "model_name": best.model, "keywords": keywords,
                 "columns": list(Xtr.columns), "reference": reference,
                 "base_rate": float(df.viral.mean())}, ROOT / "outputs" / "model.joblib")

    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "cv_comparison.csv", index=False)
    test_table.to_csv(RESULTS / "test_metrics.csv", index=False)
    test.assign(p_viral=p_test)[["title", "channel_title", "format", "performance", "viral", "p_viral"]] \
        .to_csv(RESULTS / "test_predictions.csv", index=False)
    json.dump({"best_model": best.model, "n_keywords": len(keywords),
               "test": test_table[test_table.model == best.model].iloc[0].drop("model").to_dict()},
              open(RESULTS / "summary.json", "w"), indent=2)
    print(f"Saved model ({best.model}) to outputs/model.joblib")


if __name__ == "__main__":
    main()
