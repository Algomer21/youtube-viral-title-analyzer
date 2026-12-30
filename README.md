# YouTube Title Virality Scorer
**Live demo:** https://youtube-viral-title-analyzer-ds8y9mzicbgf9r3trkas7t.streamlit.app/

Predicts how likely a YouTube title is to make an AI-education video **break out**, using a short, data-chosen list of keywords plus title structure. Built end to end: data collection from the YouTube Data API, a fair virality label, statistical keyword selection, model comparison, and a Streamlit app.

```bash
python predict.py "Machine Learning Full Course for Beginners (2026) | 10 Hours"
# Virality score: 100/100 ... keywords found: + course, + beginners, + <num> hours
streamlit run app.py   # compare several titles side by side
```

## Results (tested on 183 channels the model never saw)

| Model (101 keywords + 19 structure features) | ROC-AUC | PR-AUC | Precision in top 10% |
|---|---|---|---|
| **Logistic regression (shipped)** | 0.588 | 0.161 | **21.1%** |
| Random forest | 0.596 | 0.167 | 19.7% |
| XGBoost | 0.590 | 0.166 | 19.5% |
| Baseline: every word, TF-IDF (22,721 terms) | 0.603 | 0.171 | 21.6% |
| Random guessing | 0.500 | 0.100 | 10.0% |

- The titles the model rates in its **top 10% go viral about 2x as often** as an average title (21% vs 10%).
- **101 keywords match a 22,721-term bag of words** (CV ROC-AUC 0.623 vs 0.628). The short list is about 200x smaller and readable.
- Logistic regression was shipped because it is as accurate as the tree models in cross-validation, and each keyword's weight explains the score.
- Honest limit: a title alone explains a small part of virality. Thumbnails, topic timing and video quality matter more.

![Lift by decile](outputs/plots/lift_by_decile.png)

## What the data says

**Keywords that raise the score:** "N hours", "crash course", "introduction", "complete", "beginner(s)", "from scratch", "N minutes", "use cases", "free", and tool names such as "Ollama" and "Hugging Face".
**Keywords that lower it:** "AI news", "new AI", "day N", "update", "future", "jobs", "career", "fix".
In short, structured learning content beats news and hype within the same channel.

**Title structure** (chi-square / Mann-Whitney tests, 5% false discovery rate):
- Long videos: brackets (+16%), a year such as "2026" (+14%), "how to" (+14%) and power words go with virality. Hashtags go against it.
- Shorts: "how to" (+58%), brackets (+40%), listicles like "5 tools" (+27%) and a year (+22%) help. Addressing "you" slightly hurts (-14%).
- Title length, question marks and exclamation marks made **no** reliable difference.

![Keyword weights](outputs/plots/keyword_weights.png)

## Method

1. **Collect** (`scripts/collect_data.py`, `scripts/collect_channels.py`): 30 search keywords find AI-education channels. Then each channel's 200 most recent uploads come from its upload playlist, which costs about 2 quota units per 50 videos instead of 100. That gave 211,099 videos from 1,431 channels within the free quota. Videos under 30 days old are skipped because their views haven't settled.
2. **Label fairly** (`scripts/label_virality.py`): raw views mostly measure channel size, format and age, not the title. So each video is compared with **its own channel's typical video of the same format (Short or long)**, with age corrected:
   `performance = log10(views) - channel median - b * (log10(age) - channel median)`.
   The top 10% (5.1x the channel's typical views or more) are labelled viral. Cleaning keeps English, AI/ML/coding titles from channels with 20+ videos: **75,464 videos from 914 channels**.
3. **Choose keywords** (`scripts/extract_features.py`): 20% of channels are held out first. On the training channels, words and two-word phrases in 150+ titles are tested with chi-square and Benjamini-Hochberg correction. Filler words, single-channel branding and words that mostly sit inside a chosen phrase are dropped. That leaves 101 keywords out of 530 candidates, saved in an editable `keywords.txt`.
4. **Model** (`scripts/model.py`): logistic regression, random forest and XGBoost on 3 feature sets, using 5-fold cross-validation **grouped by channel**, so no channel appears on both sides. Final scoring is on the held-out channels. Class imbalance is handled with class weights. The score is the title's percentile among real titles.
5. **Analyse and report** (`scripts/analyse.py`, `scripts/report.py`): structure tests and plots.

![Model comparison](outputs/plots/model_comparison.png)

## Run it

```bash
pip install -r requirements-dev.txt   # app only: requirements.txt
cp .env.example .env               # add a YouTube Data API v3 key (only needed to collect)
python scripts/collect_data.py     # then: python scripts/collect_channels.py
python scripts/label_virality.py && python scripts/extract_features.py
python scripts/model.py && python scripts/analyse.py && python scripts/report.py
python predict.py "your title"     # or: streamlit run app.py
python -m pytest tests             # offline tests for the collectors
```

To change the keywords, edit `keywords.txt` and re-run `python scripts/model.py`.

## Stack

Python, YouTube Data API v3, SQLite, pandas, SciPy, scikit-learn, XGBoost, VADER, Matplotlib, Streamlit.

## Author

Teja | B.Tech Energy Engineering, IIT Guwahati
