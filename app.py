"""Streamlit app: score YouTube titles for virality.

Run:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from predict import bundle, score
from scripts.features import kw_column

st.set_page_config(page_title="YouTube Title Virality Scorer", page_icon="📈", layout="centered")
st.title("YouTube Title Virality Scorer")
st.caption("Trained on 50,000+ AI-education videos. 'Viral' = 5x or more the views of the channel's "
           "typical video, so the score rates the title, not the channel's size.")

is_short = st.toggle("This video is a Short (3 minutes or less)")
titles = st.text_area("Titles to compare (one per line)",
                      "Machine Learning Full Course for Beginners (2026)\nI tried the new AI tool everyone is talking about",
                      height=110)

rows = [score(t.strip(), is_short) for t in titles.splitlines() if t.strip()]
if rows:
    best = max(rows, key=lambda r: r["virality_score"])
    for r in rows:
        with st.container(border=True):
            c1, c2 = st.columns([1, 3])
            c1.metric("Score", f"{r['virality_score']}/100")
            c2.markdown(f"**{r['title']}**")
            c2.write(f"Chance of a 5x breakout: **{r['probability_viral']:.0%}** "
                     f"(average title {r['base_rate']:.0%})")
            if r["keywords_found"]:
                c2.write("  ".join(f"{'🟢' if c > 0 else '🔴'} `{k}`" for k, c in r["keywords_found"]))
            else:
                c2.write("No tracked keywords found.")
    if len(rows) > 1:
        st.success(f"Strongest title: **{best['title']}**")

with st.expander("Which keywords does the model look for?"):
    b = bundle()
    lr = b["model"].named_steps["logisticregression"]
    w = pd.Series(lr.coef_[0], index=b["columns"])
    names = {kw_column(k): k for k in b["keywords"]}
    kw = w[list(names)].rename(index=names).sort_values()
    st.write("Weight > 0 helps, < 0 hurts (logistic regression, after scaling).")
    st.bar_chart(kw)

st.caption("Honest limits: the model ranks titles about 2x better than chance (ROC-AUC 0.62 on channels it never saw). "
           "Thumbnails, topic timing and video quality matter more than the title alone.")
