"""Title features shared by training and prediction (so both see exactly the same thing)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parent.parent
KEYWORDS_FILE = ROOT / "keywords.txt"

_vader = SentimentIntensityAnalyzer()
TOKEN = re.compile(r"[a-z][a-z0-9+#.]*[a-z0-9+#]|[a-z]")
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
POWER_WORDS = {"free", "easy", "complete", "beginner", "beginners", "master", "full", "ultimate",
               "best", "secret", "insane", "crazy", "simple", "fast", "step", "guide"}
HOWTO = re.compile(r"^\s*(how to|how i|how you|how we)\b", re.I)
LISTICLE = re.compile(r"\b(top\s+\d+|\d+\s+(ways|tips|tools|things|steps|reasons|mistakes|projects|ai|best))\b", re.I)
YEAR = re.compile(r"\b20(2[3-9])\b")
QUESTION_START = re.compile(r"^\s*(what|why|how|is|are|can|should|do|does|will|which|who)\b", re.I)


def tokens(title):
    """Lower-case words; numbers become '<num>' so '5 ways' and '7 ways' count as one pattern."""
    t = re.sub(r"\d+", " <num> ", title.lower())
    words = TOKEN.findall(t.replace("<num>", "numtoken"))
    return ["<num>" if w == "numtoken" else w for w in words]


def ngrams(title):
    toks = tokens(title)
    return set(toks) | {f"{a} {b}" for a, b in zip(toks, toks[1:])}


def load_keywords(path=KEYWORDS_FILE):
    lines = Path(path).read_text().splitlines()
    return [ln.split("#", 1)[0].strip() if not ln.lstrip().startswith("#") else "" for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


STRUCTURE_COLUMNS = [
    "is_short", "n_words", "n_chars", "has_number", "starts_with_number", "is_listicle", "is_howto",
    "is_question", "n_caps_words", "has_exclaim", "n_emoji", "has_pipe_or_dash", "has_brackets",
    "has_year", "n_hashtags", "has_i", "has_you", "n_power_words", "sentiment",
]


def structure(title, is_short):
    words = title.split()
    lower = set(tokens(title))
    caps = [w for w in words if len(w) >= 3 and w.isupper() and w.isalpha()]
    return {
        "is_short": int(is_short),
        "n_words": len(words),
        "n_chars": len(title),
        "has_number": int(bool(re.search(r"\d", title))),
        "starts_with_number": int(bool(re.match(r"\s*\d", title))),
        "is_listicle": int(bool(LISTICLE.search(title))),
        "is_howto": int(bool(HOWTO.search(title))),
        "is_question": int("?" in title or bool(QUESTION_START.search(title))),
        "n_caps_words": len(caps),
        "has_exclaim": int("!" in title),
        "n_emoji": len(EMOJI.findall(title)),
        "has_pipe_or_dash": int(bool(re.search(r"\s[|\-–—:]\s|:", title))),
        "has_brackets": int(bool(re.search(r"[\[\(]", title))),
        "has_year": int(bool(YEAR.search(title))),
        "n_hashtags": title.count("#"),
        "has_i": int(bool({"i", "i'm", "my", "me"} & lower)),
        "has_you": int(bool({"you", "your", "you're"} & lower)),
        "n_power_words": len(POWER_WORDS & lower),
        "sentiment": _vader.polarity_scores(title)["compound"],
    }


def kw_column(kw):
    # XGBoost refuses '<' in feature names, so '<num>' becomes 'N'.
    return "kw: " + kw.replace("<num>", "N")


def build_matrix(titles, is_short, keywords):
    """One row per title: structure features + one 0/1 column per chosen keyword."""
    rows = []
    for title, short in zip(titles, is_short):
        row = structure(title, short)
        grams = ngrams(title)
        for kw in keywords:
            row[kw_column(kw)] = int(kw in grams)
        rows.append(row)
    return pd.DataFrame(rows, columns=STRUCTURE_COLUMNS + [kw_column(k) for k in keywords]).astype(float)
