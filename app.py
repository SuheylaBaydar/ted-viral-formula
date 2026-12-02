"""

"""
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import spacy
import streamlit as st
import textstat
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize

N_SEGMENTS = 10
HERE = Path(__file__).parent
VERB_TAGS = {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ"}
PRON = {
    "i_rate": {"i", "me", "my", "mine", "myself"},
    "we_rate": {"we", "us", "our", "ours", "ourselves"},
    "you_rate": {"you", "your", "yours", "yourself", "yourselves"},
}
LABELS = {
    "wpm": "",
    "question_rate": "",
    "past_ratio": "",
    "flesch": "",
    "ttr_1000": "",
    "i_rate": "",
    "we_rate": "",
    "you_rate": "",
    "laughter_pm": "",
    "applause_pm": "",
    "sent_mean": "",
    "sent_std": "",
    "sent_rise": "",
}


# ----------------------------------------------------------------------------
#
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Modeller yükleniyor...")
def load_resources():
    for pkg in ["vader_lexicon", "punkt", "punkt_tab", "cmudict"]:
        nltk.download(pkg, quiet=True)
    try:
        nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])
    except OSError:
        from spacy.cli import download
        download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm", disable=["ner", "parser", "lemmatizer"])
    bundle = joblib.load(HERE / "model.joblib")
    ref = pd.read_csv(HERE / "features.csv") if (HERE / "features.csv").exists() else None
    return nlp, SentimentIntensityAnalyzer(), bundle, ref


# ----------------------------------------------------------------------------
# 
# ----------------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"([.?!])([A-Z])", r"\1 \2", text)
    return re.sub(r"\s+", " ", text).strip()


def ling_features(doc, text: str, minutes: float) -> dict:
    words = [t.lower_ for t in doc if t.is_alpha]
    n = max(len(words), 1)
    per_k = lambda c: c / n * 1000
    verbs = [t.tag_ for t in doc if t.tag_ in VERB_TAGS]
    window = words[:1000]
    feats = {
        "n_words": n,
        "wpm": n / max(minutes, 0.1),
        "question_rate": per_k(text.count("?")),
        "past_ratio": verbs.count("VBD") / max(len(verbs), 1),
        "flesch": textstat.flesch_reading_ease(text),
        "ttr_1000": len(set(window)) / max(len(window), 1),
    }
    for name, vocab in PRON.items():
        feats[name] = per_k(sum(w in vocab for w in words))
    return feats


def emotional_arc(sia, text: str, k: int = N_SEGMENTS) -> list:
    scores = [sia.polarity_scores(s)["compound"] for s in sent_tokenize(text)]
    if not scores:
        return [0.0] * k
    return [float(np.mean(c)) if len(c) else 0.0 for c in np.array_split(scores, k)]


def arc_features(arc) -> dict:
    a = np.asarray(arc)
    return {
        "sent_mean": a.mean(),
        "sent_std": a.std(),
        "sent_start": a[0],
        "sent_end": a[-1],
        "sent_rise": a[-1] - a[0],
        "sent_low_pos": int(a.argmin()),
        "sent_changes": int((np.diff(np.sign(a - a.mean())) != 0).sum()),
    }


def analyze(raw: str, minutes: float, nlp, sia, bundle):
    laughter = len(re.findall(r"\(Laughter\)", raw, flags=re.I))
    applause = len(re.findall(r"\(Applause\)", raw, flags=re.I))
    text = clean_text(raw)
    f = ling_features(nlp(text), text, minutes)
    f.update(laughter_pm=laughter / minutes, applause_pm=applause / minutes, minutes=minutes)
    arc = emotional_arc(sia, text)
    f.update(arc_features(arc))

    cols = bundle["features"]
    missing = [c for c in cols if c not in f]
    row = pd.DataFrame([{c: f.get(c, 0.0) for c in cols}])
    pred = float(bundle["model"].predict(row)[0])
    pct = float((np.asarray(bundle["train_popularity"]) < pred).mean() * 100)
    return pred, pct, arc, f, missing


# ----------------------------------------------------------------------------
# 
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="TED Viral Formula Analysis", page_icon="🎤", layout="wide")
    st.title(" TED Viral Formula Analysis")
    st.caption("Paste a speech transcript to view its linguistic features, emotional curve, "
               "and estimated popularity percentage based on TED Talks.")

    nlp, sia, bundle, ref = load_resources()

    left, right = st.columns([3, 1])
    with left:
        raw = st.text_area("Speech Transcript (English)", height=280,
                           placeholder="Paste the text here. If there are any (Laughter) and (Applause) notes,they are included." ")
    with right:
        n_words = len(raw.split())
        default_min = max(round(n_words / 150, 1), 1.0)
        minutes = st.number_input("Time (minutes)", min_value=1.0, max_value=120.0,
                                  value=float(default_min), step=0.5,
                                  help="If unknown, it is estimated at ~150 words per minute.")
        st.metric("Number of words", n_words)
        run = st.button("Analyze", type="primary", width="stretch")

    if not run:
        return
    if n_words < 300:
        st.warning("Please enter a text of at least 300 words for a reliable analysis.")
        return

    with st.spinner("Analyzing..."):
        pred, pct, arc, f, missing = analyze(raw, minutes, nlp, sia, bundle)

    if missing:
        st.warning("The model expects the following attributes, but the application does not calculate them; 0 was accepted: "
                   + ", ".join(missing))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Estimated popularity percentage", f"%{pct:.0f}")
    c2.metric("Popularity score (z)", f"{pred:+.2f}")
    c3.metric("Laughs per minute", f"{f['laughter_pm']:.2f}")
    c4.metric("Question / 1,000 words", f"{f['question_rate']:.1f}")

    st.subheader("Emotional Curve")
    x = (np.arange(N_SEGMENTS) + 0.5) * (100 / N_SEGMENTS)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(x, arc, marker="o", color="#1e88e5", label="This text")
    if ref is not None and {"popularity", "sent_start", "sent_end"}.issubset(ref.columns):
        top = ref[ref["popularity"] >= ref["popularity"].quantile(0.8)]
        ax.plot([x[0], x[-1]], [top["sent_start"].mean(), top["sent_end"].mean()],
                ls="--", color="gray", label="En popüler %20 (başlangıç → bitiş ort.)")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("The Progress of the Speech (%)"); ax.set_ylabel("Emotion (VADER)")
    ax.legend(loc="best"); fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Linguistic features")
    table = pd.DataFrame({"Özellik": [LABELS[k] for k in LABELS], "This text": [f[k] for k in LABELS]})
    if ref is not None and "popularity" in ref.columns:
        top = ref[ref["popularity"] >= ref["popularity"].quantile(0.8)]
        table["Most popular %20 (medyan)"] = [top[k].median() if k in top else np.nan for k in LABELS]
        table["All speach (medyan)"] = [ref[k].median() if k in ref else np.nan for k in LABELS]
    st.dataframe(table.round(3), hide_index=True, width="stretch")

    st.caption("Note: The prediction is based solely on the linguistic features of the text. Factors such as the speaker's fame, the topic, and "
               "broadcast conditions are not included in the model; the results do not imply causality.")


if __name__ == "__main__":
    main()
