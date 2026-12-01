"""
TED Viral Formül Analizi - Streamlit uygulaması

Gerekli dosyalar (bu dosyayla aynı klasörde):
  - model.joblib   (notebook'un outputs/ klasöründen)
  - features.csv   (isteğe bağlı; karşılaştırma tablosu için)
Çalıştırma:  streamlit run app.py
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
    "wpm": "Dakikadaki kelime",
    "question_rate": "Soru / 1000 kelime",
    "past_ratio": "Geçmiş zaman oranı",
    "flesch": "Okunabilirlik (Flesch)",
    "ttr_1000": "Kelime çeşitliliği",
    "i_rate": "'I' / 1000 kelime",
    "we_rate": "'We' / 1000 kelime",
    "you_rate": "'You' / 1000 kelime",
    "laughter_pm": "Kahkaha / dakika",
    "applause_pm": "Alkış / dakika",
    "sent_mean": "Ortalama duygu",
    "sent_std": "Duygu dalgalanması",
    "sent_rise": "Sona doğru yükseliş",
}


# ----------------------------------------------------------------------------
# Kaynakları bir kez yükle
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
# Notebook'taki öznitelik fonksiyonlarının aynısı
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
# Arayüz
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="TED Viral Formül Analizi", page_icon="🎤", layout="wide")
    st.title("🎤 TED Viral Formül Analizi")
    st.caption("Bir konuşma metni yapıştırın; dilsel özelliklerini, duygu eğrisini ve "
               "TED konuşmalarına göre tahmini popülerlik yüzdeliğini görün.")

    nlp, sia, bundle, ref = load_resources()

    left, right = st.columns([3, 1])
    with left:
        raw = st.text_area("Konuşma metni (İngilizce)", height=280,
                           placeholder="Metni buraya yapıştırın. (Laughter) ve (Applause) notları varsa sayılır.")
    with right:
        n_words = len(raw.split())
        default_min = max(round(n_words / 150, 1), 1.0)
        minutes = st.number_input("Süre (dakika)", min_value=1.0, max_value=120.0,
                                  value=float(default_min), step=0.5,
                                  help="Bilinmiyorsa dakikada ~150 kelimeyle tahmin edilir.")
        st.metric("Kelime sayısı", n_words)
        run = st.button("Analiz et", type="primary", width="stretch")

    if not run:
        return
    if n_words < 300:
        st.warning("Güvenilir bir analiz için en az 300 kelimelik bir metin girin.")
        return

    with st.spinner("Analiz ediliyor..."):
        pred, pct, arc, f, missing = analyze(raw, minutes, nlp, sia, bundle)

    if missing:
        st.warning("Model şu öznitelikleri bekliyor ama uygulama bunları hesaplamıyor; 0 kabul edildi: "
                   + ", ".join(missing))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tahmini popülerlik yüzdeliği", f"%{pct:.0f}")
    c2.metric("Popülerlik skoru (z)", f"{pred:+.2f}")
    c3.metric("Kahkaha / dakika", f"{f['laughter_pm']:.2f}")
    c4.metric("Soru / 1000 kelime", f"{f['question_rate']:.1f}")

    st.subheader("Duygu eğrisi")
    x = (np.arange(N_SEGMENTS) + 0.5) * (100 / N_SEGMENTS)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.plot(x, arc, marker="o", color="#1e88e5", label="Bu metin")
    if ref is not None and {"popularity", "sent_start", "sent_end"}.issubset(ref.columns):
        top = ref[ref["popularity"] >= ref["popularity"].quantile(0.8)]
        ax.plot([x[0], x[-1]], [top["sent_start"].mean(), top["sent_end"].mean()],
                ls="--", color="gray", label="En popüler %20 (başlangıç → bitiş ort.)")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Konuşmanın ilerleyişi (%)"); ax.set_ylabel("Duygu (VADER)")
    ax.legend(loc="best"); fig.tight_layout()
    st.pyplot(fig)

    st.subheader("Dilsel özellikler")
    table = pd.DataFrame({"Özellik": [LABELS[k] for k in LABELS], "Bu metin": [f[k] for k in LABELS]})
    if ref is not None and "popularity" in ref.columns:
        top = ref[ref["popularity"] >= ref["popularity"].quantile(0.8)]
        table["En popüler %20 (medyan)"] = [top[k].median() if k in top else np.nan for k in LABELS]
        table["Tüm konuşmalar (medyan)"] = [ref[k].median() if k in ref else np.nan for k in LABELS]
    st.dataframe(table.round(3), hide_index=True, width="stretch")

    st.caption("Not: Tahmin yalnızca metnin dilsel özelliklerine dayanır. Konuşmacının ünü, konu ve "
               "yayın koşulları gibi etkenler modelde yoktur; sonuçlar nedensellik göstermez.")


if __name__ == "__main__":
    main()
