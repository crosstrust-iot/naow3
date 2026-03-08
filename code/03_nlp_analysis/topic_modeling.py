import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import NLP_DIR, OUTPUT_DIR

try:
    from gensim import corpora, models
    from gensim.utils import simple_preprocess
    HAS_GENSIM = True
except ImportError:
    HAS_GENSIM = False

try:
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer
    HAS_SKLEARN_LDA = True
except ImportError:
    HAS_SKLEARN_LDA = False

try:
    from nltk.corpus import stopwords
    import nltk
    nltk.download("stopwords", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))
except ImportError:
    STOP_WORDS = set()


def tokenize_simple(text: str) -> list[str]:
    tokens = str(text).lower().split()
    return [t for t in tokens if len(t) >= 3 and t.isalpha() and t not in STOP_WORDS]


def run_gensim_lda(texts: list[list[str]], num_topics: int = 15, passes: int = 20) -> tuple:
    dictionary = corpora.Dictionary(texts)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    corpus = [dictionary.doc2bow(t) for t in texts]

    lda = models.LdaMulticore(
        corpus=corpus, id2word=dictionary, num_topics=num_topics,
        passes=passes, random_state=42, workers=2,
    )

    coherence_model = models.CoherenceModel(model=lda, texts=texts, dictionary=dictionary, coherence="c_v")
    coherence = coherence_model.get_coherence()

    dominant_topics = []
    topic_probs = []
    for bow in corpus:
        topic_dist = lda.get_document_topics(bow, minimum_probability=0.0)
        if topic_dist:
            best = max(topic_dist, key=lambda x: x[1])
            dominant_topics.append(best[0])
            topic_probs.append(best[1])
        else:
            dominant_topics.append(-1)
            topic_probs.append(0.0)

    topic_words = []
    for idx in range(lda.num_topics):
        words = lda.show_topic(idx, topn=10)
        topic_words.append({
            "topic_id": idx,
            "top_words": ", ".join([w for w, _ in words]),
            "word_weights": ", ".join([f"{p:.4f}" for _, p in words]),
        })

    return dominant_topics, topic_probs, coherence, topic_words


def run_sklearn_lda(texts: list[str], num_topics: int = 15) -> tuple:
    vectorizer = CountVectorizer(max_df=0.5, min_df=5, stop_words="english", max_features=5000)
    dtm = vectorizer.fit_transform(texts)

    lda = LatentDirichletAllocation(
        n_components=num_topics, random_state=42, max_iter=20, learning_method="online",
    )
    doc_topics = lda.fit_transform(dtm)

    dominant_topics = doc_topics.argmax(axis=1).tolist()
    topic_probs = doc_topics.max(axis=1).tolist()

    feature_names = vectorizer.get_feature_names_out()
    topic_words = []
    for idx, comp in enumerate(lda.components_):
        top_indices = comp.argsort()[-10:][::-1]
        top_words = [feature_names[i] for i in top_indices]
        top_weights = [comp[i] / comp.sum() for i in top_indices]
        topic_words.append({
            "topic_id": idx,
            "top_words": ", ".join(top_words),
            "word_weights": ", ".join([f"{w:.4f}" for w in top_weights]),
        })

    return dominant_topics, topic_probs, None, topic_words


def main():
    corpus_file = NLP_DIR / "governance_forum_corpus.csv"
    if not corpus_file.exists():
        print(f"File not found: {corpus_file}")
        return

    df = pd.read_csv(corpus_file)
    if df.empty:
        print("Empty corpus. Please populate with actual data.")
        return

    print(f"Loaded {len(df)} documents")

    num_topics = 15

    if HAS_GENSIM:
        print("Using: gensim LDA")
        if hasattr(simple_preprocess, '__call__'):
            texts = df["title"].apply(
                lambda x: [t for t in simple_preprocess(str(x), deacc=True, min_len=3) if t not in STOP_WORDS]
            ).tolist()
        else:
            texts = df["title"].apply(tokenize_simple).tolist()
        dominant_topics, topic_probs, coherence, topic_words = run_gensim_lda(texts, num_topics)
        if coherence:
            print(f"Coherence score (C_v): {coherence:.4f}")
    elif HAS_SKLEARN_LDA:
        print("Using: sklearn LDA (gensim not available)")
        texts_raw = df["title"].astype(str).tolist()
        dominant_topics, topic_probs, coherence, topic_words = run_sklearn_lda(texts_raw, num_topics)
    else:
        print("No LDA implementation available. Install gensim or scikit-learn.")
        return

    df["topic_cluster"] = dominant_topics
    df["topic_probability"] = topic_probs

    out_dir = OUTPUT_DIR / "nlp"
    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(topic_words).to_csv(out_dir / "topic_definitions.csv", index=False)
    df[["post_id", "protocol", "topic_cluster", "topic_probability"]].to_csv(
        out_dir / "topic_assignments.csv", index=False,
    )

    topic_dist = df.groupby(["protocol", "topic_cluster"]).size().unstack(fill_value=0)
    topic_dist.to_csv(out_dir / "topic_distribution_by_protocol.csv")

    print(f"\nResults saved to {out_dir}")
    print(f"Topic distribution:\n{df['topic_cluster'].value_counts().head(10)}")


if __name__ == "__main__":
    main()
