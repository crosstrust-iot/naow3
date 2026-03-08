import sys
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import NLP_DIR, OUTPUT_DIR

TEXT_COL = "title"

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

try:
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    import nltk
    nltk.download("vader_lexicon", quiet=True)
    HAS_VADER = True
except ImportError:
    HAS_VADER = False


def load_corpus(filepath: Path) -> pd.DataFrame:
    return pd.read_csv(filepath)


def run_transformer_sentiment(df: pd.DataFrame, batch_size: int = 32) -> pd.DataFrame:
    model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    classifier = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, device=-1, truncation=True, max_length=512)

    label_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
    results = []
    texts = df[TEXT_COL].tolist()

    for i in tqdm(range(0, len(texts), batch_size), desc="Sentiment analysis"):
        batch = [str(t)[:512] for t in texts[i:i + batch_size]]
        preds = classifier(batch)
        results.extend(preds)

    df["sentiment_class"] = [r["label"].lower() for r in results]
    df["sentiment_score"] = [
        r["score"] * label_map.get(r["label"].lower(), 0.0) for r in results
    ]
    return df


def run_vader_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    sia = SentimentIntensityAnalyzer()
    scores = df[TEXT_COL].apply(lambda x: sia.polarity_scores(str(x)))
    df["sentiment_score"] = scores.apply(lambda x: x["compound"])
    df["sentiment_class"] = df["sentiment_score"].apply(
        lambda s: "positive" if s > 0.05 else ("negative" if s < -0.05 else "neutral")
    )
    return df


def aggregate_sentiment_by_protocol(df: pd.DataFrame) -> pd.DataFrame:
    agg = df.groupby("protocol").agg(
        total_posts=("post_id", "count"),
        positive_pct=("sentiment_class", lambda x: (x == "positive").mean()),
        negative_pct=("sentiment_class", lambda x: (x == "negative").mean()),
        neutral_pct=("sentiment_class", lambda x: (x == "neutral").mean()),
        mean_sentiment=("sentiment_score", "mean"),
    ).reset_index()
    return agg


def main():
    corpus_file = NLP_DIR / "governance_forum_corpus.csv"
    if not corpus_file.exists():
        print(f"File not found: {corpus_file}")
        return

    df = load_corpus(corpus_file)
    if df.empty:
        print("Empty corpus. Please populate with actual data.")
        return

    print(f"Loaded {len(df)} forum posts")

    if HAS_TRANSFORMERS:
        print("Using: cardiffnlp/twitter-roberta-base-sentiment-latest")
        df = run_transformer_sentiment(df)
    elif HAS_VADER:
        print("Using: NLTK VADER (transformers not available)")
        df = run_vader_sentiment(df)
    else:
        print("No sentiment model available. Install transformers or nltk.")
        return

    out_dir = OUTPUT_DIR / "nlp"
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_out = out_dir / "sentiment_results.csv"
    df[["post_id", "protocol", "sentiment_class", "sentiment_score"]].to_csv(labels_out, index=False)

    agg = aggregate_sentiment_by_protocol(df)
    agg.to_csv(out_dir / "sentiment_by_protocol.csv", index=False)

    print(f"\nResults saved to {out_dir}")
    print(f"Distribution: {df['sentiment_class'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
