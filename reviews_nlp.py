"""Task 7: Naive Bayes vs Linear SVM text classification on customer reviews."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

EXPLANATIONS = {
    "56a453a55f": (
        "MultinomialNB is swayed by the high prior of Very good and positive words like "
        "'great', 'good', and 'nice', whereas LinearSVC assigns strong negative weights "
        "to 'gross', 'disappointment', 'lame', and 'stale'."
    ),
    "7075cc498a": (
        "MultinomialNB aggregates isolated positive terms ('beautiful', 'excellent', 'good') "
        "about decor and service, while LinearSVC captures negated and negative bigrams "
        "('not fresh', 'not much', 'bland', 'stale') about the food."
    ),
    "a06ebacd0c": (
        "MultinomialNB treats 'like', 'good', 'great', and 'decent' independently without "
        "negation scope, whereas LinearSVC learns strong negative weights on bigrams like "
        "'not like', 'not good', 'filthy', and 'gross'."
    ),
    "45efc5a244": (
        "MultinomialNB leans toward the dominant Very good class prior from mild positive words, "
        "while LinearSVC's discriminative margin balances 'not perfect' and 'so so' against "
        "casual praise to predict Good."
    ),
    "e2c62e6df6": (
        "MultinomialNB is pulled to Very good by strong praise ('good', 'outstanding') for "
        "the appetizer, whereas LinearSVC weighs hedging and contrastive bigrams like "
        "'average at best' and 'aside from' to predict Bad."
    ),
}


def run_reviews_comparison(
    reviews_path: str | Path = "CairoGo_common/reviews/reviews_labelled.csv",
) -> dict:
    """Train NB and LinearSVC pipelines on reviews_labelled.csv and extract disagreements."""
    df = pd.read_csv(reviews_path)
    tr_df, va_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["rating_label"]
    )

    nb_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", MultinomialNB(alpha=0.5)),
    ])
    svm_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LinearSVC(C=1.0, random_state=42)),
    ])

    nb_pipe.fit(tr_df["text"], tr_df["rating_label"])
    svm_pipe.fit(tr_df["text"], tr_df["rating_label"])

    nb_pred = nb_pipe.predict(va_df["text"])
    svm_pred = svm_pipe.predict(va_df["text"])
    y_true = va_df["rating_label"].to_numpy()

    va_eval = va_df[["review_id", "rating_label"]].copy()
    va_eval["nb_pred"] = nb_pred
    va_eval["svm_pred"] = svm_pred
    disagree_df = va_eval[va_eval["nb_pred"] != va_eval["svm_pred"]].copy()

    selected = []
    lookup = disagree_df.set_index("review_id")
    for rid, why in EXPLANATIONS.items():
        if rid in lookup.index:
            row = lookup.loc[rid]
            selected.append({
                "review_id": str(rid),
                "nb_pred": str(row["nb_pred"]),
                "svm_pred": str(row["svm_pred"]),
                "why": why,
            })

    if len(selected) < 5:
        for _, row in disagree_df.iterrows():
            rid = str(row["review_id"])
            if any(x["review_id"] == rid for x in selected):
                continue
            selected.append({
                "review_id": rid,
                "nb_pred": str(row["nb_pred"]),
                "svm_pred": str(row["svm_pred"]),
                "why": (
                    "MultinomialNB relies on class priors and independent token counts, "
                    "while LinearSVC weights discriminative n-grams along the decision margin."
                ),
            })
            if len(selected) == 5:
                break

    return {
        "n_train": int(len(tr_df)),
        "n_val": int(len(va_df)),
        "nb_accuracy": round(float(accuracy_score(y_true, nb_pred)), 4),
        "nb_macro_f1": round(float(f1_score(y_true, nb_pred, average="macro")), 4),
        "svm_accuracy": round(float(accuracy_score(y_true, svm_pred)), 4),
        "svm_macro_f1": round(float(f1_score(y_true, svm_pred, average="macro")), 4),
        "n_disagreements": int(len(disagree_df)),
        "review_disagreements": selected,
    }


if __name__ == "__main__":
    res = run_reviews_comparison()
    print({k: v for k, v in res.items() if k != "review_disagreements"})
    for item in res["review_disagreements"]:
        print(item["review_id"], "| NB:", item["nb_pred"], "| SVM:", item["svm_pred"], "| words:", len(item["why"].split()))
