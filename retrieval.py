import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from preprocessing import clean_text


def normalize_scores(scores):
    scores = np.array(scores, dtype=float)

    if len(scores) == 0:
        return scores

    min_score = scores.min()
    max_score = scores.max()

    if max_score - min_score == 0:
        return np.zeros_like(scores)

    return (scores - min_score) / (max_score - min_score)


class EvidenceRetriever:
    def __init__(self):
        self.evidence_df = None
        self.vectorizer = None
        self.tfidf_matrix = None
        self.bm25 = None

    def fit(self, evidence_df):
        self.evidence_df = evidence_df.reset_index(drop=True)

        evidence_texts = self.evidence_df["evidence_clean"].tolist()

        self.vectorizer = TfidfVectorizer(
            lowercase=False,
            ngram_range=(1, 2),
            max_features=20000,
            sublinear_tf=True
        )

        self.tfidf_matrix = self.vectorizer.fit_transform(evidence_texts)

        tokenized_docs = [doc.split() for doc in evidence_texts]
        self.bm25 = BM25Okapi(tokenized_docs)

    def search(self, claim, top_k=20, method="hybrid"):
        claim_clean = clean_text(claim)

        query_vector = self.vectorizer.transform([claim_clean])
        tfidf_scores = linear_kernel(query_vector, self.tfidf_matrix).flatten()

        bm25_scores = self.bm25.get_scores(claim_clean.split())

        if method == "tfidf":
            final_scores = tfidf_scores

        elif method == "bm25":
            final_scores = bm25_scores

        else:
            final_scores = (
                0.5 * normalize_scores(tfidf_scores)
                + 0.5 * normalize_scores(bm25_scores)
            )

        top_indices = np.argsort(final_scores)[::-1][:top_k]

        results = self.evidence_df.iloc[top_indices].copy()
        results["tfidf_score"] = tfidf_scores[top_indices]
        results["bm25_score"] = bm25_scores[top_indices]
        results["retrieval_score"] = final_scores[top_indices]

        return results.reset_index(drop=True)