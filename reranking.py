import numpy as np
from sentence_transformers import SentenceTransformer


def normalize_scores(scores):
    scores = np.array(scores, dtype=float)

    if len(scores) == 0:
        return scores

    min_score = scores.min()
    max_score = scores.max()

    if max_score - min_score == 0:
        return np.zeros_like(scores)

    return (scores - min_score) / (max_score - min_score)


class SemanticReranker:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.evidence_df = None
        self.evidence_embeddings = None

    def fit(self, evidence_df):
        self.evidence_df = evidence_df.reset_index(drop=True)

        evidence_texts = self.evidence_df["evidence"].tolist()

        self.evidence_embeddings = self.model.encode(
            evidence_texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

    def rerank(self, claim, candidates, top_k=5):
        claim_embedding = self.model.encode(
            [claim],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]

        candidate_doc_ids = candidates["doc_id"].astype(int).tolist()
        candidate_embeddings = self.evidence_embeddings[candidate_doc_ids]

        semantic_scores = candidate_embeddings @ claim_embedding

        results = candidates.copy()
        results["semantic_score"] = semantic_scores

        results["final_score"] = (
            0.4 * normalize_scores(results["retrieval_score"])
            + 0.6 * normalize_scores(results["semantic_score"])
        )

        results = results.sort_values("final_score", ascending=False)

        return results.head(top_k).reset_index(drop=True)