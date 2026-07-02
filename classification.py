import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _l2_normalize(vector):
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


class ClaimClassifier:
    def __init__(
        self,
        embedding_model="sentence-transformers/all-mpnet-base-v2",
        nli_model="cross-encoder/nli-deberta-v3-xsmall",
        retrieval_top_k=8,
    ):
        self.encoder = SentenceTransformer(embedding_model)
        self.nli_model = CrossEncoder(nli_model)
        self.retrieval_top_k = retrieval_top_k

        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=3000,
                class_weight="balanced"
            ))
        ])

        self.classes_ = None

        self.claim_centroid = None
        self.evidence_centroid = None
        self.claim_sim_mean = None
        self.claim_sim_std = None
        self.evidence_sim_mean = None
        self.evidence_sim_std = None

        self.evidence_texts = None
        self.evidence_embeddings = None

    def _encode(self, texts):
        return self.encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=64
        )

    def _nli_features(self, evidences, claims):
        """
        Run (evidence, claim) pairs through the NLI cross-encoder, with
        evidence as the premise and claim as the hypothesis -- i.e. "does
        this evidence entail, contradict, or say nothing about this
        claim." Entailment direction is asymmetric, so this order
        matters: passing claim as the premise instead degrades
        contradiction detection specifically.
        """
        pairs = list(zip(evidences, claims))
        probs = self.nli_model.predict(
            pairs,
            apply_softmax=True,
            batch_size=32,
            show_progress_bar=False
        )
        return np.asarray(probs)

    def _fit_domain_reference(self, claim_emb, evidence_emb):
        self.claim_centroid = _l2_normalize(claim_emb.mean(axis=0))
        self.evidence_centroid = _l2_normalize(evidence_emb.mean(axis=0))

        claim_sims = claim_emb @ self.claim_centroid
        evidence_sims = evidence_emb @ self.evidence_centroid

        self.claim_sim_mean = float(claim_sims.mean())
        self.claim_sim_std = float(claim_sims.std())
        self.evidence_sim_mean = float(evidence_sims.mean())
        self.evidence_sim_std = float(evidence_sims.std())

    def _domain_relevance(self, claim_emb, evidence_emb):
        claim_sim = float(claim_emb @ self.claim_centroid)
        evidence_sim = float(evidence_emb @ self.evidence_centroid)

        claim_threshold = self.claim_sim_mean - 2.5 * self.claim_sim_std
        evidence_threshold = self.evidence_sim_mean - 2.5 * self.evidence_sim_std

        in_domain = (claim_sim >= claim_threshold) and (evidence_sim >= evidence_threshold)

        return {
            "in_domain": bool(in_domain),
            "claim_relevance": round(claim_sim, 4),
            "evidence_relevance": round(evidence_sim, 4),
        }

    def _build_evidence_corpus(self, evidence_series, evidence_emb_all):
        evidence_series = evidence_series.reset_index(drop=True)
        _, unique_positions = np.unique(evidence_series.values, return_index=True)
        unique_positions = np.sort(unique_positions)

        self.evidence_texts = evidence_series.iloc[unique_positions].tolist()
        self.evidence_embeddings = evidence_emb_all[unique_positions]

    def _combine_features(self, nli_probs, claim_emb, evidence_emb):
        """
        Combine the NLI cross-encoder's directional signal (does this
        evidence agree/disagree/say-nothing about the claim) with the
        bi-encoder embeddings' richer semantic content. NLI alone only
        gives the classifier 3 numbers per example to work with --
        adding the embeddings back costs no extra model calls, since
        they're already computed for retrieval.
        """
        cosine_sim = np.sum(claim_emb * evidence_emb, axis=1, keepdims=True)
        diff = np.abs(claim_emb - evidence_emb)
        prod = claim_emb * evidence_emb

        return np.concatenate([nli_probs, cosine_sim, diff, prod], axis=1)

    def fit(self, train_df, tune=True):
        claims = train_df["claim"].tolist()
        evidences = train_df["evidence"].tolist()

        claim_emb = self._encode(claims)
        evidence_emb = self._encode(evidences)

        self._fit_domain_reference(claim_emb, evidence_emb)
        self._build_evidence_corpus(train_df["evidence"], evidence_emb)

        nli_probs = self._nli_features(evidences, claims)

        x_train = self._combine_features(nli_probs, claim_emb, evidence_emb)
        y_train = np.asarray(train_df["label"].tolist())

        if tune:
            param_grid = {"classifier__C": [0.1, 0.5, 1.0, 2.0, 5.0]}
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            search = GridSearchCV(
                self.model,
                param_grid,
                cv=cv,
                scoring="f1_macro",
                n_jobs=-1
            )
            search.fit(x_train, y_train)
            self.model = search.best_estimator_
        else:
            self.model.fit(x_train, y_train)

        self.classes_ = self.model.named_steps["classifier"].classes_

    def predict_batch_on_pairs(self, claims, evidences):
        """
        Classify a batch of known (claim, evidence) pairs directly --
        no retrieval involved. Used for evaluation against a labeled
        dataset, where the correct evidence is already given and we
        only want to measure the classifier's own accuracy, separate
        from retrieval quality.
        """
        claim_emb = self._encode(claims)
        evidence_emb = self._encode(evidences)

        nli_probs = self._nli_features(evidences, claims)

        x = self._combine_features(nli_probs, claim_emb, evidence_emb)
        return self.model.predict(x)

    def retrieve_evidence(self, claim_embedding, top_k=None):
        if top_k is None:
            top_k = self.retrieval_top_k

        similarities = self.evidence_embeddings @ claim_embedding
        top_k = min(top_k, len(similarities))
        top_indices = np.argsort(similarities)[::-1][:top_k]

        return [
            {
                "evidence": self.evidence_texts[i],
                "retrieval_score": float(similarities[i]),
                "embedding": self.evidence_embeddings[i],
            }
            for i in top_indices
        ]

    def predict(self, claim):
        claim_emb = self._encode([claim])[0]

        candidates = self.retrieve_evidence(claim_emb)
        candidate_texts = [c["evidence"] for c in candidates]
        candidate_scores = np.array([c["retrieval_score"] for c in candidates])
        candidate_embeddings = np.array([c["embedding"] for c in candidates])

        nli_probs = self._nli_features(candidate_texts, [claim] * len(candidate_texts))
        claim_emb_repeated = np.tile(claim_emb, (len(candidate_texts), 1))

        x = self._combine_features(nli_probs, claim_emb_repeated, candidate_embeddings)
        per_candidate_probs = self.model.predict_proba(x)
        classes = self.classes_

        # Weighted aggregate verdict across all retrieved candidates,
        # weighted by topical relevance -- a barely-related passage
        # shouldn't get an equal vote to a closely matching one.
        weights = np.clip(candidate_scores, a_min=0, a_max=None)
        if weights.sum() == 0:
            weights = np.ones_like(weights)
        weights = weights / weights.sum()

        combined_probs = (per_candidate_probs * weights[:, None]).sum(axis=0)

        best_index = np.argmax(combined_probs)
        predicted_label = classes[best_index]
        confidence = combined_probs[best_index]

        probability_dict = {}
        for label, prob in zip(classes, combined_probs):
            probability_dict[str(label)] = round(float(prob), 4)

        # Per-document ranked breakdown, in retrieval order (most
        # relevant first), each with its own individually predicted
        # stance -- this is what's shown as the source list.
        ranked_evidence = []
        for i in range(len(candidate_texts)):
            stance_idx = int(np.argmax(per_candidate_probs[i]))
            ranked_evidence.append({
                "evidence": candidate_texts[i],
                "retrieval_score": round(float(candidate_scores[i]), 4),
                "stance": str(classes[stance_idx]),
                "stance_confidence": round(float(per_candidate_probs[i][stance_idx]), 4),
            })

        # Domain relevance is judged against the single closest match,
        # since that's the strongest signal of whether this topic is
        # covered by the training corpus at all.
        domain_info = self._domain_relevance(claim_emb, candidate_embeddings[0])

        return {
            "label": predicted_label,
            "confidence": round(float(confidence), 4),
            "probabilities": probability_dict,
            "ranked_evidence": ranked_evidence,
            **domain_info,
        }