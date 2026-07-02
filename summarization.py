from transformers import pipeline


class EvidenceSummarizer:
    """
    Local summarizer using facebook/bart-large-cnn via HuggingFace Transformers.
    Runs entirely on your machine -- no API or internet connection needed after
    the first-time model download (~1.6 GB).
    """

    def __init__(self):
        print("Loading summarization model... (first run downloads ~1.6 GB)")
        self.summarizer = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            device=-1          # -1 = CPU; change to 0 if you have a GPU
        )
        print("Summarization model loaded.")

    def _run(self, text: str, min_length: int, max_length: int) -> str:
        # BART can handle ~1024 tokens; truncate by characters to be safe
        text = text[:3000]
        result = self.summarizer(
            text,
            min_length=min_length,
            max_length=max_length,
            do_sample=False,
            truncation=True
        )
        return result[0]["summary_text"].strip()

    def summarize_evidence(self, claim: str, evidence_list: list) -> str:
        """Summarize multiple evidence passages in relation to a claim."""
        combined = " ".join(evidence_list)
        input_text = f"Claim: {claim} Evidence: {combined}"
        return self._run(input_text, min_length=60, max_length=180)

    def summarize_single(self, claim: str, evidence: str) -> str:
        """Summarize a single evidence passage in relation to a claim."""
        input_text = f"Claim: {claim} Evidence: {evidence}"
        return self._run(input_text, min_length=30, max_length=100)