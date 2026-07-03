# Veritas COVID-19 Evidence Review

A claim-verification tool for COVID-19 related statements. You give it a
statement, and it pulls relevant evidence passages from the HealthVer
dataset, checks each one for whether it supports, contradicts, or has
nothing to do with the statement, then returns a combined verdict, a
summary, and the sources it used.

## How it works

**1. Retrieval (bi-encoder)**

The statement gets embedded with `sentence-transformers/all-mpnet-base-v2`
and compared against a corpus of evidence passages built from the training
data. The top 8 most similar passages are pulled.

**2. Stance detection (frozen NLI cross-encoder)**

Each retrieved (evidence, claim) pair goes through
`cross-encoder/nli-deberta-v3-xsmall`, with the evidence as the premise and
the claim as the hypothesis. This order matters. Entailment isn't symmetric,
so evidence-then-claim and claim-then-evidence can give different answers,
and evidence-then-claim is the one that actually answers "does this
evidence support this claim."

**3. Feature combination**

For each pair, the NLI model's probability output gets combined with:
- Cosine similarity between the claim and evidence embeddings
- The absolute difference between the two embeddings
- The elementwise product of the two embeddings

**4. Classification (balanced logistic regression)**

A `LogisticRegression` classifier (`class_weight="balanced"`, tuned with
`GridSearchCV` over regularization strength) is trained on those combined
features to predict SUPPORTED / REFUTED / NEUTRAL.

**5. Aggregation**

At prediction time all 8 retrieved candidates get classified individually,
then combined into one verdict through a similarity-weighted average, so
closer matches count for more.

**6. Domain relevance check**

A centroid-based check flags statements or evidence that fall well outside
what the training data covers (non-COVID statements, for example), so the
tool doesn't hand back a confident-sounding verdict on something it has no
real basis to judge.

**7. Gibberish detection**

Input gets checked against an English word list (NLTK) before it reaches
the models, catching nonsense or too-short input early.

**8. Evidence summarization**

The retrieved passages are summarized in relation to the claim using
`facebook/bart-large-cnn`, giving a plain-language explanation alongside
the verdict.

## Why this architecture, and not end-to-end fine-tuning

An earlier version of this project fine-tuned the NLI cross-encoder's
weights directly on HealthVer instead of using it frozen. That version
pushed raw accuracy up slightly (67.47% to 68.77%) but REFUTED recall
dropped hard (65.09% to 44.58%), because the fine-tuning loop had no
class-imbalance correction, unlike the `class_weight="balanced"` setting
used here. Catching false claims is the part of this tool that matters
most, so the frozen approach below is what's actually deployed.

## Evaluation results

Evaluated on `data/healthver_test.csv` (1,694 rows), model trained on
train + dev combined (11,609 rows):

| Metric | Score |
|---|---|
| Accuracy | 67.47% |
| Macro F1 | 0.6713 |

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| NEUTRAL | 0.7161 | 0.7483 | 0.7319 | 600 |
| REFUTED | 0.6188 | 0.6509 | 0.6345 | 424 |
| SUPPORTED | 0.6731 | 0.6239 | 0.6476 | 670 |

Confusion matrix (rows are actual, columns are predicted):

|  | NEUTRAL | REFUTED | SUPPORTED |
|---|---|---|---|
| **NEUTRAL** | 449 | 49 | 102 |
| **REFUTED** | 47 | 276 | 101 |
| **SUPPORTED** | 131 | 121 | 418 |

Run `python evaluate.py` to reproduce this. It trains on train+dev and
evaluates on the held-out test set, printing the full report.

## Project structure

```
project/
├── app.py              # Streamlit UI
├── classification.py   # Retrieval + NLI + classification pipeline
├── preprocessing.py     # Dataset loading, label normalization, gibberish detection
├── summarization.py    # Evidence summarization (BART)
├── evaluate.py          # Standalone accuracy/F1 evaluation script
├── requirements.txt
├── data/
│   ├── healthver_train.csv
│   ├── healthver_dev.csv
│   └── healthver_test.csv
└── trained_model/       # Generated on first run, holds the saved classifier state
```

## Setup

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the app

```powershell
streamlit run app.py
```

First run trains the classifier (around 25 to 30 minutes on CPU) and saves
it to `trained_model/`. Every run after that loads from disk in seconds.

## Running the evaluation

```powershell
python evaluate.py
```

Reuses the saved model in `trained_model/` if one already exists and was
trained on the same data (train+dev). Otherwise it trains and saves one
first.

## Known limitations

- Evidence passages are short, auto-extracted sentences from source
  articles. Some genuinely don't have enough context to pin down a clear
  stance, and that caps accuracy no matter what model you throw at it.
- The domain relevance check is a heuristic, not a guarantee. It can flag
  legitimate edge cases or miss subtly off-topic ones.
- This tool doesn't give medical advice and shouldn't replace guidance from
  a qualified healthcare professional or public health authority.
