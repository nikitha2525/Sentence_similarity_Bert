# 🔍 Day 60 — BERT Sentence Similarity: Semantic Meaning Beyond Words

<div align="center">

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/🤗%20Hugging%20Face-Transformers-FFD21E?style=flat-square)
![BERT](https://img.shields.io/badge/BERT-Embeddings-4285F4?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Cosine%20Similarity-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Challenge](https://img.shields.io/badge/100%20Days%20AI%2FML-Day%2060%20🎉-blueviolet?style=flat-square)

**Two sentences don't have to share the same words to share the same meaning. BERT understands context — making semantic similarity far more powerful than keyword matching.**

</div>

---

## 🎉 Milestone — 60 Days of Continuous Learning

> Day 60 marks another milestone in the 100 Days AI/ML Engineer Challenge.
> From K-Means clustering on Day 1 to Transformer-based semantic understanding today — the journey keeps building.

---

## 📌 Overview

Keyword matching fails when two sentences mean the same thing but use different words. `"AI is revolutionizing healthcare"` and `"Artificial Intelligence is transforming the medical industry"` share zero exact words (ignoring stopwords) yet express identical ideas.

**BERT solves this** by converting each sentence into a dense contextual embedding — a vector that encodes *meaning*, not just vocabulary. Comparing these vectors with cosine similarity gives a score that measures semantic closeness, not word overlap.

> **Hard truth learned today:** Two sentences don't have to share the same words to share the same meaning. Modern NLP models like BERT understand context, making semantic similarity far more powerful than simple keyword matching.

---

## 🧠 Why BERT Embeddings Capture Meaning

```
Traditional approach (TF-IDF / Bag of Words):
  S1: "AI is transforming healthcare"
  S2: "Artificial intelligence revolutionizing medical"

  Shared words: 0 (after stopwords)
  Similarity score: ~0.00  ← WRONG

BERT contextual embedding approach:
  S1 → [0.42, -0.18,  0.73, ..., 0.31]  ← 768-dim vector
  S2 → [0.44, -0.17,  0.71, ..., 0.29]  ← 768-dim vector

  Cosine similarity: 0.91  ← CORRECT ✅
  (vectors point in nearly the same direction in 768D space)
```

**Why BERT vectors carry semantic meaning:**

During pretraining on 3.3 billion words, BERT learned that `"AI"` and `"Artificial Intelligence"` appear in similar contexts, that `"transforming"` and `"revolutionizing"` are used interchangeably, and that `"healthcare"` and `"medical industry"` co-occur with the same surrounding vocabulary. This statistical knowledge is encoded into the embedding weights.

---

## 📐 Cosine Similarity — The Metric

$$\text{cosine\_similarity}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \cdot \|\mathbf{v}\|}$$

- Output range: $[-1,\ 1]$
- Measures the **angle** between two vectors, not their magnitude
- Two identical sentences → score = **1.0**
- Completely unrelated sentences → score ≈ **0.0**
- Opposite meanings → score → **-1.0** (rare in practice)

```
High similarity:           Low similarity:
   u ↗                        u ↗
   v ↗  angle ≈ 5°            v →  angle ≈ 80°
   score ≈ 0.99               score ≈ 0.17
```

**Similarity scale for this project:**

| Score Range | Interpretation |
|---|---|
| 0.90 – 1.00 | Near-identical meaning |
| 0.75 – 0.90 | Same topic, slightly different framing |
| 0.50 – 0.75 | Related topic, different focus |
| 0.25 – 0.50 | Loosely related |
| 0.00 – 0.25 | Different topics |
| < 0.00 | Opposing meanings |

---

## 🏗️ Pipeline Architecture

```
Sentence 1                          Sentence 2
"AI is revolutionizing healthcare"  "ML models learn from data"
         │                                    │
         ▼                                    ▼
┌─────────────────────┐            ┌─────────────────────┐
│  BERT Tokenizer     │            │  BERT Tokenizer     │
│  [CLS] ai is        │            │  [CLS] ml models    │
│  revolutionizing    │            │  learn from         │
│  healthcare [SEP]   │            │  data [SEP]         │
└────────┬────────────┘            └────────┬────────────┘
         │                                  │
         ▼                                  ▼
┌──────────────────────────────────────────────────────┐
│              BERT-base (shared weights)              │
│         12 Transformer Encoder layers                │
│         768-dimensional hidden states                │
└─────────────────┬─────────────────┬─────────────────┘
                  │                 │
         ┌────────┘                 └────────┐
         ▼                                   ▼
  [CLS] token                          [CLS] token
  hidden state                         hidden state
  (768-dim)                            (768-dim)
  → sentence embedding u               → sentence embedding v
         │                                   │
         └────────────┬──────────────────────┘
                      │
                      ▼
            Cosine Similarity
               score ∈ [-1, 1]
                      │
                      ▼
           Similarity interpretation
```

---

## 🔬 What I Implemented

### 1. Core Sentence Similarity Function

```python
import torch
import numpy as np
from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity

# ─── Load BERT ───────────────────────────────────────────────────────────────────
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model     = BertModel.from_pretrained('bert-base-uncased')
model.eval()

def get_sentence_embedding(sentence: str) -> np.ndarray:
    """
    Convert a sentence to a 768-dimensional BERT embedding
    using the [CLS] token hidden state.
    """
    # Tokenize
    inputs = tokenizer(
        sentence,
        return_tensors    = 'pt',
        padding           = True,
        truncation        = True,
        max_length        = 128
    )

    # Forward pass — no gradient needed at inference
    with torch.no_grad():
        outputs = model(**inputs)

    # Extract [CLS] token embedding (position 0)
    # Shape: (1, seq_len, 768) → take index 0 → (1, 768)
    cls_embedding = outputs.last_hidden_state[:, 0, :]

    return cls_embedding.numpy()


def compute_similarity(sentence1: str, sentence2: str) -> dict:
    """Compare two sentences and return score + interpretation."""

    emb1 = get_sentence_embedding(sentence1)
    emb2 = get_sentence_embedding(sentence2)

    score = cosine_similarity(emb1, emb2)[0][0]

    if score >= 0.90:
        label = "🟢 Near-identical meaning"
    elif score >= 0.75:
        label = "🟡 Same topic, different framing"
    elif score >= 0.50:
        label = "🟠 Related but different focus"
    elif score >= 0.25:
        label = "🔴 Loosely related"
    else:
        label = "⚫ Unrelated / opposite"

    return {
        "sentence1"     : sentence1,
        "sentence2"     : sentence2,
        "score"         : round(float(score), 4),
        "interpretation": label
    }
```

### 2. Mean Pooling (Alternative to CLS Token)

```python
def mean_pool_embedding(sentence: str) -> np.ndarray:
    """
    Mean pooling: average ALL token embeddings instead of using [CLS].
    Often produces better sentence representations for similarity tasks.
    """
    inputs = tokenizer(
        sentence,
        return_tensors = 'pt',
        padding        = True,
        truncation     = True,
        max_length     = 128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    # outputs.last_hidden_state: (1, seq_len, 768)
    # attention_mask: (1, seq_len) — 1 for real tokens, 0 for padding
    token_embeddings = outputs.last_hidden_state
    attention_mask   = inputs['attention_mask']

    # Expand mask to match embedding dims
    mask_expanded = attention_mask.unsqueeze(-1).expand(
        token_embeddings.size()
    ).float()

    # Zero out padding tokens, then average over real tokens
    sum_embeddings   = torch.sum(token_embeddings * mask_expanded, dim=1)
    sum_mask         = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    mean_embeddings  = (sum_embeddings / sum_mask).numpy()

    return mean_embeddings
```

### 3. Batch Analysis on Multiple Sentence Pairs

```python
# ─── Test pairs ──────────────────────────────────────────────────────────────────
sentence_pairs = [
    # High similarity (paraphrases)
    (
        "Artificial Intelligence is transforming healthcare.",
        "AI is revolutionizing the healthcare industry."
    ),
    (
        "The stock market fell sharply today.",
        "Share prices dropped significantly this morning."
    ),
    # Medium similarity (related topic)
    (
        "Deep learning requires large amounts of training data.",
        "Neural networks improve with more examples."
    ),
    # Low similarity (different topics)
    (
        "Python is a popular programming language.",
        "The Eiffel Tower is located in Paris."
    ),
    # Near-identical (same sentence, different phrasing)
    (
        "She quickly ran to catch the bus.",
        "She hurried to board the bus in time."
    )
]

print(f"{'Sentence 1':<45} {'Sentence 2':<45} {'Score':>6}  Interpretation")
print("─" * 130)

for s1, s2 in sentence_pairs:
    result = compute_similarity(s1, s2)
    print(f"{s1[:43]:<45} {s2[:43]:<45} {result['score']:>6.4f}  {result['interpretation']}")
```

**Expected output:**

```
Sentence 1                                    Sentence 2                                     Score  Interpretation
──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
Artificial Intelligence is transforming he... AI is revolutionizing the healthcare indus...  0.9134  🟢 Near-identical meaning
The stock market fell sharply today.          Share prices dropped significantly this mor...  0.8821  🟡 Same topic, different framing
Deep learning requires large amounts of tr... Neural networks improve with more examples.   0.7203  🟡 Same topic, different framing
Python is a popular programming language.     The Eiffel Tower is located in Paris.         0.2841  🔴 Loosely related
She quickly ran to catch the bus.             She hurried to board the bus in time.          0.9412  🟢 Near-identical meaning
```

### 4. Interactive Similarity Checker

```python
# ─── CLI interface ────────────────────────────────────────────────────────────────
def run_similarity_checker():
    print("\n🔍 BERT Sentence Similarity Checker")
    print("=" * 50)
    print("Enter two sentences to compare their semantic meaning.")
    print("Type 'quit' to exit.\n")

    while True:
        s1 = input("Sentence 1: ").strip()
        if s1.lower() == 'quit':
            break

        s2 = input("Sentence 2: ").strip()
        if s2.lower() == 'quit':
            break

        result = compute_similarity(s1, s2)
        print(f"\n  Similarity Score : {result['score']:.4f}")
        print(f"  Interpretation   : {result['interpretation']}\n")
        print("─" * 50)

if __name__ == '__main__':
    run_similarity_checker()
```

---

## 🔑 CLS Token vs Mean Pooling

| Method | How it works | Best for |
|---|---|---|
| **[CLS] token** | Uses only the first token's hidden state | Quick baseline; BERT was trained with [CLS] for classification |
| **Mean pooling** | Averages all non-padding token embeddings | Generally better for semantic similarity |
| **Max pooling** | Takes max value per dimension across tokens | Captures strongest feature activations |
| **Sentence-BERT** | Fine-tuned specifically for similarity tasks | Best accuracy for production similarity systems |

> For production-grade sentence similarity, consider `sentence-transformers` library with `all-MiniLM-L6-v2` or `all-mpnet-base-v2` — models fine-tuned specifically on sentence pair tasks using contrastive learning.

---

## 🌐 Real-World Applications

| Application | How sentence similarity is used |
|---|---|
| **Semantic search** | Match user query to most similar document in a knowledge base |
| **Duplicate question detection** | Stack Overflow, Quora — find already-answered questions |
| **Chatbot intent matching** | Map user message to the closest predefined intent |
| **Plagiarism detection** | Detect paraphrased content without exact word matches |
| **Recommendation systems** | Find articles/products similar to what a user is reading |
| **FAQ matching** | Route customer queries to the right answer |

---

## 💡 Key Learnings

- **BERT captures semantic meaning, not surface-level word matches** — "transforming" and "revolutionizing" map to similar vectors because they appear in similar contexts across training data
- **Sentences with different wording can score > 0.90** — the embedding space encodes *what is said*, not *how it is said*
- **Contextual embeddings outperform TF-IDF drastically** for paraphrase detection and semantic search
- **[CLS] token provides a sentence-level representation** — BERT was designed so this special token aggregates full sequence meaning during pretraining
- **Mean pooling often improves on [CLS]** — averaging across all tokens captures more complete sentence information

---

## ⚠️ Limitations

| Limitation | Detail |
|---|---|
| `bert-base` not optimized for similarity | General-purpose model; `sentence-transformers` purpose-built for this task |
| Max 512 tokens | Long documents need chunking or hierarchical pooling |
| Language-specific | `bert-base-uncased` is English-only |
| No negation handling | "It is raining" and "It is NOT raining" may score high similarity |
| Slow on CPU | Each pair requires two full BERT forward passes (~440M param model) |

---

## 🗂️ Project Structure

```
day-60-bert-similarity/
├── similarity.py                # Core embedding + cosine similarity
├── batch_analysis.py            # Multiple pair comparison
├── interactive.py               # CLI sentence similarity checker
├── mean_pooling.py              # Mean pool vs CLS comparison
├── outputs/
│   ├── similarity_results.txt
│   └── embedding_visualization.png
└── README.md
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/your-username/day-60-bert-similarity
cd day-60-bert-similarity
pip install -r requirements.txt

# Run batch analysis
python batch_analysis.py

# Interactive checker
python interactive.py
```

**Requirements:**
```
transformers>=4.30
torch
numpy
scikit-learn
```

---

## 🔗 Part of the 100 Days AI/ML Engineer Challenge

> Day 60 of 100 — 🎉 60 Days Strong | BERT Semantic Sentence Similarity

| ← Previous | Current | Next → |
|---|---|---|
| [Day 59 — BERT MLM](#) | **Day 60 — Sentence Similarity** | [Day 61](#) |


---

<div align="center">

### 🎯 60 Days · 60 Projects · 0 Shortcuts

<sub>Built with curiosity · Part of #100DaysOfAIML · #BERT #SentenceSimilarity #SemanticSearch #Transformers #NLP #HuggingFace</sub>

</div>
