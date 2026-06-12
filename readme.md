# Arabic NLP System — End-to-End QA and RAG Pipeline

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-From%20Scratch-EE4C2C?logo=pytorch&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C?logo=langchain&logoColor=white)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-009688)
![Streamlit](https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Arabic NLP](https://img.shields.io/badge/Language-Arabic%20NLP-green)

A full-lifecycle Arabic NLP system built from raw, noisy web-scraped data through to a production-ready Retrieval-Augmented Generation (RAG) chatbot. The project covers every stage of applied NLP: data engineering, custom neural modeling, and conversational AI — all on dialectal Arabic text.

---

## Skills Demonstrated

| Area | Technologies & Concepts |
|---|---|
| **Arabic NLP** | CAMeL Tools, dialectal normalization, MSA + Egyptian dialect, code-switching |
| **Deep Learning** | PyTorch, BiLSTM, Transformer (built from scratch), attention mechanisms, span extraction |
| **RAG & LLM** | LangChain LCEL, FAISS, semantic caching, OOD detection, multi-turn memory strategies |
| **Prompt Engineering** | System prompt comparison, hallucination testing, context window strategies |
| **Evaluation** | Exact Match, Token F1, ROUGE-L, context overlap, robustness slicing |
| **Software Engineering** | Streamlit UI, API fallback chains, retry logic, modular pipeline design |

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Milestone 1 — Data Engineering & Preprocessing](#milestone-1--data-engineering--preprocessing)
- [Milestone 2 — Neural QA Models from Scratch](#milestone-2--neural-qa-models-from-scratch)
- [Milestone 3 — RAG Chatbot System](#milestone-3--rag-chatbot-system)
- [Key Challenges & Solutions](#key-challenges--solutions)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [Setup](#setup)
- [Project Structure](#project-structure)

---

## Overview

This project simulates a real-world industrial NLP pipeline for Arabic text. Starting from 13 raw Arabic YouTube transcripts, the system progresses through three milestones:

1. **Data Engineering** — parsing, normalizing, and analyzing noisy dialectal Arabic text
2. **Neural Modeling** — designing and comparing two architectures (BiLSTM + Transformer) built entirely from scratch, with no pretrained weights
3. **RAG System** — a multi-turn conversational chatbot with semantic retrieval, semantic caching, out-of-domain detection, and a Streamlit UI

**Source data:** ElDa7ee7 Season 8 — Arabic YouTube transcripts featuring Modern Standard Arabic (MSA), Egyptian dialect, code-switching, and named entities.

---

## Dataset

| Property | Detail |
|---|---|
| Source | 13 Arabic YouTube transcripts (ElDa7ee7 Season 8) |
| QA Pairs | 3,900 extractive pairs (300 per video) |
| Languages | MSA + Egyptian dialect + Arabic–English code-switching |
| Schema | `video_id, video_title, question_id, question, answer, difficulty` |
| Answer type | Extractive spans — every answer is a verbatim substring of its transcript |

**Linguistic challenges in the corpus:**
- Dialectal variation (MSA ↔ Egyptian colloquial)
- Inconsistent punctuation and sentence segmentation
- Orthographic inconsistencies (Alef/Hamza variants, Teh Marbuta)
- Diacritics and Tatweel characters
- Foreign named entities and transliterations
- Long narrative passages with embedded dialogue and topic shifts

---

## Milestone 1 — Data Engineering & Preprocessing

**Goal:** Convert raw, noisy transcripts into clean, model-ready artifacts while preserving semantic content.

### Transcript Parsing Pipeline

```
Raw .txt transcript
  → Regex timestamp parsing           (segment boundaries extracted)
  → Continuation line merging         (fragments joined)
  → Structured DataFrame              (video_id, timestamp, text)
  → Title normalization               (resolves QA ↔ transcript name mismatch)
```

### Arabic Normalization Pipeline

```
Raw Arabic text
  → normalize_unicode()               (Unicode normalization — CAMeL Tools)
  → normalize_alef_ar()               (أ / إ / آ → ا)
  → normalize_teh_marbuta_ar()        (ة → ه)
  → dediac_ar()                       (diacritic removal)
  → remove_tatweel()                  (ـ stripped)
  → simple_word_tokenize()            (CAMeL Tools tokenizer)
  → punctuation removal               (Arabic + Latin)
  → frequency-based vocabulary        (word → id, OOV → <UNK>)
```

**Why CAMeL Tools over plain whitespace tokenization?** CAMeL `simple_word_tokenize` separates punctuation from tokens and handles Arabic word boundaries, reducing vocabulary size from 1,524 → 1,441 tokens (−5.4%) on the training set — yielding cleaner, more consistent forms for downstream training.

### Key Analytical Findings

| Insight | Finding |
|---|---|
| Difficulty labels | Reflect semantic complexity, not answer length — easy and medium answers have nearly identical token lengths |
| OOV tokens | Most apparent OOVs are tokenization artifacts (punctuation-attached), not true semantic gaps |
| Dialect profile | Clear Egyptian colloquial bias — MSA-only assumptions will degrade downstream performance |
| QA alignment | Large majority of answers appear verbatim in transcripts; misalignment is caused by formatting noise, not labeling errors |
| Noise type | Systematic and rule-removable — high-leverage preprocessing with no semantic loss |

### Deliverables
- `app.ipynb` — full preprocessing and EDA notebook
- `dataset_ready.jsonl` — cleaned, model-ready export
- Vocabulary analysis, tokenization comparison, dialect profiling, and noise diagnostics

---

## Milestone 2 — Neural QA Models from Scratch

**Goal:** Design, train, and compare two neural architectures for Arabic extractive QA — with no pretrained weights of any kind.

**Task:** Span extraction — given `[Question <SEP> Context]` as input, predict `start` and `end` token positions of the answer.

### Data Split

| Split | Total Examples | Span-aligned |
|---|---|---|
| Train (70%) | 117 | 64 |
| Validation (30%) | 51 | 24 |
| Test | 72 | 36 |

---

### Model A — BiLSTM with Additive Attention

```
Embedding(1874, 128, padding_idx=0)           ← trained from scratch
  → Bi-LSTM(input=128, hidden=128, layers=2, dropout=0.3)
  → Dropout(0.3)
  → Additive Attention: Linear(256 → 1) over all token hidden states
  → Softmax over non-PAD tokens → weighted context vector [B, 256]
  → Concatenate [token_repr ‖ context_vector] → [B, L, 512]
  → Linear(512 → 1)   [start logits]
  → Linear(512 → 1)   [end logits]
```

**Parameters: 900,611**

| Design Choice | Rationale |
|---|---|
| Bidirectional LSTM | Each token sees both left and right context — critical for locating answer spans inside long passages |
| 2 recurrent layers | Adds representational depth without overfitting on the small dataset |
| Dropout 0.3 | Regularizes both between-layer LSTM outputs and the span prediction heads |
| Additive attention head | A global context vector conditions every boundary decision on the full sequence summary, not just the local hidden state |

---

### Model B — Transformer Encoder (Hand-Built)

```
Embedding(1874, 128, padding_idx=0)           ← trained from scratch
  → Positional Encoding (sinusoidal, hand-coded Vaswani et al. 2017)
  → TransformerEncoder(
        d_model=128, nhead=4, dim_feedforward=256,
        dropout=0.1, norm_first=True    ← Pre-LN variant
        num_layers=2
    )
  → Dropout(0.1)
  → Linear(128 → 1)   [start logits]
  → Linear(128 → 1)   [end logits]
```

**Parameters: 505,090 — No HuggingFace, no BERT, no pretrained weights. Every component built from PyTorch primitives.**

| Component | Implementation |
|---|---|
| Token embeddings | `nn.Embedding` — random init, learned end-to-end |
| Positional encoding | Hand-coded sinusoidal formula — zero learned parameters |
| Multi-head self-attention | `nn.TransformerEncoderLayer` — PyTorch primitive |
| Feed-forward sub-layer | 2-layer MLP inside `TransformerEncoderLayer` |
| Span heads | Two `nn.Linear(128, 1)` — one for start, one for end |

| Design Choice | Rationale |
|---|---|
| Pre-LN (`norm_first=True`) | Layer Norm applied before each sub-layer — trains more stably without learning-rate warmup on only 64 examples |
| Sinusoidal positional encoding | Self-attention is permutation-invariant; position must be injected explicitly; sinusoidal encodings generalize to unseen lengths at zero parameter cost |
| 4 attention heads | Multiple heads capture different syntactic and semantic relationships simultaneously (32 dims/head) |
| Padding mask | PAD tokens excluded from attention via `src_key_padding_mask` — prevents uninformative positions from polluting attention scores |

---

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 1 × 10⁻³ |
| Batch size | 16 |
| Epochs | 12 |
| Gradient clipping | max-norm 1.0 |
| Loss | CrossEntropy(start) + CrossEntropy(end) |
| MAX_LEN | 128 tokens |

### Training Curves

![Training Curves](images/eval_B1_training_curves_full.png)

*Left: training loss — Transformer converges faster and reaches a lower final loss. Center: validation Exact Match — BiLSTM achieves occasional spikes while the Transformer stays near zero on validation EM despite better test EM, suggesting memorization of training patterns. Right: validation Token F1 — BiLSTM peaks higher (~0.40) while both models show noisy curves consistent with a 24-example validation set.*

### Evaluation Plots

| Precision & Recall | F1 Distribution | Generalization Gap |
|---|---|---|
| ![Precision Recall](images/eval_A1_precision_recall.png) | ![F1 Distribution](images/eval_A2_f1_distribution.png) | ![Generalization Gap](images/eval_B2_generalization_gap.png) |

| Context Length Robustness | Attention Heatmap |
|---|---|
| ![Context Length](images/eval_C1_context_length.png) | ![Attention Heatmap](images/eval_D1_attention_heatmap.png) |

### Evaluation Metrics

- **Exact Match (EM)** — strict binary: 1 only if the predicted span is identical to the gold answer
- **Token-level F1** — harmonic mean of token precision and recall; primary metric on this small dataset
- **F1 Distribution** — per-sample violin plots to measure consistency, not just mean performance
- **Convergence speed** — epoch of best validation F1 (learning efficiency independent of final score)
- **Robustness slices** — EM and F1 broken down by context length, answer length, and OOV ratio
- **Attention heatmaps** — Transformer self-attention weights (last layer, head 0) for interpretability analysis

---

## Milestone 3 — RAG Chatbot System

**Goal:** A multi-turn Arabic conversational chatbot that answers questions strictly from retrieved transcript context, with semantic caching, out-of-domain detection, and a Streamlit interface. No model training is performed in this milestone.

### Streamlit Interface

> Run `streamlit run streamlit_app.py` to launch. The interface supports multi-turn Arabic and English queries, displays retrieved context chunks with source attribution, shows memory strategy selection, and logs cache hit/miss events in real time.

### System Architecture

```
User Query (Arabic or English)
        │
        ▼
┌─────────────────────┐
│   OOD Gate          │  ← cosine similarity vs FAISS index
│   threshold = 0.25  │    reject if score < 0.25
└─────────────────────┘
        │
   in-domain?
   ┌────┴────┐
  YES        NO ──► Rejection message (in user's language)
   │
   ▼
┌─────────────────────┐
│   Semantic Cache    │  ← cosine similarity vs cached Q embeddings
│   threshold = 0.85  │    return cached answer if hit
└─────────────────────┘
        │
   cache hit?
   ┌────┴────┐
  YES        NO
   │          │
   │          ▼
   │  ┌─────────────────────┐
   │  │   FAISS Retriever   │  ← top-k=4 cosine search
   │  └─────────────────────┘
   │          │
   │          ▼
   │  ┌─────────────────────┐
   │  │   Memory Strategy   │  ← buffer / window / truncate / summary
   │  └─────────────────────┘
   │          │
   │          ▼
   │  ┌─────────────────────┐
   │  │   Prompt + LLM      │  ← primary: openai/gpt-oss-120b
   │  │   (with fallback)   │    fallback: llama-3.1-8b-instant
   │  └─────────────────────┘
   └──────────┤
              ▼
           Answer
```

### Embedding & Vector Store

| Component | Choice | Reason |
|---|---|---|
| Embedding model | `Qwen/Qwen3-Embedding-0.6B` | Multilingual, Arabic-aware, 1024-dim, zero API cost |
| Vector store | FAISS (flat cosine) | Fast local search; reused for both retrieval and OOD detection |
| Chunks indexed | 248 across 3 episodes | Sliding window: 10 rows/chunk, 2-row overlap |

### Chunking Strategy

```
Transcript rows (timestamped segments)
  → chunk_size = 10 rows     (enough context for a complete thought)
  → overlap    = 2 rows      (prevents answer spans from being cut at boundaries)
  → stride     = 8 rows
  → metadata:                video_id, video_title, start_ts, end_ts
```

### Multi-turn Memory Strategies

All four strategies implemented and selectable at runtime:

| Strategy | Behavior | Best Use Case |
|---|---|---|
| `buffer` | Full conversation history | Short sessions |
| `window` | Last N turns only | Fixed-budget sessions |
| `truncate` | Hard token truncation | Predictable token cost |
| `summary` | Compress old turns, keep recent verbatim | **Production** — handles long sessions while preserving key facts |

### Semantic Cache

Previously answered questions are stored alongside their query embeddings. On each new query, cosine similarity is computed against the cache. If the top score exceeds the threshold (0.85), the cached answer is returned without invoking the LLM.

Reported metrics: **cache hit rate**, **saved model calls**, **threshold sensitivity analysis**.

### Prompt Engineering Experiments

Three prompt variants compared on in-domain QA using `llama-3.1-8b-instant`:

| Prompt | Avg Token F1 | Context Overlap | Latency (ms) | Hallucination Rate |
|---|---|---|---|---|
| `system_ar` (Arabic instructions) | 0.066 | **0.214** | **8,763** | 0% |
| `system_en` (English instructions) | **0.122** | 0.174 | 12,724 | 0% |
| `minimal` (no grounding) | 0.020 | 0.095 | 23,966 | 0% |

### Retrieval Depth Experiments

| k (chunks) | Context Words | Token F1 | Context Overlap | Latency (ms) |
|---|---|---|---|---|
| 2 | 151 | 0.069 | 0.139 | 9,909 |
| **4** | **289** | 0.065 | **0.197** | **11,994** |
| 6 | 439 | **0.087** | 0.207 | 17,269 |

k=4 selected as the best trade-off between quality and latency.

### Out-of-Domain Detection

```python
def is_out_of_domain(query, threshold=0.25):
    score = vector_store.similarity_search_with_relevance_scores(query, k=1)[0][1]
    return score < threshold
```

Memory-reference queries ("what did you just say?") bypass the OOD gate via a keyword pattern list so the chain can answer from conversation history.

### Robustness & Error Handling

- Exponential backoff retry on API failures
- Fallback model chain: `openai/gpt-oss-120b` → `llama-3.1-8b-instant`
- System never crashes — all error paths return graceful messages in the user's language

---

## Key Challenges & Solutions

| Challenge | Solution | Impact |
|---|---|---|
| Egyptian dialect OOV inflation | CAMeL Tools normalization (Alef, Teh Marbuta, diacritics) | Vocabulary reduced by 5.4%; cleaner embeddings |
| Tiny training set (64 span-aligned examples) | Pre-LN Transformer with dropout; gradient clipping; span-alignment filtering | Transformer achieves 0.74 Token F1 despite limited data |
| Self-attention ignores token order | Hand-coded sinusoidal positional encoding (zero extra parameters) | Sequence order preserved without adding learned params |
| BiLSTM span boundaries imprecise | Additive attention global context vector concatenated with local hidden states | Higher recall (0.742) but lower precision — model covers gold tokens but slightly over-extends boundaries |
| Unbounded multi-turn context growth | 4 memory strategies (buffer / window / truncate / summary) | Session length controlled; `summary` strategy recommended for production |
| Out-of-domain queries reaching the LLM | Cosine OOD gate (threshold=0.25) over FAISS index before retrieval | 0% hallucination on trap questions across all tested prompt variants |
| Repeated identical queries wasting API calls | Semantic cache (cosine threshold=0.85) storing query embeddings + answers | Measurable reduction in model calls; cache hit rate tracked and reported |
| API failures crashing the chatbot | Retry with exponential backoff + fallback model chain | Zero crashes in all tested sessions |

---

## Results

### Model Comparison (Milestone 2)

| Metric | BiLSTM | Transformer |
|---|---|---|
| Parameters | 900,611 | **505,090** |
| Test Exact Match | 0.2778 | **0.5833** |
| Test Token F1 | **0.7247** | 0.7115 |
| Token Precision | 0.7816 | **0.7906** |
| Token Recall | **0.7423** | 0.6981 |
| Best Validation F1 | **0.4109** | 0.2937 |
| Final Training Loss | 2.0185 | **0.5053** |
| Convergence (best val epoch) | 11 | **7** |

**Key findings:**

- The Transformer achieves **2× better Exact Match** (0.5833 vs 0.2778) with **44% fewer parameters** — it predicts more precise, complete spans
- The BiLSTM achieves slightly higher Token F1 (0.7247 vs 0.7115) and higher recall (0.7423 vs 0.6981) — it covers gold tokens more broadly but sometimes over-extends the span boundary
- The Transformer has marginally higher precision (0.7906 vs 0.7816) — its predicted spans are cleaner when correct
- The BiLSTM's F1 distribution has a higher median (~0.80) and more mass at the top; the Transformer is more bimodal — either very right or very wrong
- On short-to-medium contexts (6–15 tokens) the Transformer dominates on EM; on longer contexts (16–31 tokens) BiLSTM maintains higher Token F1, consistent with recurrent inductive bias helping on longer sequences
- Both models show large generalization gaps — training loss drops steeply while validation proxy stays flat — expected given only 64 training examples

### Sample Predictions (Test Set)

| Gold Answer | BiLSTM | Transformer |
|---|---|---|
| يوليو 2011 | في يوليو 2011 شايفين ❌ | يوليو ❌ |
| في هنجر للطائرات في ولايه تكساس | في ولايه تكساس ❌ | في `<UNK> <UNK>` في ولايه تكساس ✓ |
| من المصنع لقاعده موجوده في فلوريدا | لقاعده موجوده في فلوريدا ❌ | موجوده في فلوريدا ❌ |
| اللي يكسب هو اللي يقدر يتسلل من غير ما حد يشوفه | من غير ما حد يشوفه ❌ | اللي يكسب هو اللي يقدر يتسلل من غير ما حد يشوفه ✓ |
| تحميل الجناح | اسمه تحميل الجناح دا ❌ | تحميل الجناح ✓ |

---

## Tech Stack

| Component | Technology |
|---|---|
| Arabic preprocessing | CAMeL Tools |
| Neural models | PyTorch (from scratch — no pretrained weights) |
| Embedding | Qwen/Qwen3-Embedding-0.6B (HuggingFace, local inference) |
| Vector store | FAISS |
| RAG orchestration | LangChain LCEL + RunnableWithMessageHistory |
| LLM serving | Groq API (ChatGroq) — free tier |
| Interface | Streamlit |
| Environment | Python 3.10, Conda |

---

## Setup

```bash
# Clone the repository
git clone https://github.com/quadrefolio/arabic-nlp-system
cd arabic-nlp-system

# Create and activate the conda environment
conda env create -f environment.yml
conda activate arabic-nlp

# Run the Streamlit RAG chatbot (Milestone 3)
streamlit run streamlit_app.py
```

**Required environment variable:**
```bash
GROQ_API_KEY=your_groq_api_key_here   # Free at console.groq.com
```

To explore the neural model notebooks (Milestone 2):
```bash
jupyter notebook m2/m2.ipynb
```

---

## Project Structure

```
arabic-nlp-system/
├── app.ipynb                    # Milestone 1 — data engineering & EDA
├── Cleaned Dataset/             # Preprocessed and normalized artifacts
├── m2/
│   ├── m2.ipynb                 # Milestone 2 — BiLSTM + Transformer training
│   ├── *_qa_dataset.json        # Per-topic QA training sets
│   └── *_test_set.json          # Per-topic QA test sets
├── streamlit_app.py             # Milestone 3 — RAG chatbot Streamlit app
├── m3.ipynb                     # Milestone 3 — RAG experiments notebook
├── report.md                    # Milestone 2 technical report
├── milestone3_report.md         # Milestone 3 technical report
├── images/                      # Evaluation plots and attention heatmaps
│   ├── eval_A1_precision_recall.png
│   ├── eval_A2_f1_distribution.png
│   ├── eval_B1_training_curves_full.png
│   ├── eval_B2_generalization_gap.png
│   ├── eval_C1_context_length.png
│   └── eval_D1_attention_heatmap.png
├── environment.yml              # Conda environment
└── README.md
```
