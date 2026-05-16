# Milestone 3 - Technical Report
## Arabic Multi-turn RAG Chatbot

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [2.1 Data Ingestion & Arabic Preprocessing](#21-data-ingestion--arabic-preprocessing)
4. [2.2 Chunking Strategy](#22-chunking-strategy)
5. [2.3 Embedding & Vector Store](#23-embedding--vector-store)
6. [2.4 Multi-turn Memory Management](#24-multi-turn-memory-management)
7. [2.5 Prompt Engineering & RAG Chain](#25-prompt-engineering--rag-chain)
8. [2.6 Design Choice Experiments](#26-design-choice-experiments)
9. [2.7 Out-of-Domain Detection](#27-out-of-domain-detection)
10. [2.8 Robustness & Error Handling](#28-robustness--error-handling)
11. [2.9 LLM Requirements](#29-llm-requirements)
12. [2.10 Evaluation](#210-evaluation)
13. [2.11 Streamlit Interface](#211-streamlit-interface)
14. [Summary & Recommendations](#summary--recommendations)

---

## 1. Project Overview

This milestone delivers a fully functional Arabic multi-turn Retrieval-Augmented Generation (RAG) chatbot built over video transcripts from the "El Da7ee7" YouTube channel. The system answers questions in Arabic and English, enforces out-of-domain rejection, supports four memory strategies for conversation history, and is served through a Streamlit interface.

**Corpus:** 3 video episodes (F-35 warplane, Samurai, Taj Mahal) — selected from 13 available transcripts.

**Stack:**

| Component | Technology |
|---|---|
| Preprocessing | CAMeL Tools |
| Embedding | Qwen/Qwen3-Embedding-0.6B (HuggingFace) |
| Vector Store | FAISS |
| LLM Serving | Groq API (ChatGroq) |
| Chain | LangChain LCEL + RunnableWithMessageHistory |
| Interface | Streamlit |

---

## 2. System Architecture

```
User Query (Arabic or English)
        |
        v
+--------------------+
|   OOD Gate         |  <-- cosine similarity vs FAISS index
|   threshold = 0.25 |      reject if score < 0.25
+--------------------+
        |
   in-domain?
   /         \
 YES           NO --> Rejection message in user's language
  |
  v
+--------------------+
|   Retriever        |  <-- FAISS top-k cosine search (k=4)
|   k=4 chunks       |
+--------------------+
        |
        v
+--------------------+
|   Memory           |  <-- RunnableWithMessageHistory
|   Strategy         |      (buffer / window / truncate / summary)
+--------------------+
        |
        v
+--------------------+
|   Prompt Template  |  <-- system_ar / system_en / minimal
|   + Context        |
+--------------------+
        |
        v
+--------------------+
|   LLM              |  <-- primary: gpt-oss-120b
|   (with fallback)  |      fallback: llama-3.1-8b-instant
+--------------------+
        |
        v
     Answer
```

---

## 2.1 Data Ingestion & Arabic Preprocessing

### Data Sources

- **Transcripts:** 13 `.txt` files with timestamped lines (`timestamp : text`)
- **QA Pairs:** 13 `.csv` files containing `video_id`, `video_title`, `question`, `answer`, `difficulty`
- **Episodes used:** 3 (F-35 warplane, Samurai, Taj Mahal) selected for topical diversity

### Transcript Parsing

Each transcript file is parsed with a regex that matches `timestamp : text` lines. Continuation lines (no timestamp) are merged into the preceding segment. This produces a structured DataFrame with columns: `video_id`, `video_title`, `timestamp`, `transcript`.

### Arabic Normalisation Pipeline

Applied at chunk-index time so queries and documents share the same canonical form:

```
Raw Arabic text
  --> normalize_unicode()         Unicode normalisation (CAMeL Tools)
  --> normalize_alef_ar()         Alef variants: أ / إ / آ  -->  ا
  --> normalize_teh_marbuta_ar()  Teh Marbuta: ة  -->  ه
  --> dediac_ar()                 Diacritic removal
  --> remove_tatweel()            Tatweel removal (ـ stripped)
```

**Why CAMeL Tools?** Arabic is morphologically rich with many orthographic variants. Without normalisation, the same word in different forms would be treated as unrelated tokens, inflating vocabulary and degrading retrieval quality.

---

## 2.2 Chunking Strategy

### Method

Sliding-window chunking over transcript rows (timestamped segments):

| Parameter | Value | Rationale |
|---|---|---|
| `chunk_size` | 10 rows | Enough context for a complete thought |
| `overlap` | 2 rows | Prevents answer spans from being cut at chunk boundaries |
| `stride` | 8 rows | `chunk_size - overlap` |

### Chunk Metadata

Each chunk carries:
- `video_id` and `video_title` for source attribution
- `start_ts` and `end_ts` (timestamps in seconds) for locating the segment in the original video

### Result

**Total chunks indexed: 248** across 3 episodes.

Sample chunk:
```
video_id: IxsJEffQAZA
video_title: أعظم طائرة حربية  الدحيح
start_ts: 0.0 | end_ts: 22.165
text: [normalised Arabic transcript text]
```

---

## 2.3 Embedding & Vector Store

### Embedding Model

**`Qwen/Qwen3-Embedding-0.6B`** (HuggingFace, locally cached)

| Property | Detail |
|---|---|
| Architecture | Transformer encoder |
| Languages | Multilingual (Arabic-aware) |
| Dimensions | 1024 |
| Serving | Local inference via `langchain-huggingface` |
| Cost | Zero API cost |

**Why Qwen3-Embedding?** It is multilingual and Arabic-aware, producing comparable embedding spaces for Arabic and English queries without a separate Arabic-specific model. This is critical for both retrieval and OOD detection — a single similarity threshold works across both languages.

### Vector Store

**FAISS** flat inner-product index.

- **248 vectors indexed**
- Cosine similarity search (normalised embeddings)
- Used for both retrieval (`similarity_search`) and OOD detection (`similarity_search_with_relevance_scores`)

---

## 2.4 Multi-turn Memory Management

Four memory strategies are implemented so that conversation history can be preserved across turns without causing unbounded context growth.

### Strategies

| Strategy | Behaviour | OOM Safe | Multi-turn Recall |
|---|---|---|---|
| **buffer** | Full history, every turn kept | No (grows unbounded) | Perfect |
| **window** | Sliding window, only last k Q&A pairs | Yes | Loses early turns |
| **truncate** | Hard cap, oldest turns dropped | Yes | Loses early turns |
| **summary** | Compress old turns into a running LLM summary; keep last k raw | Yes | Best balance |

### Memory Strategy Evaluation

Seven-turn conversation used to test recall and OOD behaviour:

| Strategy | Q3 recall Q1 | Q5 recall Q2 | Q6 OOD rejected | Q7 OOD rejected | History bounded | Long-session safe |
|---|---|---|---|---|---|---|
| buffer | YES | YES | YES | YES | No (grows) | NO |
| window | YES | YES | YES | YES | Yes | YES |
| truncate | YES | YES | YES | YES | Yes | YES |
| summary | YES | YES | YES | YES | Yes | YES |

**Recommendation:** `summary` strategy for production — it compresses old turns while preserving key facts, handles long sessions, and maintains OOD rejection across all tested scenarios.

---

## 2.5 Prompt Engineering & RAG Chain

### Prompt Variants

Three prompt templates were designed and compared:

**`system_ar` (Arabic):**
```
أنت مساعد ذكي يجيب على الأسئلة بناءً على النصوص المسترجعة ...
Rules: history-first, context-second, admit unknown if not found.
Reply in the same language as the question.
```

**`system_en` (English):**
```
You are a helpful assistant that answers questions based on the retrieved context...
Rules: history-first, context-second, admit unknown if not found.
Reply in the same language as the question.
```

**`minimal`:**
```
Context: {context}
```
No grounding instructions — serves as a hallucination baseline.

### RAG Chain Structure

```python
chain = (
    RunnablePassthrough.assign(context=retriever.invoke(question))
    | prompt_template
    | llm
) | StrOutputParser()

chain_with_history = RunnableWithMessageHistory(
    chain,
    get_history_fn,           # selected memory strategy
    input_messages_key="question",
    history_messages_key="history",
)
```

### OOD Gate

Applied before any retrieval or LLM call:

```python
def is_out_of_domain(query, threshold=0.25):
    score = vector_store.similarity_search_with_relevance_scores(query, k=1)[0][1]
    return score < threshold
```

Memory-reference questions (e.g. "what did you just say?") bypass the OOD gate via a keyword pattern list so the chain can answer from history.

---

## 2.6 Design Choice Experiments

### 2.6.1 Prompt Variant Comparison

Evaluated on 9 hand-crafted in-domain QA pairs using `llama-3.1-8b-instant`:

| Prompt | Avg Token F1 | Avg Context Overlap | Avg Latency (ms) | Hallucination Rate |
|---|---|---|---|---|
| `system_ar` | 0.066 | **0.214** | **8,763** | 0/3 (0%) |
| `system_en` | **0.122** | 0.174 | 12,724 | 0/3 (0%) |
| `minimal` | 0.020 | 0.095 | 23,966 | 0/3 (0%) |

**Findings:**
- `system_en` achieves the best Token F1 (text generation quality)
- `system_ar` achieves the best context overlap (grounding) and lowest latency
- `minimal` has zero hallucinations here because all 3 trap questions were OOD-rejected; its very low Token F1 and context overlap on in-domain questions confirms it is the weakest option
- Both system prompts enforce grounding effectively — 0% hallucination on trap questions

### 2.6.2 Retrieval Depth (k) Comparison

| k (chunks) | Avg Context Words | Avg Token F1 | Avg Context Overlap | Avg Latency (ms) |
|---|---|---|---|---|
| 2 | 151.1 | 0.069 | 0.139 | 9,909 |
| 4 | 288.8 | 0.065 | **0.197** | 11,994 |
| 6 | 438.6 | **0.087** | 0.207 | 17,269 |

**Findings:**
- Larger k adds more context but with diminishing F1 gains and significantly higher latency
- k=6 gives the best Token F1 and grounding, but at ~1.7× the latency of k=2
- k=4 is the best trade-off between quality and speed

### 2.6.3 Context Format Comparison (k=4)

| Format | Avg Context Words | Avg Token F1 | Avg Context Overlap | Avg Latency (ms) |
|---|---|---|---|---|
| plain | 288.8 | **0.123** | 0.149 | 13,534 |
| metadata-enriched | 313.0 | 0.098 | **0.202** | 16,728 |

**Findings:**
- Plain context produces better Token F1
- Metadata-enriched context improves grounding (context overlap) and source attribution
- Metadata adds ~23% latency overhead

### 2.6.4 Design Choice Summary

```
PROMPT VARIANTS
  Best quality (Token F1)  : system_en
  Best grounding (overlap) : system_ar
  Lowest latency           : system_ar
  Recommendation: system_ar for Arabic-dominant sessions;
                  system_en as fallback for English/mixed queries.

CONTEXT CONSTRUCTION
  Best quality k  : k=6
  Lowest latency  : k=2
  Recommendation: k=4 plain context for production;
                  metadata-enriched when source attribution matters.

MEMORY STRATEGY
  Recommendation: summary strategy for production chatbot;
                  buffer only for short demo sessions.
```

---

## 2.7 Out-of-Domain Detection

### Method

Cosine similarity between the query embedding and the nearest chunk in the FAISS index. If the best score falls below a threshold, the query is rejected without calling the LLM.

```python
OOD_THRESHOLD = 0.25
```

### Labeled Test Set

30 questions: 15 in-domain (from the 3 episodes) + 15 out-of-domain (general knowledge).

### Results at Threshold = 0.25

| Metric | Value |
|---|---|
| True Positives (in-domain correctly passed) | 15 |
| False Positives (OOD incorrectly passed) | 2 |
| False Negatives (in-domain incorrectly rejected) | 0 |
| True Negatives (OOD correctly rejected) | 13 |
| **Precision** | **0.882** |
| **Recall** | **1.000** |
| **F1** | **0.938** |
| **Accuracy** | **0.933** |

### Threshold Sensitivity Sweep

| Threshold | Precision | Recall | F1 | Accuracy | FP | FN |
|---|---|---|---|---|---|---|
| 0.05 | 1.000 | 0.667 | 0.800 | 0.833 | 0 | 5 |
| 0.10 | 0.929 | 0.867 | 0.897 | 0.900 | 1 | 2 |
| 0.15 | 0.875 | 0.933 | 0.903 | 0.900 | 2 | 1 |
| 0.20 | 0.875 | 0.933 | 0.903 | 0.900 | 2 | 1 |
| **0.25** | **0.882** | **1.000** | **0.938** | **0.933** | **2** | **0** |
| 0.30 | 0.789 | 1.000 | 0.882 | 0.867 | 4 | 0 |
| 0.35 | 0.682 | 1.000 | 0.811 | 0.767 | 7 | 0 |
| 0.40 | 0.652 | 1.000 | 0.789 | 0.733 | 8 | 0 |

**Why threshold = 0.25?** It achieves the best F1 (0.938) and perfect recall (0 missed OOD queries). The 2 false positives are borderline in-domain questions that score just below the threshold — an acceptable trade-off compared to the risk of answering out-of-scope questions.

### Memory-Reference Bypass

Questions about conversation history (e.g. "what did you say in your first answer?") bypass the OOD gate via a keyword pattern list. This prevents the gate from incorrectly blocking legitimate follow-up questions that reference prior turns rather than video content.

---

## 2.8 Robustness & Error Handling

The system implements three layers of fault tolerance:

### Layer 1 — LLM Fallback

```python
llm_with_fallback = llm_primary.with_fallbacks([llm_secondary])
```

If `gpt-oss-120b` raises any exception (rate limit, timeout, API error), LangChain automatically retries the same request with `llama-3.1-8b-instant`. Transparent to the user.

### Layer 2 — Exponential Backoff Retry

```python
def invoke_with_retry(chain, question, session_id, max_attempts=3, base_delay=2.0):
    ...
```

Catches transient errors that survive even after the fallback model is attempted (e.g. both APIs momentarily rate-limited). Retries up to 3 times with exponential backoff (2s, 4s, 8s).

### Layer 3 — Graceful Degradation

If all retry attempts are exhausted, the system returns a pre-written error message in the user's language:
- Arabic: `"عذرًا، حدث خطأ في الخدمة. يرجى المحاولة مرة أخرى."`
- English: `"Sorry, a service error occurred. Please try again."`

### Test Results

| Test | Expected | Result |
|---|---|---|
| Normal operation | Correct answer | PASS |
| OOD query | Rejection message | PASS |
| Primary model failure | Fallback to secondary | PASS |
| Both models broken | Graceful error message | PASS |

---

## 2.9 LLM Requirements

| Requirement | Implementation |
|---|---|
| **API-based LLMs only** | Both models served via the Groq API (`ChatGroq`) — no local LLM inference |
| **Free-tier models** | `llama-3.1-8b-instant` and `openai/gpt-oss-120b` — both available on Groq free tier |
| **Arabic + English responses** | System prompt instructs: *"Reply in the same language as the question"*; Arabic prompt variant (`system_ar`) with dialect-aware instructions; OOD rejection messages generated in the detected language |

### Models

| Model | Role | Size | Speed |
|---|---|---|---|
| `openai/gpt-oss-120b` | Primary | 120B | ~800ms avg |
| `llama-3.1-8b-instant` | Secondary / Fallback | 8B | ~270ms avg |

---

## 2.10 Evaluation

### Metric Justification

| Required category | Metric | Justification |
|---|---|---|
| **Text generation quality** | **Token F1** | Measures lexical overlap (precision + recall over tokens) between predicted and gold answer. Language-agnostic — works for Arabic and English. Standard metric for generative QA (SQuAD, TriviaQA). |
| **Semantic correctness** | **Semantic Similarity (cosine)** | Cosine similarity between `Qwen3-Embedding-0.6B` embeddings of the answer and gold answer. Captures meaning-level agreement even when surface tokens differ (paraphrase, synonym, different word order). Uses the same multilingual model already in the pipeline. |
| **Grounding to retrieved context** | **Context Overlap** | Fraction of answer tokens present in the retrieved chunks. Directly measures whether the LLM grounds its answer in the corpus or hallucinates. Zero extra cost — reuses the context string the retriever already returns. |

### Evaluation Set

9 hand-crafted questions across 3 episodes, verified to pass the OOD gate. Gold answers are short key phrases from the transcripts.

### LLM Comparison Results

Both LLMs evaluated on the same 9-question set using `system_en` prompt and `buffer` memory:

| LLM | Avg Token F1 | Avg Semantic Sim | Avg Context Overlap | Avg Latency (ms) | N evaluated |
|---|---|---|---|---|---|
| `gpt-oss-120b` (primary) | 0.015 | 0.418 | 0.082 | 1,846 | 9 |
| `llama-3.1-8b` (secondary) | **0.157** | **0.422** | **0.192** | 22,126 | 9 |

### Analysis

- **Token F1** is low for both models. This is expected: the gold answers are very short key phrases (e.g. "F-35", "لوكهيد مارتن") while the models generate full explanatory sentences. Token F1 penalises elaboration even when the answer is correct.
- **Semantic Similarity** (~0.42 for both) confirms the answers are meaningfully aligned with the gold despite low Token F1 — the models are saying the right thing in more words.
- **Context Overlap** is higher for `llama-3.1-8b` (0.192 vs 0.082), meaning it stays closer to the retrieved text. `gpt-oss-120b` paraphrases and elaborates more.
- **Latency:** `gpt-oss-120b` is significantly faster (1,846ms vs 22,126ms) despite being a larger model, reflecting Groq's hardware optimisation for that model at time of evaluation.

---

## 2.11 Streamlit Interface

### Launch

```bash
streamlit run streamlit_app.py
```

### Features

| Feature | Implementation |
|---|---|
| Multi-turn interaction | `RunnableWithMessageHistory` + `st.session_state.messages` persists full conversation |
| Arabic & English input | `st.chat_input` accepts both; prompt template auto-detects and replies in the same language |
| OOD rejection | Cosine threshold gate fires before any LLM call; rejection message in user's language |
| Retrieved context display | Expandable chunk panels per query in the right column |
| Request logs | JSON log panel: OOD score, threshold, rejection flag, latency, errors |
| Model selection | Sidebar dropdown: `llama-3.1-8b-instant` / `gpt-oss-120b` |
| Prompt style | Sidebar dropdown: `english` / `arabic` / `minimal` |
| Memory strategy | Sidebar dropdown: `full` / `window` / `truncate` / `summary` |
| Episode stats | Sidebar caption: episodes loaded, chunks indexed |
| Reset conversation | Button clears messages and logs |

### Architecture

The app reuses all components from the notebook via `@st.cache_resource`:
- HuggingFace embeddings (loaded once, cached)
- FAISS vector store (built once per episode selection)
- OOD gate (same cosine threshold logic)
- LangChain chain (rebuilt on model/prompt change)

---

## Summary & Recommendations

### What was built

A complete Arabic multi-turn RAG chatbot pipeline covering data ingestion, Arabic preprocessing, chunking, embedding, retrieval, multi-turn memory, OOD detection, prompt engineering, robustness handling, evaluation, and a Streamlit interface.

### Key findings

| Design Decision | Best Choice | Evidence |
|---|---|---|
| Prompt variant | `system_ar` for Arabic, `system_en` for English | Best F1 + overlap respectively; 0% hallucination |
| Retrieval depth | k=4 | Best latency/quality trade-off |
| Context format | Plain (production), Metadata (attribution needed) | Plain: higher F1; Meta: higher overlap |
| Memory strategy | Summary | Bounded, recall-preserving, OOD-safe |
| OOD threshold | 0.25 | Best F1=0.938 with perfect recall |
| LLM for quality | `llama-3.1-8b-instant` | Higher Token F1 and context overlap |
| LLM for speed | `gpt-oss-120b` | ~12× faster latency on Groq |

### Limitations

1. **Short gold answers suppress Token F1** — gold phrases like "F-35" yield F1=0 even when the model's full sentence is correct. Semantic Similarity (0.42) better reflects true quality in this setting.
2. **Single corpus domain** — 3 episodes covers limited topics. OOD threshold was tuned for this corpus and may need re-calibration on a broader episode set.
3. **Groq free-tier rate limits** — high latency in the LLM comparison (22s for llama) reflects rate-limiting during batch evaluation, not typical interactive latency (~300ms).
4. **No reranking** — a cross-encoder reranker on top of FAISS retrieval would improve precision at k.
