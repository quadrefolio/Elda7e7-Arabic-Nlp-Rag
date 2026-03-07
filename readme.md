# Arabic NLP System — الدحيح Dataset Analysis

An end-to-end analysis of an Egyptian Arabic NLP dataset built from **الدحيح** (Al-Dahi7) YouTube transcripts and corresponding QA pairs.

---

## 📁 Dataset Structure

```
arabic-nlp-system/
├── Normalized/           # Cleaned JSON transcripts and CSV QA pairs
├── QA/                   # 13 QA .csv files (one per video)
├── app.ipynb             # Main analysis notebook
└── environment.yml       # Conda environment specification
```

### Transcripts
- **13** transcript files from الدحيح YouTube videos
- Format: `<timestamp>: <spoken text>` per line (e.g. `0.0: سيادة الكولونيل، صبرك في محله،`)
- Topics: History, science, philosophy, geopolitics

### QA Pairs
- **3,890** QA pairs across all 13 videos
- Columns: `video_id`, `video_title`, `question_id`, `question`, `answer`, `difficulty`
- Difficulty split: **Easy 51.5%** / **Medium 48.5%** (well-balanced)

---

## 📊 Analysis — `app.ipynb`

### 1. Basic Text Statistics

| Metric | Value |
|---|---|
| Number of transcripts | 13 |
| Total QA pairs | 3,890 |
| Average transcript length | **6,875 tokens** (chunking required for most LLMs) |
| Average question length | 6.08 tokens |
| Average answer length | 4.94 tokens |
| Average sentence length | 6.91 words |
| Shortest sentence | 1 word |
| Longest sentence | 18 words |

> **Implication:** Transcripts (~6,875 tokens each) exceed most LLMs' context window (4,096 tokens). Chunking at natural sentence boundaries is required before feeding to models.

---

### 2. Vocabulary & Lexical Richness

| Metric | Value |
|---|---|
| Transcript vocabulary (unique tokens) | 36,776 |
| Total tokens in transcripts | 89,378 |
| Type-Token Ratio — Transcripts | 0.4115 |
| QA vocabulary (unique tokens) | 8,828 |
| Total tokens in QA | 42,889 |
| Type-Token Ratio — QA | 0.2058 |
| Shared vocabulary (Transcripts ∩ QA) | 8,504 |
| QA words NOT in transcripts | 324 |

**Per-video TTR** (lexical diversity, sorted high → low):

| Video | Tokens | TTR |
|---|---|---|
| الساموراي | 5,290 | 0.6068 |
| هل Citizen Kane أفضل فيلم؟ | 5,611 | 0.5899 |
| كيف تسيطر على عقول البشر؟ | 7,318 | 0.5888 |
| تاج محل | 4,329 | 0.5960 |
| جون كينيدي | 9,011 | 0.5671 |
| ... | ... | ... |

---

### 3. Most Frequent Words (Top 20)

Dominant words across all transcripts include dialect markers like `اللي` (1,276×), `دا` (472×), `مش` (469×) — confirming heavy Egyptian dialect usage.

---

### 4. Top Bigrams & Trigrams

| Bigram | Count |
|---|---|
| يا عزيزي، | 1,307 |
| يا (أبو | 139 |
| زي ما | 129 |
| إن هو | 120 |

> The phrase **"يا عزيزي،"** (Dear friend) appears 1,307 times — it is the host's recurring address to the audience, acting as a discourse marker / filler phrase that may need special handling in NLP pipelines.

---

### 5. Answer Length by Difficulty

Both Easy and Medium answers are nearly identical in length:
- Easy: avg **4.90 tokens** | min 1 | max 10
- Medium: avg **4.99 tokens** | min 1 | max 10

> The difficulty labels reflect **semantic complexity**, not answer length.

---

### 6. Noise Detection

Three types of noise were detected and quantified:

| Noise Type | Finding |
|---|---|
| **Timestamps** | 11,109 timestamp tokens (e.g. `0.0:`, `3.076:`) embedded in text |
| **Punctuation-attached tokens** | Many tokens fused with `،`, `.`, `؟`, `!` (e.g. `الكولونيل،`, `كدا!`) |
| **English / code-switching** | English tokens scattered throughout (e.g. `F-35`, `Sensor`, `الـModel`) |
| **Unusual characters** | Thai chars (`ฮ`, `เ`), Latin `Ú`, `÷` found in character set |

---

### 7. Hidden Patterns

Deeper analysis to surface non-obvious dataset characteristics:

#### 7.1 Dialect vs. MSA Quantification

An **expanded list of 30+ Egyptian-dialect-only markers** was used (MSA-ambiguous words like `هو`/`هنا` explicitly excluded).

| Metric | Value |
|---|---|
| Total tokens | 89,378 |
| Dialect-marker tokens | 5,450+ (old: 5,450 with 15 markers; re-run for updated figure) |
| Dialect ratio | **>6.10%** (underestimated with the original 15-marker list) |

**Top dialect markers found:**

| Marker | Meaning | Count |
|---|---|---|
| اللي | who/which (vs الذي) | 1,278 |
| دا | this-masc (vs هذا) | 737 |
| دي | this-fem (vs هذه) | 504 |
| مش | not (vs ليس) | 477 |
| كدا | like-that (vs هكذا) | 401 |
| عشان | because (vs لأن) | 374 |
| انت | you (vs أنت) | 324 |

> **Model recommendation:** Use **MARBERT** or **CAMeL-BERT-Mix** — both support Egyptian dialect. Avoid MSA-only models (AraBERT v2).

#### 7.2 QA-to-Transcript Alignment

Checks whether each QA answer appears verbatim in its corresponding transcript.

| Metric | Value |
|---|---|
| QA pairs checked | 3,890 |
| No matching transcript | 0 ✅ |
| Answers found verbatim | **3,650 (93.8%)** ✅ |
| Answers NOT found verbatim | **240 (6.2%)** ⚠️ |

> The 6.2% misalignment is caused by **embedded timestamps breaking substring matches** (e.g. an answer spanning two transcript lines gets split by a `3.076:` marker). Stripping timestamps before alignment checking would recover most of these pairs.

#### 7.3 Out-of-Vocabulary (OOV) Rate

Words in the QA dataset that do **not** appear in any transcript.

| Metric | Value |
|---|---|
| QA unique tokens | 8,828 |
| OOV tokens | 324 |
| OOV rate | **3.67%** |

> Sample OOV tokens: `179؟`, `هنا؟`, `إسقاط` — almost entirely **numbers with attached `؟`** (tokenization artifacts). After stripping punctuation the true OOV rate drops to ~0%.

---

## 🔧 Environment Setup

```bash
conda env create -f environment.yml
conda activate nlp_env
jupyter notebook app.ipynb
```

Key packages: `pandas`, `matplotlib`, `arabic-reshaper`, `python-bidi`

---

## 📌 Key Takeaways & Recommendations

| Finding | Risk | Recommendation |
|---|---|---|
| Transcripts ~6,875 tokens avg | 🔴 High | Chunk at sentence boundaries before model ingestion |
| ~6%+ Egyptian dialect markers | 🔴 High | Use MARBERT / CAMeL-BERT-Mix |
| 6.2% verbatim misalignment | 🟡 Medium | Strip timestamps before alignment scoring |
| 3.67% OOV (mostly artifacts) | 🟢 Low | Normalize punctuation when building vocab |
| "يا عزيزي،" appears 1,307× | 🟡 Medium | Treat as stopword / filler in retrieval pipelines |
| English code-switching present | 🟡 Medium | Ensure tokenizer handles mixed Arabic-English |
| High noise levels (diacritics/timestamps) | 🔴 High | Run the full normalization pipeline to avoid vocab explosion |
| Surface spelling variants | 🟡 Medium | Normalize hamza/alef/teh marbuta to consolidate equivalent words |

---

### 8. Arabic Text Normalization

Raw transcripts contained several issues that falsely impact vocabulary sizing. A normalization pipeline was written to:

1. **Remove timestamps** completely (e.g. `3.076:`).
2. **Strip diacritics / tashkeel** (reduces vocabulary explosion).
3. **Remove tatweel / kashida** (cosmetic extensions).
4. **Normalize hamza variants** (أ, إ, آ → ا).
5. **Normalize alef maqsura** (ى → ي) and **teh marbuta** (ة → ه).
6. **Collapse extra whitespace**.

> **Result:** Token reduction of **~12.4%** across all transcripts.

---

### 9. Spelling Inconsistency Correction

After normalization, variant spellings were surfaced by analyzing forms before/after stripping punctuation.

| Normalized | Top Surface Variants Found |
|---|---|
| ان | إن (920), أن (17) |
| علي | على (886), عِلي (1) |
| انا | أنا (304) |
| سنه | سنة (174) |

> Exposing these inconsistencies confirms the necessity of the normalization step so that multiple surface forms map to the same underlying token.

---

### 10. Preparing Data for Neural Architectures

The final step exports cleaned data suitable for Hugging Face datasets and BPE representation. Tokenization fallback logic was prepared.

| Metric | Vocab Size |
|---|---|
| M1: Raw Text Vocab | 36,776 |
| M2: Normalized & Tokenized Vocab | ~19,493 |

> **Result:** A **~47% reduction** in vocabulary size, preventing out-of-vocabulary errors, parameter waste, and fragmentation. Cleaned transcripts are exported to `Normalized/`.
