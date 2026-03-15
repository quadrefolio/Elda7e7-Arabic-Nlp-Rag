# Milestone Technical Report: Arabic QA Data Pipeline and Analysis

## 1) Scope and Objective
This milestone delivers a complete data understanding and preprocessing framework for an Arabic QA task built from ElDa7ee7 transcripts and QA pairs. The main objective is to convert noisy raw files into model-ready artifacts while preserving semantic content in Egyptian Arabic.

The work in `app.ipynb` is designed to answer four practical questions before model training:
1. Is the dataset structurally consistent and usable?
2. What are the dominant linguistic properties (length, vocabulary, dialect, noise)?
3. Which normalization and tokenization design is most suitable for this Arabic setting?
4. What limitations remain and how do they affect downstream QA performance?

---

## 2) Data and Problem Setting
The dataset combines:
- `Transcripts/`: 13 Arabic transcript files with timestamped lines.
- `QA/`: 13 CSV files containing QA pairs with `video_id`, `video_title`, `question`, `answer`, and `difficulty`.

A structured transcript table is built by parsing each line into `(timestamp, transcript segment)` rows, then mapping each transcript title to its `video_id` from QA files. This produces `transcripts_structured.csv` and a unified `transcripts_df`.

### Why this design?
- **Row-level transcript segments** (instead of only full-document text) preserve timing boundaries and simplify quality diagnostics.
- **Title normalization during mapping** (`' | '` to double spaces) resolves naming mismatch between transcript filenames and QA metadata.
- **Unified DataFrames (`transcripts_df`, `qa_pairs_df`)** make all subsequent EDA and preprocessing reproducible in one pipeline.

---

## 3) Framework Design Choices and Reasoning

### 3.1 Transcript parsing strategy
The parser matches timestamped lines with regex and merges continuation lines into the same segment.

**Reasoning:** transcript text may span multiple physical lines; segment-level aggregation avoids fragmenting single utterances and gives cleaner units for statistics and later chunking.

### 3.2 Two-stage text normalization strategy
The notebook includes two normalization paths:
- **Custom normalization (`normalize_arabic`)** for transparent, controllable cleaning.
- **CAMeL Tools normalization (`camel_tools_normalize`)** for Arabic-aware standardization.

Operations include:
- Timestamp removal
- Alef normalization (`أ/إ/آ -> ا`)
- Teh marbuta normalization (`ة -> ه`)
- Alef maqsura normalization (`ى -> ي`)
- Diacritic removal
- Tatweel removal
- Punctuation filtering after tokenization

**Reasoning:**
- Arabic orthographic variants create artificial vocabulary inflation.
- A hybrid approach (custom + CAMeL) allows both interpretability and stronger linguistic handling.
- Punctuation removal after tokenization reduces accidental deletion of adjacent text and improves token consistency.

### 3.3 Tokenization choice
The pipeline compares whitespace splitting with `camel_tools.tokenizers.word.simple_word_tokenize`.

**Reasoning:**
- Whitespace tokenization is a useful baseline for quick EDA and vocabulary estimates.
- CAMeL tokenization is preferred for final preprocessing because it separates punctuation and handles Arabic token boundaries more robustly.

### 3.4 Vocabulary construction and rare-token handling
A frequency-based vocabulary is built from normalized/tokenized transcripts with `<PAD>` and `<UNK>` reserved indices. Rare tokens are optionally filtered with a minimum frequency threshold.

**Reasoning:**
- Frequency indexing supports deterministic encoding and reproducible experiments.
- Rare-token filtering reduces sparsity and improves generalization when data volume is limited.

### 3.5 Dataset assembly and split logic
The final dataset links each QA pair with transcript context and applies train/validation splitting.

**Reasoning:**
- Context + question + answer structure supports retrieval-based and seq2seq QA formulations.
- Split by video groups (not only random rows) is safer against context leakage because multiple QA pairs share the same source transcript.

---

## 4) Output Analysis and Insights

### 4.1 Length and distribution insights
Key outputs show:
- Transcript content is substantially longer than individual QA fields.
- Question and answer lengths are relatively short and tightly distributed.
- Easy and Medium answers have very similar token lengths.

**Insight:** difficulty labels likely reflect semantic complexity, not answer length. This implies evaluation should prioritize reasoning/coverage metrics, not length-based proxies.

### 4.2 Vocabulary overlap and OOV behavior
The notebook computes transcript vocabulary, QA vocabulary, overlap, and OOV tokens (`qa_vocab - transcript_vocab`).

**Insight:** apparent OOVs are often tokenization artifacts (e.g., punctuation- or digit-attached tokens), not true semantic gaps. Cleaning steps significantly reduce artificial OOV counts.

### 4.3 Noise diagnostics
Noise checks identify:
- Timestamp contamination patterns
- Punctuation-attached tokens
- English/code-switched tokens
- Orthographic inconsistency (Alef/Hamza variants)
- Presence of diacritics in some text

**Insight:** most data quality issues are systematic and therefore removable with rule-based normalization; this is high-leverage preprocessing that improves downstream stability without changing the underlying content.

### 4.4 Dialect profile
Expanded Egyptian dialect marker counts indicate clear colloquial bias.

**Insight:** model/tokenizer choices must support Egyptian Arabic. MSA-only assumptions are likely to underperform due to lexical and stylistic mismatch.

### 4.5 QA-to-transcript alignment check
A large majority of answers appear verbatim in their corresponding transcripts, with a minority not matching exactly.

**Insight:** misalignment is partly caused by formatting/noise boundaries rather than fully incorrect labels. Exact-string matching underestimates true alignment quality in noisy text.

---

## 5) Limitations of the Current Framework
1. **Surface-level tokenization limits morphology handling.** Even with CAMeL word tokenization, clitics and morphological variants may still fragment semantic equivalence.
2. **Context construction can be inefficient.** Some downstream examples may include very long context text, which is suboptimal for transformer context limits and retrieval precision.
3. **Alignment metric is strict (verbatim).** Exact matching misses paraphrases and semantically equivalent expressions.
4. **Normalization may over-merge forms.** Mapping `ة -> ه` and similar rules can occasionally remove useful distinctions for specific tasks.
5. **Noise handling is rule-based and static.** Unseen artifacts in future data may require iterative updates.
6. **Current split strategy in later cells includes random train/val at sample level.** This risks mild leakage when multiple rows share near-identical context; grouped split by source video should remain the default for robust evaluation.

---

## 6) What This Milestone Contributes
- A reproducible ingestion pipeline from raw transcripts + QA CSVs to structured DataFrames.
- A justified Arabic normalization/tokenization framework with CAMeL integration.
- Quantitative EDA outputs for length, vocabulary, noise, dialect, and overlap.
- A cleaned export path (`dataset_ready.jsonl`) ready for model-facing experiments.

This milestone establishes a reliable preprocessing baseline. The key lesson is that for Arabic QA, especially dialectal data, careful normalization and consistency checks are not optional preprocessing extras; they are core modeling decisions that directly affect vocabulary quality, alignment reliability, and final QA performance.

---

## 7) Next Improvements (Milestone Continuation)
1. Replace strict string alignment with semantic alignment (embedding similarity / retrieval-based matching).
2. Implement context chunking with overlap and sentence-aware boundaries.
3. Evaluate dialect-aware pretrained models on the cleaned dataset.
4. Add ablation experiments: raw vs custom normalization vs CAMeL normalization.
5. Standardize grouped train/val/test splits by `video_id` for leakage-safe benchmarking.
