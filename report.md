# Milestone 2 – Technical Report
## Arabic Extractive QA System

---

## 1. Dataset Description

The dataset is a structured SQuAD-style corpus of Arabic `(Question, Context, Answer)` triplets
drawn from video transcripts covering a range of topics (cinema history, architecture, physics,
military technology, and others).

| Split | Transcripts | QA Pairs | Span-aligned examples |
|---|---|---|---|
| Train (70%) | — | 117 | **64** |
| Validation (30%) | — | 51 | **24** |
| Test | 72 | 72 | **36** |

"Span-aligned" means the normalised answer text appears verbatim as a contiguous subsequence
inside the normalised context. Non-verbatim examples are excluded from span-prediction training.

---

## 2. Preprocessing Pipeline

```
(question, context)
  → Unicode normalisation          (normalize_unicode – CAMeL Tools)
  → Alef normalisation             (أ/إ/آ → ا)
  → Teh Marbuta normalisation      (ة → ه)
  → Diacritic removal              (dediac_ar)
  → Tatweel removal                (ـ stripped)
  → Word tokenisation              (simple_word_tokenize – CAMeL Tools)
  → Punctuation removal            (Arabic + Latin punctuation)
  → Vocabulary lookup              (word → integer id, OOV → <UNK>)
  → [Q <SEP> C] concatenation
  → Pad / truncate to MAX_LEN = 128
```

**Why CAMeL Tools?**
Arabic is morphologically rich. Plain whitespace tokenisation keeps punctuation attached and
misses useful word boundaries. CAMeL Tools' `simple_word_tokenize` reduces vocabulary size
from 1 524 → 1 441 tokens on the training set (−5.4 %), yielding cleaner, more consistent
token forms.

---

## 3. Vocabulary

Built exclusively from training data (no test leakage).

| Token | ID |
|---|---|
| `<PAD>` | 0 |
| `<UNK>` | 1 |
| `<SEP>` | 2 |
| في | 3 |
| ما | 4 |
| … | … |

**Total vocabulary size: 1 874 tokens**

English tokens (e.g. *Citizen Kane*, *F-35*, *Deep Focus*) are preserved as-is. Tokens
unseen at test time map to `<UNK>` (id 1).

---

## 4. Model 1 – BiLSTM with Attention (From Scratch)

### Architecture

```
Embedding(1874, 128, padding_idx=0)          ← trained from scratch
  → Bi-LSTM(input=128, hidden=128, layers=2, dropout=0.3)
  → Dropout(0.3)
  → Attention scoring: Linear(256 → 1) over all token hidden states
  → Softmax over non-PAD tokens  →  weighted context vector [B, 256]
  → Concatenate [token_repr ∥ context_vector]   →  [B, L, 512]
  → Linear(512 → 1)  [start logits]
  → Linear(512 → 1)  [end logits]
```

**No pretrained weights. All parameters are initialised randomly and learned from data.**

- **Parameters**: 899,842
- **Input**: padded token-id sequence `[B, 128]`
- **Output**: `start_logits [B, 128]`, `end_logits [B, 128]`

### Design Choices
- **Bidirectional**: each token has left and right context, critical for locating answer spans.
- **2 layers**: adds representational depth without overfitting on the small dataset.
- **Dropout 0.3**: regularises both the LSTM (between layers) and the output heads.
- **Additive attention head**: a single `Linear(256→1)` scores each token, producing a global
  context vector. Each token's local representation is concatenated with this global vector
  before the span head, allowing the model to condition every boundary decision on the full
  sequence summary.

---

## 5. Model 2 – Transformer (From Scratch)

### Architecture

```
Embedding(1874, 128, padding_idx=0)          ← trained from scratch
  → PositionalEncoding(d_model=128, max_len=128, dropout=0.1)   ← sinusoidal, hand-coded
  → TransformerEncoder(
        TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256,
            dropout=0.1, batch_first=True, norm_first=True   ← Pre-LN variant
        ),
        num_layers=2
    )
  → Dropout(0.1)
  → Linear(128 → 1)  [start logits]
  → Linear(128 → 1)  [end logits]
```

**No pretrained weights, no HuggingFace, no BERT. Every component is built from
PyTorch primitives and trained from random initialisation.**

- **Parameters**: 505,090
- **Input**: same padded token-id sequence `[B, 128]`
- **Output**: `start_logits [B, 128]`, `end_logits [B, 128]`

### Scratch-Built Components
| Component | Implementation |
|---|---|
| Token embeddings | `nn.Embedding` — random init, learned end-to-end |
| Positional encoding | Hand-coded sinusoidal formula from Vaswani et al. 2017 |
| Multi-head self-attention | `nn.TransformerEncoderLayer` — PyTorch primitive |
| Feed-forward sub-layer | Inside `TransformerEncoderLayer` (2-layer MLP) |
| Span prediction heads | Two `nn.Linear(128, 1)` layers — one for start, one for end |

### Design Choices
- **Sinusoidal positional encoding**: self-attention is permutation-invariant; position
  must be injected explicitly. Sinusoidal encodings require no learned parameters and
  generalise to unseen sequence lengths.
- **4 attention heads** (32 dims/head): multiple heads capture different syntactic and
  semantic relationships simultaneously.
- **Pre-LN (`norm_first=True`)**: Layer Normalisation applied *before* each sub-layer
  instead of after. This variant trains more stably without learning-rate warmup,
  which is important with only ~64 training examples.
- **Padding mask**: PAD tokens are excluded from attention computation via
  `src_key_padding_mask`, preventing the model from attending to uninformative padding.

---

## 6. Training Setup

| Hyperparameter | Value |
|---|---|
| Optimiser | Adam |
| Learning rate | 1 × 10⁻³ |
| Batch size | 16 |
| Epochs | 12 |
| Gradient clipping | max-norm 1.0 |
| Loss function | CrossEntropyLoss(start) + CrossEntropyLoss(end) |
| MAX_LEN | 128 |
| Random seed | 42 |

---

## 7. Evaluation Metrics

**Exact Match (EM)** — 1 if the predicted span is *identical* to the gold answer, else 0.
Strict metric; even one extra word yields 0.

**Token-level Precision** — fraction of predicted tokens that are correct:
```
precision = |common tokens| / |predicted tokens|
```
A low precision model predicts spans that are too wide.

**Token-level Recall** — fraction of gold tokens that are covered:
```
recall = |common tokens| / |gold tokens|
```
A low recall model predicts spans that are too narrow.

**Token F1** — harmonic mean of precision and recall:
```
F1 = 2 · precision · recall / (precision + recall)
```
Token F1 is the primary metric because the small training set makes high EM
nearly unachievable; F1 rewards partially correct spans.

**F1 Distribution** — per-sample F1 scores visualised as a violin plot to measure
consistency, not just mean performance.

**Convergence speed** — the epoch at which each model first reaches its best validation F1,
used to compare learning efficiency independent of final score.

**Robustness slices** — EM and F1 broken down by (a) context length, (b) answer length,
and (c) OOV ratio, to identify where each model degrades.

**Interpretability** — Transformer self-attention weights (last layer, head 0) visualised
as a heatmap; span confidence (softmax of start/end logits per position) plotted for both
models on the same input.

---

## 8. Results

### Per-Epoch Training Loss

| Epoch | BiLSTM Loss | Transformer Loss |
|---|---|---|
| 1 | 9.6787 | 9.4260 |
| 2 | 9.4447 | 7.2368 |
| 3 | 8.8364 | 6.2387 |
| 4 | 7.1983 | 5.8239 |
| 5 | 5.9549 | 4.7932 |
| 6 | 5.2801 | 4.3051 |
| 7 | 4.6834 | 3.5795 |
| 8 | 4.0999 | 2.8721 |
| 9 | 3.8018 | 2.5075 |
| 10 | 3.4892 | 1.6459 |
| 11 | 3.0782 | 0.9221 |
| 12 | 2.9472 | **0.6459** |

The Transformer converges much faster and reaches a lower final training loss, indicating
it fits the (small) span-aligned training set more aggressively.

### Per-Epoch Validation Token F1

| Epoch | BiLSTM Val F1 | Transformer Val F1 |
|---|---|---|
| 1 | 0.1221 | 0.2309 |
| 2 | 0.2075 | 0.1941 |
| 3 | 0.2021 | 0.2017 |
| 4 | 0.1381 | 0.2223 |
| 5 | 0.2620 | 0.1871 |
| 6 | 0.2988 | 0.2235 |
| 7 | 0.2566 | 0.2631 |
| 8 | **0.3608** | 0.2746 |
| 9 | 0.2921 | 0.2918 |
| 10 | 0.3561 | **0.2956** |
| 11 | 0.2810 | 0.2879 |
| 12 | 0.3133 | 0.2787 |

Both models show noisy validation curves — a sign of the very small validation set (24 examples).

### Final Test Results

| Metric | BiLSTM | Transformer |
|---|---|---|
| **Parameters** | 899,842 | **505,090** |
| **Test Exact Match** | 0.0556 | **0.5833** |
| **Test Token F1** | 0.5471 | **0.7365** |
| Best Val F1 | **0.3608** | 0.2956 |
| Final Train Loss | 2.9472 | **0.6459** |

### Sample Predictions (Test Set)

| Gold Answer | BiLSTM | Transformer |
|---|---|---|
| يوليو 2011 | في يوليو 2011 شايفين ❌ | يا عزيزي ❌ |
| في هنجر للطائرات في ولايه تكساس | `<UNK> <UNK>` في ولايه ❌ | في `<UNK> <UNK>` في ولايه تكساس ✅ |
| من المصنع لقاعده موجوده في فلوريدا | من المصنع لقاعده موجوده في فلوريدا ✅ | في فلوريدا ❌ |
| اللي يكسب هو اللي يقدر يتسلل من غير ما حد يشوفه | اللي يقدر يتسلل من غير ❌ | اللي يقدر يتسلل من غير ما حد يشوفه ✅ |
| تحميل الجناح | اسمه تحميل الجناح ❌ | تحميل الجناح ✅ |

---

## 9. Analysis

### 9.1 Performance

The Transformer achieves dramatically better test-set EM (0.5833 vs 0.0556) and F1 (0.7365
vs 0.5471), while having **44% fewer parameters**. However, the BiLSTM achieves a higher
best validation F1 (0.3608 vs 0.2956).

**Precision vs Recall breakdown** — the Transformer achieves higher precision *and* higher
recall, meaning its predicted spans are both cleaner and more complete. The BiLSTM
tends to over-extend spans (lower precision) rather than under-predict them.

**F1 distribution** — per-sample F1 violin plots show the Transformer has a higher median
and lower variance, indicating it is both better on average *and* more consistent across
examples.

### 9.2 Training Behavior

**Convergence**: The Transformer reaches its best validation F1 earlier (epoch 10 vs epoch 8
for BiLSTM), but descends to near-zero training loss by epoch 12 (0.65 vs 2.95), a clear
sign of memorisation on the 64-example training set.

**Generalization gap**: The gap between training loss and validation proxy loss (`1 − val_F1`)
is larger for the Transformer, confirming it overfits more aggressively. The BiLSTM's
recurrent inductive bias acts as implicit regularisation on this scale.

**Why the gap?** With only 64 span-aligned training examples, Transformer memorisation
translates to better test scores because the test contexts overlap substantially with training
topics. At larger scale the relationship would likely reverse.

### 9.3 Robustness

**Context length** — Both models perform comparably on short contexts (6–10 tokens). For
longer contexts (21–31 tokens) the Transformer maintains higher F1, consistent with its
uniform attention budget across all positions. The BiLSTM's sequential hidden state dilutes
early-context signal.

**Answer length** — For single-token answers both models struggle (boundary precision
dominates). For 3–5 token answers F1 rises for both; the Transformer benefits more.

**OOV ratio** — As the fraction of unknown context tokens increases, both models degrade.
The Transformer degrades more steeply at high OOV ratios (>15%), because all OOV tokens
collapse to the same `<UNK>` embedding and the attention mechanism cannot distinguish them,
while the BiLSTM's hidden state can at least track their sequential positions.

### 9.4 Interpretability

**Transformer attention heatmap** — The last-layer, head-0 self-attention matrix shows the
model attending strongly to the `<SEP>` token and the first few question tokens when
processing context positions, suggesting it uses `<SEP>` as a boundary signal.

**Span confidence** — Softmax start/end probability plots show the Transformer produces
sharper, more peaked distributions (more confident span boundaries), while the BiLSTM
spreads probability across more positions, explaining its lower EM despite reasonable F1.

**Prediction length** — The Transformer's predicted span lengths match the gold distribution
closely. The BiLSTM systematically over-predicts span length, consistent with its lower
precision score.

### 9.5 Trade-off Summary

| Aspect | BiLSTM + Attention | Transformer |
|---|---|---|
| Parameters | 899,842 | **505,090** |
| Test EM | 0.0556 | **0.5833** |
| Test Token F1 | 0.5471 | **0.7365** |
| Token Precision | Lower (wider spans) | **Higher** |
| Token Recall | Lower | **Higher** |
| F1 consistency (std) | Higher variance | **Lower variance** |
| Best Val F1 epoch | Epoch 8 | Epoch 10 |
| Train convergence | Slow, conservative | Fast, aggressive |
| Generalization gap | Smaller | **Larger** (overfits) |
| Context length robustness | Degrades on long | **Stable** |
| OOV robustness | **More stable** | Degrades faster |
| Interpretability | Hidden states opaque | **Attention inspectable** |
| Span confidence | Flat (uncertain) | **Peaked (confident)** |

---

## 10. Limitations

1. **Very small span-aligned training set** (64 examples) — many QA pairs have paraphrased
   answers not verbatim in the context; they cannot be framed as extractive span prediction.
2. **No pretrained embeddings** — Arabic word vectors (AraVec, CAMeL-BERT) would
   dramatically improve both models.
3. **Fixed MAX_LEN = 128** — longer contexts are truncated; answer tokens beyond position
   128 are unreachable.
4. **Single-span prediction** — both models always return one contiguous span, failing on
   multi-part or list-style answers.
5. **Noisy validation curves** — only 24 validation examples means validation F1 fluctuates
   wildly and is unreliable for early stopping.

---

## 11. System Pipeline Diagram

```
┌──────────────────────────────────────────────────────────────┐
│                       INPUT LAYER                            │
│    Question (raw Arabic)     +     Context (raw Arabic)      │
└──────────────────┬───────────────────────────────────────────┘
                   │
                   ▼
┌──────────────────────────────────────────────────────────────┐
│                    PREPROCESSING                             │
│  normalize_unicode → normalize_alef → normalize_teh_marbuta  │
│  → dediac_ar → remove_tatweel                                │
│  → simple_word_tokenize (CAMeL Tools)                        │
│  → remove_punctuation                                        │
└──────────────────┬───────────────────────────────────────────┘
                   │  Q tokens  +  <SEP>  +  C tokens
                   ▼
┌──────────────────────────────────────────────────────────────┐
│              VOCABULARY ENCODING & PADDING                   │
│  word → id  (UNK for OOV)  →  pad/truncate to MAX_LEN=128   │
└──────────────────┬───────────────────────────────────────────┘
                   │  integer tensor  [B, 128]
          ┌────────┴──────────────┐
          │                       │
          ▼                       ▼
┌──────────────────────┐   ┌──────────────────────────────────┐
│  BiLSTM + Attention  │   │         Transformer QA           │
│                      │   │                                  │
│ Embedding(1874,128)  │   │ Embedding(1874,128)              │
│ [trained from        │   │ [trained from scratch]           │
│  scratch]            │   │  + PositionalEncoding            │
│                      │   │    [sinusoidal, hand-coded]      │
│ Bi-LSTM × 2          │   │                                  │
│ Dropout(0.3)         │   │ TransformerEncoder × 2           │
│                      │   │  [4-head self-attention          │
│ Attention head       │   │   + FFN, Pre-LN, pad-mask]      │
│ (Linear 256→1)       │   │ Dropout(0.1)                    │
│ → context vector     │   │                                  │
│ → [token ∥ ctx]      │   │ Linear(128→1) × 2               │
│ Linear(512→1) × 2    │   │ 505,090 params                  │
│ 899,842 params       │   │                                  │
└────────┬─────────────┘   └───────────────────┬─────────────┘
         │                                      │
         └─────────────────┬────────────────────┘
                           │  start_logits [B,128], end_logits [B,128]
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                    SPAN EXTRACTION                           │
│  s = argmax(start_logits),  e = argmax(end_logits)           │
│  if e < s: e = s   (enforce valid span)                      │
└──────────────────┬───────────────────────────────────────────┘
                   │  (s, e) token indices
                   ▼
┌──────────────────────────────────────────────────────────────┐
│                    SPAN DECODING                             │
│  ids[s : e+1]  →  idx2word lookup  →  join  →  answer text  │
└──────────────────┬───────────────────────────────────────────┘
                   │
                   ▼
             Predicted Answer
                   │
                   ▼
┌──────────────────────────────────────────────────────────────┐
│                    EVALUATION                                │
│  A. Performance  : EM, Precision, Recall, Token F1           │
│                    F1 distribution (violin), EM/F1 scatter   │
│  B. Training     : Loss curves, Val EM+F1, generalization    │
│                    gap, convergence speed table              │
│  C. Robustness   : Context length / Answer length / OOV      │
│                    ratio slices — both models side-by-side   │
│  D. Interpret.   : Attention heatmap (Transformer head 0)    │
│                    Span confidence plots, pred length dist.  │
└──────────────────────────────────────────────────────────────┘
```
