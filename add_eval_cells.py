import json

def mk_md(src): return {"cell_type":"markdown","metadata":{},"source":[src]}
def mk_code(src): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":[src]}

NEW_CELLS = [

# ── SECTION A: PERFORMANCE ──────────────────────────────────────────────────
mk_md("---\n## Section A — Performance Metrics (BiLSTM vs Transformer)"),

mk_md("### A1. Token-Level Precision, Recall & F1\n\nBreaking F1 into precision and recall reveals whether each model is more *conservative* (high P, low R) or *generous* (low P, high R) with its span predictions."),

mk_code("""\
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

matplotlib.rcParams['font.family'] = 'DejaVu Sans'

def token_precision(pred, gold):
    p_toks = pred.split()
    g_toks = gold.split()
    if not p_toks:
        return 0.0
    common = sum((min(p_toks.count(w), g_toks.count(w)) for w in set(p_toks)))
    return common / len(p_toks)

def token_recall(pred, gold):
    p_toks = pred.split()
    g_toks = gold.split()
    if not g_toks:
        return 0.0
    common = sum((min(p_toks.count(w), g_toks.count(w)) for w in set(p_toks)))
    return common / len(g_toks)

b_prec = np.mean([token_precision(p, g) for p, g in zip(test_preds,   gold_test)])
b_rec  = np.mean([token_recall(p,  g) for p, g in zip(test_preds,   gold_test)])
t_prec = np.mean([token_precision(p, g) for p, g in zip(test_preds_t, gold_test)])
t_rec  = np.mean([token_recall(p,  g) for p, g in zip(test_preds_t, gold_test)])

labels  = ['Precision', 'Recall', 'Token F1']
bilstm_scores = [b_prec, b_rec, test_f1]
tf_scores     = [t_prec, t_rec, test_f1_t]

x = np.arange(len(labels))
w = 0.35
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x - w/2, bilstm_scores, w, label='BiLSTM', color='steelblue')
ax.bar(x + w/2, tf_scores,     w, label='Transformer', color='darkorange')
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylim(0, 1); ax.set_ylabel('Score')
ax.set_title('Token-Level Precision / Recall / F1 — Test Set')
ax.legend(); ax.grid(axis='y', alpha=0.3)
for i, (b, t) in enumerate(zip(bilstm_scores, tf_scores)):
    ax.text(i - w/2, b + 0.02, f'{b:.3f}', ha='center', fontsize=9)
    ax.text(i + w/2, t + 0.02, f'{t:.3f}', ha='center', fontsize=9)
plt.tight_layout(); plt.savefig('eval_A1_precision_recall.png', dpi=150); plt.show()
print(f'BiLSTM  -> P={b_prec:.4f}  R={b_rec:.4f}  F1={test_f1:.4f}')
print(f'Transf. -> P={t_prec:.4f}  R={t_rec:.4f}  F1={test_f1_t:.4f}')
"""),

mk_md("### A2. Per-Sample F1 Distribution (Violin Plot)\n\nThe *distribution* of F1 scores per example reveals model consistency — a high mean with high variance is less reliable than a moderate mean with low variance."),

mk_code("""\
import seaborn as sns

b_f1s = [token_f1(p, g) for p, g in zip(test_preds,   gold_test)]
t_f1s = [token_f1(p, g) for p, g in zip(test_preds_t, gold_test)]

df_violin = pd.DataFrame({
    'F1': b_f1s + t_f1s,
    'Model': ['BiLSTM'] * len(b_f1s) + ['Transformer'] * len(t_f1s)
})

fig, ax = plt.subplots(figsize=(8, 5))
sns.violinplot(data=df_violin, x='Model', y='F1', palette=['steelblue', 'darkorange'],
               inner='box', ax=ax)
ax.set_title('Per-Sample Token F1 Distribution — Test Set')
ax.set_ylabel('Token F1'); ax.set_ylim(-0.05, 1.05)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout(); plt.savefig('eval_A2_f1_distribution.png', dpi=150); plt.show()

import scipy.stats as stats
print(f'BiLSTM    mean={np.mean(b_f1s):.4f}  std={np.std(b_f1s):.4f}  median={np.median(b_f1s):.4f}')
print(f'Transf.   mean={np.mean(t_f1s):.4f}  std={np.std(t_f1s):.4f}  median={np.median(t_f1s):.4f}')
"""),

mk_md("### A3. EM vs F1 Scatter — Answer Length\n\nEach point is a test example. The x-axis is the gold answer length, the y-axis is the token F1 achieved. Points with EM=1 are marked with a star."),

mk_code("""\
b_ems = [exact_match(p, g) for p, g in zip(test_preds,   gold_test)]
t_ems = [exact_match(p, g) for p, g in zip(test_preds_t, gold_test)]
ans_lens = [len(g.split()) for g in gold_test]

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, preds, f1s, ems, title, color in [
    (axes[0], test_preds,   b_f1s, b_ems, 'BiLSTM',      'steelblue'),
    (axes[1], test_preds_t, t_f1s, t_ems, 'Transformer',  'darkorange'),
]:
    miss = [(l, f) for l, f, e in zip(ans_lens, f1s, ems) if e == 0]
    hit  = [(l, f) for l, f, e in zip(ans_lens, f1s, ems) if e == 1]
    if miss:
        ax.scatter(*zip(*miss), alpha=0.6, color=color, label='EM=0', s=60)
    if hit:
        ax.scatter(*zip(*hit),  alpha=0.9, color='gold', edgecolors=color,
                   marker='*', s=200, label='EM=1')
    ax.set_title(title); ax.set_xlabel('Gold Answer Length (tokens)')
    ax.set_ylabel('Token F1'); ax.set_ylim(-0.05, 1.05)
    ax.legend(); ax.grid(alpha=0.3)
plt.suptitle('EM vs F1 by Answer Length', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('eval_A3_em_f1_scatter.png', dpi=150); plt.show()
"""),

# ── SECTION B: TRAINING BEHAVIOR ─────────────────────────────────────────────
mk_md("---\n## Section B — Training Behavior"),

mk_md("### B1. Complete Training Curves (Loss + Val EM + Val F1)\n\nExtending the existing plot to include the validation EM curve, which tells a different story from F1 — EM=1 requires perfect span boundary prediction."),

mk_code("""\
epochs_r = range(1, len(bilstm_train_losses) + 1)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(epochs_r, bilstm_train_losses, label='BiLSTM',      marker='o', color='steelblue')
axes[0].plot(epochs_r, tf_train_losses,     label='Transformer', marker='s', color='darkorange')
axes[0].set_title('Training Loss'); axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(epochs_r, bilstm_val_ems, label='BiLSTM',      marker='o', color='steelblue')
axes[1].plot(epochs_r, tf_val_ems,     label='Transformer', marker='s', color='darkorange')
axes[1].set_title('Validation Exact Match'); axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('EM'); axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(epochs_r, bilstm_val_f1s, label='BiLSTM',      marker='o', color='steelblue')
axes[2].plot(epochs_r, tf_val_f1s,     label='Transformer', marker='s', color='darkorange')
axes[2].set_title('Validation Token F1'); axes[2].set_xlabel('Epoch')
axes[2].set_ylabel('F1'); axes[2].legend(); axes[2].grid(alpha=0.3)

plt.suptitle('Training Behavior — BiLSTM vs Transformer', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('eval_B1_training_curves_full.png', dpi=150); plt.show()
"""),

mk_md("### B2. Generalization Gap\n\nIf training loss keeps dropping while val F1 stagnates or falls, the model is overfitting. We proxy the validation loss as `1 − val_F1`."),

mk_code("""\
b_gap = [tl - (1 - vf) for tl, vf in zip(bilstm_train_losses, bilstm_val_f1s)]
t_gap = [tl - (1 - vf) for tl, vf in zip(tf_train_losses,     tf_val_f1s)]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, train_l, val_f, gap, title, color in [
    (axes[0], bilstm_train_losses, bilstm_val_f1s, b_gap, 'BiLSTM',      'steelblue'),
    (axes[1], tf_train_losses,     tf_val_f1s,     t_gap, 'Transformer',  'darkorange'),
]:
    ax.plot(epochs_r, train_l,            label='Train Loss',       marker='o', color=color)
    ax.plot(epochs_r, [1-f for f in val_f], label='Val Loss proxy (1−F1)', marker='s',
            color=color, linestyle='--')
    ax.fill_between(epochs_r, train_l, [1-f for f in val_f], alpha=0.15, color=color, label='Gap')
    ax.set_title(f'{title} — Generalization Gap'); ax.set_xlabel('Epoch')
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.suptitle('Generalization Gap per Epoch', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('eval_B2_generalization_gap.png', dpi=150); plt.show()
"""),

mk_md("### B3. Convergence Speed Summary"),

mk_code("""\
b_best_epoch = int(np.argmax(bilstm_val_f1s)) + 1
t_best_epoch = int(np.argmax(tf_val_f1s))     + 1
b_params = sum(p.numel() for p in model_bilstm_attn.parameters())
t_params = sum(p.numel() for p in model_transformer.parameters())

conv_df = pd.DataFrame({
    'Model':              ['BiLSTM', 'Transformer'],
    'Parameters':         [f'{b_params:,}', f'{t_params:,}'],
    'Best Val F1':        [round(max(bilstm_val_f1s), 4), round(max(tf_val_f1s), 4)],
    'Best Val F1 Epoch':  [b_best_epoch, t_best_epoch],
    'Best Val EM':        [round(max(bilstm_val_ems), 4), round(max(tf_val_ems), 4)],
    'Best Val EM Epoch':  [int(np.argmax(bilstm_val_ems))+1, int(np.argmax(tf_val_ems))+1],
    'Final Train Loss':   [round(bilstm_train_losses[-1], 4), round(tf_train_losses[-1], 4)],
})
display(conv_df)
"""),

# ── SECTION C: ROBUSTNESS ────────────────────────────────────────────────────
mk_md("---\n## Section C — Robustness Analysis (BiLSTM vs Transformer)"),

mk_md("### C1. Context Length Robustness\n\nHow does each model's performance change as the context gets longer? Longer contexts require the model to search a wider span for the answer."),

mk_code("""\
# Build a unified dual-model analysis dataframe
dual_rows = []
for i in range(len(test_preds)):
    full_text = raw_test[i]
    question, context = full_text.split('<SEP>', 1) if '<SEP>' in full_text else (full_text, '')
    question = question.strip(); context = context.strip()
    gold = gold_test[i]
    dual_rows.append({
        'context_length':  len(context.split()),
        'answer_length':   len(gold.split()),
        'unk_ratio':       sum(1 for t in context.split() if t not in vocab) / max(len(context.split()),1),
        'bilstm_em':       exact_match(test_preds[i],   gold),
        'bilstm_f1':       token_f1(test_preds[i],      gold),
        'tf_em':           exact_match(test_preds_t[i],  gold),
        'tf_f1':           token_f1(test_preds_t[i],     gold),
    })
dual_df = pd.DataFrame(dual_rows)

dual_df['ctx_bucket'] = pd.cut(
    dual_df['context_length'], bins=[5, 10, 15, 20, 32],
    labels=['6-10', '11-15', '16-20', '21-31'], include_lowest=True)

ctx_grp = dual_df.groupby('ctx_bucket', observed=True).agg(
    n=('bilstm_em','count'),
    b_em=('bilstm_em','mean'), b_f1=('bilstm_f1','mean'),
    t_em=('tf_em','mean'),     t_f1=('tf_f1','mean')).reset_index()

x = np.arange(len(ctx_grp)); w = 0.2
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, metric, b_col, t_col, ylabel in [
    (axes[0], 'EM',  'b_em', 't_em', 'Exact Match'),
    (axes[1], 'F1',  'b_f1', 't_f1', 'Token F1'),
]:
    ax.bar(x - w/2, ctx_grp[b_col], w, label='BiLSTM',      color='steelblue')
    ax.bar(x + w/2, ctx_grp[t_col], w, label='Transformer', color='darkorange')
    ax.set_xticks(x); ax.set_xticklabels(ctx_grp['ctx_bucket'])
    ax.set_xlabel('Context Length (tokens)'); ax.set_ylabel(ylabel)
    ax.set_title(f'Context Length vs {metric}'); ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.suptitle('Robustness: Context Length', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('eval_C1_context_length.png', dpi=150); plt.show()
display(ctx_grp)
"""),

mk_md("### C2. Answer Length Robustness\n\nLonger gold answers require the model to predict a wider span — harder to get exact boundaries right."),

mk_code("""\
ans_grp = dual_df.groupby('answer_length').agg(
    n=('bilstm_em','count'),
    b_em=('bilstm_em','mean'), b_f1=('bilstm_f1','mean'),
    t_em=('tf_em','mean'),     t_f1=('tf_f1','mean')).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, b_col, t_col, ylabel in [
    (axes[0], 'b_em', 't_em', 'Exact Match'),
    (axes[1], 'b_f1', 't_f1', 'Token F1'),
]:
    ax.plot(ans_grp['answer_length'], ans_grp[b_col], marker='o', label='BiLSTM',      color='steelblue')
    ax.plot(ans_grp['answer_length'], ans_grp[t_col], marker='s', label='Transformer', color='darkorange')
    ax.set_xlabel('Gold Answer Length (tokens)'); ax.set_ylabel(ylabel)
    ax.set_title(f'Answer Length vs {ylabel}'); ax.legend(); ax.grid(alpha=0.3)
plt.suptitle('Robustness: Answer Length', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('eval_C2_answer_length.png', dpi=150); plt.show()
display(ans_grp)
"""),

mk_md("### C3. OOV / UNK Ratio Robustness\n\nExamples with more out-of-vocabulary context tokens hurt both models (all OOV tokens collapse to the same `<UNK>` embedding). Which model degrades more?"),

mk_code("""\
dual_df['unk_bucket'] = pd.cut(
    dual_df['unk_ratio'], bins=[-0.01, 0.05, 0.15, 0.30, 1.0],
    labels=['0-5%', '5-15%', '15-30%', '30%+'])

unk_grp = dual_df.groupby('unk_bucket', observed=True).agg(
    n=('bilstm_em','count'),
    b_em=('bilstm_em','mean'), b_f1=('bilstm_f1','mean'),
    t_em=('tf_em','mean'),     t_f1=('tf_f1','mean')).reset_index()

x = np.arange(len(unk_grp)); w = 0.2
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, b_col, t_col, ylabel in [
    (axes[0], 'b_em', 't_em', 'Exact Match'),
    (axes[1], 'b_f1', 't_f1', 'Token F1'),
]:
    ax.bar(x - w/2, unk_grp[b_col], w, label='BiLSTM',      color='steelblue')
    ax.bar(x + w/2, unk_grp[t_col], w, label='Transformer', color='darkorange')
    ax.set_xticks(x); ax.set_xticklabels(unk_grp['unk_bucket'])
    ax.set_xlabel('Context OOV Ratio'); ax.set_ylabel(ylabel)
    ax.set_title(f'OOV Ratio vs {ylabel}'); ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.suptitle('Robustness: OOV / UNK Ratio', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('eval_C3_unk_robustness.png', dpi=150); plt.show()
display(unk_grp)
"""),

# ── SECTION D: INTERPRETABILITY ──────────────────────────────────────────────
mk_md("---\n## Section D — Interpretability"),

mk_md("### D1. Transformer Attention Heatmap\n\nVisualizing the self-attention weights of the **first head** of the **last encoder layer** for a single test example. Darker cells = stronger attention between two token positions."),

mk_code("""\
# Hook to extract attention weights from the last encoder layer
_attn_weights = {}

def _save_attn(module, input, output):
    # TransformerEncoderLayer output is just the hidden states;
    # we recompute attn weights manually for the first head
    pass

# Re-run a forward pass with attention_weight extraction
model_transformer.eval()
sample_ids = None
for xb, _, _ in test_loader:
    sample_ids = xb[0:1].to(device)
    break

with torch.no_grad():
    emb = model_transformer.embedding(sample_ids)
    emb = model_transformer.pos_enc(emb)
    pad_mask = (sample_ids == 0)

    # Grab weights from the LAST encoder layer manually
    last_layer = model_transformer.encoder.layers[-1]
    # self_attn is nn.MultiheadAttention
    attn_out, attn_w = last_layer.self_attn(
        emb, emb, emb,
        key_padding_mask=pad_mask,
        need_weights=True,
        average_attn_weights=False   # shape: [B, nhead, L, L]
    )

# Take head 0, example 0 — only show non-PAD tokens
attn_matrix = attn_w[0, 0].cpu().numpy()          # [L, L]
seq_len = int((sample_ids[0] != 0).sum().item())   # non-PAD length
attn_vis = attn_matrix[:seq_len, :seq_len]

tokens_vis = [idx2word.get(int(tok), '<UNK>') for tok in sample_ids[0, :seq_len].cpu()]

fig, ax = plt.subplots(figsize=(min(16, seq_len*0.55+2), min(14, seq_len*0.5+2)))
im = ax.imshow(attn_vis, cmap='Blues', aspect='auto')
ax.set_xticks(range(seq_len)); ax.set_xticklabels(tokens_vis, rotation=90, fontsize=7)
ax.set_yticks(range(seq_len)); ax.set_yticklabels(tokens_vis, fontsize=7)
ax.set_title('Transformer Self-Attention — Last Layer, Head 0\\n(first test example)')
plt.colorbar(im, ax=ax, fraction=0.03)
plt.tight_layout(); plt.savefig('eval_D1_attention_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
"""),

mk_md("### D2. Span Confidence Plot\n\nFor the same test example, plot the softmax probability at each token position for the start and end heads of both models. A sharp peak = confident; a flat curve = uncertain."),

mk_code("""\
import torch.nn.functional as F

model_bilstm_attn.eval(); model_transformer.eval()

with torch.no_grad():
    x_sample = sample_ids  # already on device
    b_s, b_e = model_bilstm_attn(x_sample)
    t_s, t_e = model_transformer(x_sample)

b_s_prob = F.softmax(b_s[0], dim=0).cpu().numpy()[:seq_len]
b_e_prob = F.softmax(b_e[0], dim=0).cpu().numpy()[:seq_len]
t_s_prob = F.softmax(t_s[0], dim=0).cpu().numpy()[:seq_len]
t_e_prob = F.softmax(t_e[0], dim=0).cpu().numpy()[:seq_len]

pos = range(seq_len)
fig, axes = plt.subplots(2, 2, figsize=(16, 8))
for (ax, probs, title) in [
    (axes[0,0], b_s_prob, 'BiLSTM — Start logits'),
    (axes[0,1], b_e_prob, 'BiLSTM — End logits'),
    (axes[1,0], t_s_prob, 'Transformer — Start logits'),
    (axes[1,1], t_e_prob, 'Transformer — End logits'),
]:
    ax.bar(pos, probs, color='steelblue' if 'BiLSTM' in title else 'darkorange', alpha=0.7)
    ax.set_xticks(list(pos))
    ax.set_xticklabels(tokens_vis, rotation=90, fontsize=7)
    ax.set_title(title); ax.set_ylabel('Softmax Prob'); ax.grid(axis='y', alpha=0.3)
plt.suptitle('Span Confidence — First Test Example', fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig('eval_D2_span_confidence.png', dpi=150, bbox_inches='tight')
plt.show()
"""),

mk_md("### D3. Prediction Length Distribution\n\nAre the models predicting spans of the right length? A systematic over- or under-prediction reveals span boundary bias."),

mk_code("""\
gold_lens  = [len(g.split())   for g in gold_test]
b_pred_lens = [len(p.split())  for p in test_preds]
t_pred_lens = [len(p.split())  for p in test_preds_t]

fig, ax = plt.subplots(figsize=(10, 5))
bins = range(0, max(gold_lens + b_pred_lens + t_pred_lens) + 2)
ax.hist(gold_lens,   bins=bins, alpha=0.6, label='Gold',        color='green')
ax.hist(b_pred_lens, bins=bins, alpha=0.6, label='BiLSTM',      color='steelblue')
ax.hist(t_pred_lens, bins=bins, alpha=0.6, label='Transformer', color='darkorange')
ax.set_xlabel('Answer Length (tokens)'); ax.set_ylabel('Count')
ax.set_title('Prediction Length Distribution vs Gold')
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig('eval_D3_pred_length_dist.png', dpi=150); plt.show()

print(f'Gold avg length:        {np.mean(gold_lens):.2f}')
print(f'BiLSTM avg pred length: {np.mean(b_pred_lens):.2f}')
print(f'Transf. avg pred length:{np.mean(t_pred_lens):.2f}')
"""),

]  # end NEW_CELLS

with open('m2_fixed.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

nb['cells'].extend(NEW_CELLS)

with open('m2_fixed.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"Done. Notebook now has {len(nb['cells'])} cells.")
print("New cells appended:", len(NEW_CELLS))
