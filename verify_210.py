"""
Verify the 2.10 evaluation cells work end-to-end.
Sets up only the minimal environment needed (embeddings, LLMs, a small eval set).
"""
import os, time, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter

# ── Suppress noisy warnings ───────────────────────────────────────────────────
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

GROQ_API_KEY = "YOUR_GROQ_API_KEY_HERE"

# ── Load embeddings (already cached) ─────────────────────────────────────────
print("Loading embeddings...")
embeddings = HuggingFaceEmbeddings(model_name="Qwen/Qwen3-Embedding-0.6B")
print("  OK")

# ── LLMs ─────────────────────────────────────────────────────────────────────
print("Connecting to LLMs...")
llm_primary   = ChatGroq(model="openai/gpt-oss-120b",    api_key=GROQ_API_KEY, temperature=0.1)
llm_secondary = ChatGroq(model="llama-3.1-8b-instant", api_key=GROQ_API_KEY, temperature=0.1)
print("  OK")

# ── Metric functions ──────────────────────────────────────────────────────────
def _normalize_hyphens(text: str) -> str:
    for ch in ('‑', '–', '—', '‒'):
        text = text.replace(ch, '-')
    return text

def token_f1(pred: str, gold: str) -> float:
    pred_tokens = _normalize_hyphens(pred).strip().split()
    gold_tokens = _normalize_hyphens(gold).strip().split()
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = sum((min(pred_tokens.count(w), gold_tokens.count(w)) for w in set(pred_tokens)))
    precision = common / len(pred_tokens)
    recall    = common / len(gold_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def context_overlap_score(answer: str, context: str) -> float:
    answer_words  = set(answer.split())
    context_words = set(context.split())
    if not answer_words:
        return 0.0
    return len(answer_words & context_words) / len(answer_words)

def semantic_similarity(answer: str, gold: str) -> float:
    if not answer.strip() or not gold.strip():
        return 0.0
    vecs = embeddings.embed_documents([answer, gold])
    a, b = np.array(vecs[0]), np.array(vecs[1])
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0

# ── Tiny eval set (2 questions per LLM to keep it fast) ──────────────────────
MINI_EVAL = [
    {
        "question": "ما هي طائرة F-35 الحربية وما مميزاتها؟",
        "gold":     "F-35",
        "context":  "الطائرة F-35 هي طائرة حربية متقدمة تعمل على نظام الطيران الخامس وهي من تصميم شركة لوكهيد مارتن الأمريكية",
    },
    {
        "question": "What is the Samurai philosophy?",
        "gold":     "live in the moment, serve your master with all your strength",
        "context":  "The samurai philosophy is to live in the moment, serve your master with all your strength, and die at the peak of your glory.",
    },
]

# ── Run comparison ────────────────────────────────────────────────────────────
EVAL_LLMS = {
    "gpt-oss-120b (primary)":   llm_primary,
    "llama-3.1-8b (secondary)": llm_secondary,
}

summary_rows = []

for llm_label, llm_obj in EVAL_LLMS.items():
    print(f"\n--- Evaluating: {llm_label} ---")
    rows = []

    for item in MINI_EVAL:
        q, gold, ctx = item["question"], item["gold"], item["context"]

        prompt = (
            f"Answer based only on the context below.\n\nContext:\n{ctx}\n\nQuestion: {q}"
        )
        t0 = time.time()
        raw = llm_obj.invoke(prompt)
        latency = (time.time() - t0) * 1000
        answer = raw.content if hasattr(raw, "content") else str(raw)

        tf1  = round(token_f1(answer, gold), 3)
        sem  = round(semantic_similarity(answer, gold), 3)
        ovlp = round(context_overlap_score(answer, ctx), 3)

        rows.append({
            "token_f1": tf1, "semantic_sim": sem,
            "context_overlap": ovlp, "latency_ms": round(latency, 1),
        })
        print(f"  Q:       {q[:60]}")
        print(f"  Answer:  {answer[:100]}")
        print(f"  Gold:    {gold}")
        print(f"  Token F1={tf1}  SemanticSim={sem}  CtxOverlap={ovlp}  Latency={latency:.0f}ms")

    n = len(rows)
    summary_rows.append({
        "LLM":                 llm_label,
        "Avg Token F1":        round(sum(r["token_f1"]        for r in rows) / n, 3),
        "Avg Semantic Sim":    round(sum(r["semantic_sim"]    for r in rows) / n, 3),
        "Avg Context Overlap": round(sum(r["context_overlap"] for r in rows) / n, 3),
        "Avg Latency (ms)":    round(sum(r["latency_ms"]      for r in rows) / n, 1),
        "N evaluated":         n,
    })

df = pd.DataFrame(summary_rows).set_index("LLM")
print("\n=== 2.10 LLM Comparison — Three Metrics ===")
print(df.to_string())
print("\nAll cells verified OK.")
