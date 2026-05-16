"""
Move 2.10 evaluation cells to the very bottom of m3.ipynb.
Removes any previously inserted cells first, then appends 5 cells:
  1. Markdown title: Metric Justification
  2. Markdown title: Semantic Similarity
  3. Code: semantic_similarity function
  4. Markdown title: LLM Comparison
  5. Code: LLM comparison loop + summary table
"""
import json

with open("m3.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)


def mk_md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": [src]}


def mk_code(src):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [src],
    }


# ── Remove any previously inserted cells ─────────────────────────────────────
FINGERPRINTS = [
    "2.10 Evaluation — Metric Justification",
    "def semantic_similarity",
    "llm_summary_df",
]

nb["cells"] = [
    cell for cell in nb["cells"]
    if not any(fp in "".join(cell.get("source", [])) for fp in FINGERPRINTS)
]

# ── Cell 1: Metric justification ─────────────────────────────────────────────
CELL_JUSTIFICATION_TITLE = mk_md(
    "## 2.10 — Metric Justification\n"
    "\n"
    "Three metrics covering the three required categories:\n"
    "\n"
    "| Required category | Metric | Justification |\n"
    "|---|---|---|\n"
    "| **Text generation quality** | **Token F1** | "
    "Measures lexical overlap (precision + recall over tokens) between the predicted answer and the gold answer. "
    "Language-agnostic — works for Arabic and English without a separate tokeniser. "
    "Standard metric for extractive/generative QA (SQuAD, TriviaQA). |\n"
    "| **Semantic correctness** | **Semantic Similarity (cosine)** | "
    "Cosine similarity between the `Qwen3-Embedding-0.6B` embeddings of the answer and the gold answer. "
    "Captures meaning-level agreement even when surface tokens differ (paraphrase, synonym, different word order). "
    "Uses the same multilingual model already in the pipeline — no extra dependency. |\n"
    "| **Grounding to retrieved context** | **Context Overlap** | "
    "Fraction of answer tokens that appear in the retrieved chunks. "
    "Directly measures whether the LLM grounds its answer in the corpus or hallucinates. "
    "Zero extra cost: reuses the context string the retriever already returns. |"
)

# ── Cell 2: Semantic similarity title ────────────────────────────────────────
CELL_SEMSIM_TITLE = mk_md("## 2.10 — Semantic Similarity Metric")

# ── Cell 3: Semantic similarity code ─────────────────────────────────────────
CELL_SEMSIM_CODE = mk_code(
    "import numpy as np\n"
    "\n"
    "def semantic_similarity(answer: str, gold: str) -> float:\n"
    "    \"\"\"Cosine similarity between answer and gold answer embeddings.\"\"\"\n"
    "    if not answer.strip() or not gold.strip():\n"
    "        return 0.0\n"
    "    vecs = embeddings.embed_documents([answer, gold])\n"
    "    a, b = np.array(vecs[0]), np.array(vecs[1])\n"
    "    denom = np.linalg.norm(a) * np.linalg.norm(b)\n"
    "    return float(np.dot(a, b) / denom) if denom > 0 else 0.0\n"
    "\n"
    "print('semantic_similarity ready.')\n"
)

# ── Cell 4: LLM comparison title ─────────────────────────────────────────────
CELL_LLMCMP_TITLE = mk_md(
    "## 2.10 — LLM Comparison\n"
    "\n"
    "Evaluate both LLMs (`gpt-oss-120b` and `llama-3.1-8b-instant`) on the same `eval_qa` set "
    "using all three metrics: Token F1, Semantic Similarity, and Context Overlap."
)

# ── Cell 5: LLM comparison code ──────────────────────────────────────────────
CELL_LLMCMP_CODE = mk_code(
    "import time\n"
    "\n"
    "EVAL_LLMS = {\n"
    "    'gpt-oss-120b (primary)':   llm_primary,\n"
    "    'llama-3.1-8b (secondary)': llm_secondary,\n"
    "}\n"
    "\n"
    "llm_eval_results = {}\n"
    "\n"
    "for llm_label, llm_obj in EVAL_LLMS.items():\n"
    "    print(f'\\n--- Evaluating: {llm_label} ---')\n"
    "    sid = f'llm_cmp_{llm_label}'\n"
    "    reset_session(sid)\n"
    "    c = build_chain(llm=llm_obj, memory_strategy='buffer', prompt=PROMPT_SYSTEM_EN)\n"
    "    rows = []\n"
    "\n"
    "    for _, row in eval_qa.iterrows():\n"
    "        q, gold = row['question'], row['gold']\n"
    "\n"
    "        if is_out_of_domain(q):\n"
    "            rows.append({\n"
    "                'question': q, 'gold': gold, 'answer': '[OOD-rejected]',\n"
    "                'token_f1': 0.0, 'semantic_sim': 0.0,\n"
    "                'context_overlap': 0.0, 'latency_ms': 0.0,\n"
    "            })\n"
    "            continue\n"
    "\n"
    "        ctx_text = format_docs(retriever.invoke(q))\n"
    "        t0 = time.time()\n"
    "        raw = c.invoke({'question': q}, config={'configurable': {'session_id': sid}})\n"
    "        latency = (time.time() - t0) * 1000\n"
    "        answer = raw.content if hasattr(raw, 'content') else str(raw)\n"
    "\n"
    "        rows.append({\n"
    "            'question':        q,\n"
    "            'gold':            gold,\n"
    "            'answer':          answer,\n"
    "            'token_f1':        round(token_f1(answer, gold), 3),\n"
    "            'semantic_sim':    round(semantic_similarity(answer, gold), 3),\n"
    "            'context_overlap': round(context_overlap_score(answer, ctx_text), 3),\n"
    "            'latency_ms':      round(latency, 1),\n"
    "        })\n"
    "        print(f'  [{llm_label}] Q: {q[:55]}...')\n"
    "\n"
    "    llm_eval_results[llm_label] = rows\n"
    "\n"
    "# ── Summary table ────────────────────────────────────────────────────────\n"
    "summary_rows = []\n"
    "for llm_label, rows in llm_eval_results.items():\n"
    "    valid = [r for r in rows if r['answer'] != '[OOD-rejected]']\n"
    "    n = max(len(valid), 1)\n"
    "    summary_rows.append({\n"
    "        'LLM':                 llm_label,\n"
    "        'Avg Token F1':        round(sum(r['token_f1']        for r in valid) / n, 3),\n"
    "        'Avg Semantic Sim':    round(sum(r['semantic_sim']    for r in valid) / n, 3),\n"
    "        'Avg Context Overlap': round(sum(r['context_overlap'] for r in valid) / n, 3),\n"
    "        'Avg Latency (ms)':    round(sum(r['latency_ms']      for r in valid) / n, 1),\n"
    "        'N evaluated':         len(valid),\n"
    "    })\n"
    "\n"
    "llm_summary_df = pd.DataFrame(summary_rows).set_index('LLM')\n"
    "print('\\n=== 2.10 LLM Comparison — Three Metrics ===')\n"
    "print(llm_summary_df.to_string())\n"
    "display(llm_summary_df)\n"
)

# ── Append all five cells at the very bottom ──────────────────────────────────
nb["cells"].extend([
    CELL_JUSTIFICATION_TITLE,
    CELL_SEMSIM_TITLE,
    CELL_SEMSIM_CODE,
    CELL_LLMCMP_TITLE,
    CELL_LLMCMP_CODE,
])

with open("m3.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"Done. Notebook now has {len(nb['cells'])} cells.")
print("Last 5 cells:")
for i, cell in enumerate(nb["cells"][-5:], len(nb["cells"]) - 4):
    preview = "".join(cell["source"])[:70].replace("\n", " ")
    print(f"  [{i}] {cell['cell_type']:8s} | {preview}")
