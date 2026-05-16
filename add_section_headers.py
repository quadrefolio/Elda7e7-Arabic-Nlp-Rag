"""
Add missing ## 2.X section headers to m3.ipynb.

Sections added:
  2.1 - Data Ingestion & Arabic Preprocessing
  2.2 - Chunking Strategy
  2.3 - Embedding & Vector Store
  2.4 - Multi-turn Memory Management
  2.5 - Prompt Engineering & RAG Chain
  2.9 - LLM Requirements
  2.11 - Streamlit Interface (appended at end)
"""
import json

with open("m3.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)


def mk_md(lines):
    return {"cell_type": "markdown", "metadata": {}, "source": [lines]}


H21 = (
    "## 2.1 - Data Ingestion & Arabic Preprocessing\n"
    "\n"
    "Load timestamped transcripts, map video IDs from QA CSVs, and apply the full "
    "CAMeL Tools normalisation pipeline: Unicode normalisation, Alef normalisation "
    "(ar/iz/aa -> a), Teh Marbuta normalisation, diacritic removal, and tatweel removal. "
    "All chunks are normalised at index time so query and document representations "
    "share the same canonical form."
)

H22 = (
    "## 2.2 - Chunking Strategy\n"
    "\n"
    "Transcripts are split into overlapping sliding-window chunks of timestamped rows. "
    "`chunk_size` and `overlap` are tuned empirically: smaller chunks improve retrieval "
    "precision; overlap prevents answer spans from being cut across chunk boundaries. "
    "Each chunk carries `video_id`, `video_title`, and `start_ts`/`end_ts` metadata "
    "for source attribution."
)

H23 = (
    "## 2.3 - Embedding & Vector Store\n"
    "\n"
    "Chunks are encoded with `Qwen/Qwen3-Embedding-0.6B` (multilingual, Arabic-aware, "
    "cached locally). Embeddings are indexed in a FAISS flat store. "
    "Cosine similarity search is used for both retrieval and OOD detection."
)

H24 = (
    "## 2.4 - Multi-turn Memory Management\n"
    "\n"
    "Four memory strategies maintain conversation context across turns without unbounded growth:\n"
    "\n"
    "| Strategy | Behaviour |\n"
    "|---|---|\n"
    "| **buffer** | Full history, every turn kept |\n"
    "| **window** | Sliding window, only last k Q&A pairs |\n"
    "| **truncate** | Hard cap, oldest turns dropped when over k pairs |\n"
    "| **summary** | Compress old turns into a running summary; keep last k raw turns |"
)

H25 = (
    "## 2.5 - Prompt Engineering & RAG Chain\n"
    "\n"
    "Three prompt variants are implemented and compared:\n"
    "\n"
    "| Variant | Language | Grounding instructions |\n"
    "|---|---|---|\n"
    "| `system_ar` | Arabic | Explicit rules: history-first, context-second, admit unknown |\n"
    "| `system_en` | English | Same rules in English |\n"
    "| `minimal` | Any | Context only, no grounding rules (hallucination baseline) |\n"
    "\n"
    "The RAG chain: retriever -> prompt -> LLM -> StrOutputParser, "
    "wrapped in RunnableWithMessageHistory to inject the selected memory strategy."
)

H29 = (
    "## 2.9 - LLM Requirements\n"
    "\n"
    "| Requirement | Implementation |\n"
    "|---|---|\n"
    "| API-based LLMs only | Both models served via the Groq API (ChatGroq) - no local inference |\n"
    "| Free-tier models | `llama-3.1-8b-instant` and `openai/gpt-oss-120b` on Groq free tier |\n"
    "| Arabic + English responses | System prompt: Reply in the same language as the question; "
    "Arabic prompt variant with dialect-aware instructions; OOD rejection in both languages |"
)

H211 = (
    "## 2.11 - Streamlit Interface\n"
    "\n"
    "A fully functional multi-turn RAG chatbot implemented in `streamlit_app.py`.\n"
    "\n"
    "**Launch:**\n"
    "```bash\n"
    "streamlit run streamlit_app.py\n"
    "```\n"
    "\n"
    "**Features:**\n"
    "\n"
    "| Feature | Implementation |\n"
    "|---|---|\n"
    "| Multi-turn interaction | RunnableWithMessageHistory + st.session_state.messages |\n"
    "| Arabic and English input | st.chat_input accepts both; prompt auto-detects language |\n"
    "| OOD rejection | Cosine threshold gate fires before any LLM call |\n"
    "| Retrieved context display | Expandable chunks shown per query in the right panel |\n"
    "| Request logs | JSON log panel: OOD score, threshold, rejection flag, errors |\n"
    "| Model and prompt selection | Sidebar dropdowns: LLM, prompt style, memory strategy |\n"
    "| Reset conversation | Button clears messages and logs |\n"
    "\n"
    "The app reuses all components built in this notebook "
    "(embeddings, FAISS, OOD gate, prompt templates, LangChain chain) via `@st.cache_resource`."
)

INSERTIONS = [
    ("transcripts_df = build_transcripts_df", mk_md(H21)),
    ("### Determining Chunk Size/Overlap",    mk_md(H22)),
    ("### Embed and store chunk embeddings",  mk_md(H23)),
    ("### --- Session history store ---",     mk_md(H24)),
    ("### Prompt variants",                   mk_md(H25)),
    ("### Loading LLMs",                      mk_md(H29)),
]

inserted = []
for anchor, new_cell in INSERTIONS:
    for i, cell in enumerate(nb["cells"]):
        src = "".join(cell.get("source", []))
        if anchor in src:
            prev_src = "".join(nb["cells"][i - 1].get("source", [])) if i > 0 else ""
            if prev_src.strip().startswith("## 2."):
                print(f"SKIP (already has header): {anchor[:55]}")
                break
            nb["cells"].insert(i, new_cell)
            inserted.append(anchor[:55])
            break
    else:
        print(f"WARNING: anchor not found: {anchor[:55]}")

# Append 2.11 only if not already present
last_src = "".join(nb["cells"][-1].get("source", []))
if "2.11" not in last_src:
    nb["cells"].append(mk_md(H211))
    inserted.append("2.11 appended at end")

with open("m3.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

print(f"\nInserted {len(inserted)} cells:")
for s in inserted:
    print(f"  + {s}")
print(f"Notebook now has {len(nb['cells'])} cells.")
