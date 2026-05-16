"""
demo.py -- Arabic RAG Chatbot Demo

Runs a 9-turn scenario showcasing:
  - Arabic and English responses
  - Multi-turn memory (summary strategy)
  - Memory-reference bypass (OOD gate skipped for history questions)
  - OOD rejection in both languages
  - Cross-episode retrieval across 3 topics

Output files:
  demo_log.txt  -- human-readable conversation transcript
  demo_log.json -- structured log for evaluation
"""
import os, sys, re, time, json
sys.stdout.reconfigure(encoding="utf-8")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from datetime import datetime
from pathlib import Path

import pandas as pd
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from camel_tools.utils.dediac import dediac_ar
from camel_tools.utils.normalize import (
    normalize_alef_ar, normalize_teh_marbuta_ar, normalize_unicode,
)

# ── Config ────────────────────────────────────────────────────────────────────
GROQ_API_KEY   = "YOUR_GROQ_API_KEY_HERE"
DATA_DIR       = Path(".")
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
LLM_MODEL      = "llama-3.1-8b-instant"
OOD_THRESHOLD  = 0.25
CHUNK_SIZE     = 10
OVERLAP        = 2
DEMO_EPISODES  = {"IxsJEffQAZA", "3AwL93uolIA", "gv5hDK2YQfA"}  # F-35, Samurai, Taj Mahal

# ── Arabic normalisation ──────────────────────────────────────────────────────
def _normalize(text: str) -> str:
    text = normalize_unicode(text)
    text = normalize_alef_ar(text)
    text = normalize_teh_marbuta_ar(text)
    text = dediac_ar(text)
    return text.replace("ـ", "")

# ── Transcript loading & chunking ─────────────────────────────────────────────
def _parse_transcript(path: Path):
    rows, cur_ts, cur_parts = [], None, []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = re.match(r"^(\d+(?:\.\d+)?)\s*:\s*(.*)", line)
            if m:
                if cur_ts is not None:
                    rows.append((cur_ts, " ".join(cur_parts).strip()))
                cur_ts, cur_parts = float(m.group(1)), [m.group(2).strip()]
            elif cur_ts is not None:
                cur_parts.append(line)
    if cur_ts is not None:
        rows.append((cur_ts, " ".join(cur_parts).strip()))
    return rows

def _build_video_id_map(qa_dir: Path) -> dict:
    vid_map = {}
    for f in sorted(qa_dir.iterdir()):
        if f.suffix != ".csv":
            continue
        df = pd.read_csv(f, nrows=1)
        title = str(df.iloc[0]["video_title"]).replace(" | ", "  ").strip()
        vid_map[title] = str(df.iloc[0]["video_id"])
    return vid_map

def build_chunks(transcripts_dir: Path, qa_dir: Path, episode_ids: set) -> list:
    vid_map = _build_video_id_map(qa_dir)
    stride  = CHUNK_SIZE - OVERLAP
    docs    = []
    for f in sorted(transcripts_dir.iterdir()):
        if f.suffix != ".txt":
            continue
        title  = f.stem
        vid_id = vid_map.get(title)
        if vid_id not in episode_ids:
            continue
        rows = _parse_transcript(f)
        for start in range(0, len(rows), stride):
            window = rows[start : start + CHUNK_SIZE]
            if not window:
                break
            text = _normalize(" ".join(r[1] for r in window))
            docs.append(Document(
                page_content=text,
                metadata={
                    "video_id":    vid_id,
                    "video_title": title,
                    "start_ts":    float(window[0][0]),
                    "end_ts":      float(window[-1][0]),
                },
            ))
    return docs

# ── OOD detection ─────────────────────────────────────────────────────────────
MEMORY_PATTERNS = [
    "إجابتك", "قلته", "ذكرته", "ذكرت", "في أول", "في الإجابة",
    "ما قلته", "ما ذكرته", "ما أجبت", "في إجابة", "ما شرحته",
    "in your", "previous answer", "first answer", "your response",
    "earlier answer", "you told me", "you said", "earlier answers",
]

def check_ood(query: str, vector_store) -> tuple[bool, float, bool]:
    """Returns (is_ood, score, memory_bypass)."""
    q_lower = query.lower()
    if any(p in q_lower for p in MEMORY_PATTERNS):
        return False, -1.0, True
    results = vector_store.similarity_search_with_relevance_scores(query, k=1)
    score = max(0.0, float(results[0][1])) if results else 0.0
    return score < OOD_THRESHOLD, score, False

# ── RAG chain ─────────────────────────────────────────────────────────────────
PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant that answers questions based on the retrieved "
        "transcript context and the conversation history.\n\n"
        "Answer rules:\n"
        "1. If the question refers to a previous answer (e.g. 'what you just said', "
        "'in your first answer'), use the conversation history ONLY.\n"
        "2. If the question requires information from the video, use only the retrieved context.\n"
        "3. If the answer is not found in either, say so clearly.\n\n"
        "Reply in the same language as the question.\n\n"
        "Retrieved context:\n{context}",
    ),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

def format_docs(docs) -> str:
    return "\n\n".join(
        f"[{d.metadata['video_title']} | ts={d.metadata['start_ts']:.1f}-{d.metadata['end_ts']:.1f}]\n"
        f"{d.page_content}"
        for d in docs
    )

# ── Summary memory strategy ───────────────────────────────────────────────────
SUMMARY_STORE: dict[str, dict] = {}

def get_summary_history(session_id: str, llm, k: int = 4) -> ChatMessageHistory:
    if session_id not in SUMMARY_STORE:
        SUMMARY_STORE[session_id] = {"hist": ChatMessageHistory(), "summary": ""}
    entry = SUMMARY_STORE[session_id]
    hist  = entry["hist"]
    if len(hist.messages) > k * 2:
        to_summarize = hist.messages[: -(k * 2)]
        recent       = hist.messages[-(k * 2):]
        text = "\n".join(
            f"{'User' if m.type == 'human' else 'Assistant'}: {m.content}"
            for m in to_summarize
        )
        resp = llm.invoke(
            f"Summarize this conversation briefly in the same language it was conducted in:\n{text}"
        )
        entry["summary"] = resp.content
        hist.messages    = recent
    if entry["summary"]:
        hist.messages = [
            SystemMessage(content=f"Previous conversation summary: {entry['summary']}")
        ] + hist.messages
    return hist

# ── Rejection messages ────────────────────────────────────────────────────────
def rejection_msg(query: str) -> str:
    arabic_chars = sum(1 for c in query if "؀" <= c <= "ۿ")
    is_arabic    = arabic_chars > max(1, len(query)) * 0.2
    if is_arabic:
        return (
            "عذرًا، سؤالك خارج نطاق محتوى الفيديوهات المتاحة. "
            "يمكنني فقط الإجابة على أسئلة تتعلق بمقاطع الفيديو الثلاثة: "
            "أعظم طائرة حربية، الساموراي، وتاج محل."
        )
    return (
        "Sorry, your question is out of scope of the available video content. "
        "I can only answer questions related to the three selected episodes: "
        "The Greatest Warplane (F-35), Samurai, and Taj Mahal."
    )

# ── Demo turns ────────────────────────────────────────────────────────────────
DEMO_TURNS = [
    {
        "turn": 1,
        "lang": "Arabic",
        "question": "ما هي طائرة F-35 وما الشركة التي صنعتها؟",
        "note": "Arabic RAG — retrieval + Arabic answer",
    },
    {
        "turn": 2,
        "lang": "Arabic",
        "question": "ما هي أبرز مميزاتها العسكرية؟",
        "note": "Multi-turn follow-up (no need to repeat 'F-35')",
    },
    {
        "turn": 3,
        "lang": "Arabic",
        "question": "ما الذي قلته في إجابتك الأولى عن الطائرة؟",
        "note": "Memory-reference bypass — answered from history, not retrieval",
    },
    {
        "turn": 4,
        "lang": "English",
        "question": "What is the Samurai philosophy of life and death?",
        "note": "Language switch + cross-episode retrieval (Samurai)",
    },
    {
        "turn": 5,
        "lang": "English",
        "question": "How did this philosophy influence their loyalty to their lord?",
        "note": "Multi-turn follow-up in English",
    },
    {
        "turn": 6,
        "lang": "English",
        "question": "What is the capital of France?",
        "note": "OOD rejection — English rejection message",
    },
    {
        "turn": 7,
        "lang": "Arabic",
        "question": "من هو مخترع الهاتف؟",
        "note": "OOD rejection — Arabic rejection message",
    },
    {
        "turn": 8,
        "lang": "Arabic",
        "question": "لماذا بُني تاج محل ومن أمر ببنائه؟",
        "note": "Recovery + cross-episode (Taj Mahal)",
    },
    {
        "turn": 9,
        "lang": "English",
        "question": "What did you tell me about the Samurai in your earlier answers?",
        "note": "Long-range memory recall across the full session",
    },
]

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("ARABIC RAG CHATBOT — DEMO")
    print("=" * 60)

    # Build environment
    print("\n[1/4] Loading embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print("[2/4] Building chunks and FAISS index...")
    chunks       = build_chunks(DATA_DIR / "Transcripts", DATA_DIR / "QA", DEMO_EPISODES)
    vector_store = FAISS.from_documents(chunks, embeddings)
    retriever    = vector_store.as_retriever(search_kwargs={"k": 4})
    print(f"       {len(chunks)} chunks indexed.")

    print("[3/4] Connecting to LLM...")
    llm = ChatGroq(model=LLM_MODEL, api_key=GROQ_API_KEY, temperature=0.1)

    print("[4/4] Building RAG chain (summary memory)...")
    rag = (
        RunnablePassthrough.assign(context=lambda x: format_docs(retriever.invoke(x["question"])))
        | PROMPT
        | llm
    )
    chain = RunnableWithMessageHistory(
        rag,
        lambda sid: get_summary_history(sid, llm),
        input_messages_key="question",
        history_messages_key="history",
    ) | StrOutputParser()

    SESSION_ID = "demo_session"
    log_entries = []

    print("\n" + "=" * 60)
    print("RUNNING DEMO CONVERSATION")
    print("=" * 60)

    for turn_info in DEMO_TURNS:
        turn     = turn_info["turn"]
        question = turn_info["question"]
        note     = turn_info["note"]

        print(f"\n--- Turn {turn} [{turn_info['lang']}] ---")
        print(f"Q: {question}")

        is_ood, ood_score, mem_bypass = check_ood(question, vector_store)

        # Retrieve chunks for logging (even if OOD, to show score)
        retrieved_chunks = []
        if not is_ood:
            docs = retriever.invoke(question)
            retrieved_chunks = [
                {
                    "video_title": d.metadata["video_title"],
                    "start_ts":    d.metadata["start_ts"],
                    "end_ts":      d.metadata["end_ts"],
                    "preview":     d.page_content[:120],
                }
                for d in docs
            ]

        t0 = time.time()
        if is_ood:
            answer = rejection_msg(question)
        else:
            try:
                answer = chain.invoke(
                    {"question": question},
                    config={"configurable": {"session_id": SESSION_ID}},
                )
            except Exception as exc:
                answer = f"[ERROR: {exc}]"
        latency = round((time.time() - t0) * 1000, 1)

        # Print to console
        if mem_bypass:
            print(f"[OOD Score: memory-reference bypass]")
        elif is_ood:
            print(f"[OOD Score: {ood_score:.3f} — REJECTED]")
        else:
            print(f"[OOD Score: {ood_score:.3f} — in-domain | {len(retrieved_chunks)} chunks retrieved]")
        print(f"A: {answer}")
        print(f"[Latency: {latency}ms | Note: {note}]")

        log_entries.append({
            "turn":             turn,
            "language":         turn_info["lang"],
            "question":         question,
            "note":             note,
            "ood_score":        ood_score,
            "memory_bypass":    mem_bypass,
            "rejected":         is_ood,
            "retrieved_chunks": retrieved_chunks,
            "answer":           answer,
            "latency_ms":       latency,
        })

    # ── Save logs ──────────────────────────────────────────────────────────────
    _save_txt_log(log_entries)
    _save_json_log(log_entries)
    print("\n" + "=" * 60)
    print("Demo complete. Logs saved: demo_log.txt | demo_log.json")
    print("=" * 60)


def _save_txt_log(entries: list):
    lines = []
    lines.append("=" * 65)
    lines.append("ARABIC RAG CHATBOT — DEMO CONVERSATION LOG")
    lines.append(f"Date    : {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Episodes: F-35 Warplane | Samurai | Taj Mahal")
    lines.append(f"Model   : {LLM_MODEL}  (Groq API, free tier)")
    lines.append(f"Memory  : summary strategy")
    lines.append(f"Embed.  : Qwen/Qwen3-Embedding-0.6B")
    lines.append(f"OOD thr.: {OOD_THRESHOLD}")
    lines.append("=" * 65)

    for e in entries:
        lines.append(f"\n{'─' * 65}")
        lines.append(f"Turn {e['turn']} [{e['language']}]  |  {e['note']}")
        lines.append(f"{'─' * 65}")
        lines.append(f"USER : {e['question']}")
        lines.append("")

        if e["memory_bypass"]:
            lines.append("[OOD gate] memory-reference bypass — answered from history")
        elif e["rejected"]:
            lines.append(f"[OOD gate] score={e['ood_score']:.3f} < {OOD_THRESHOLD} — REJECTED")
        else:
            lines.append(f"[OOD gate] score={e['ood_score']:.3f} — in-domain")
            if e["retrieved_chunks"]:
                lines.append(f"[Retrieved {len(e['retrieved_chunks'])} chunks]")
                for c in e["retrieved_chunks"]:
                    lines.append(
                        f"  • {c['video_title']} | ts={c['start_ts']:.1f}–{c['end_ts']:.1f}"
                    )

        lines.append("")
        lines.append(f"BOT  : {e['answer']}")
        lines.append(f"[Latency: {e['latency_ms']}ms]")

    lines.append(f"\n{'=' * 65}")
    lines.append("END OF DEMO LOG")
    lines.append("=" * 65)

    with open("demo_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _save_json_log(entries: list):
    payload = {
        "demo_metadata": {
            "date":             datetime.now().strftime("%Y-%m-%d %H:%M"),
            "episodes":         ["F-35 Warplane (IxsJEffQAZA)", "Samurai (3AwL93uolIA)", "Taj Mahal (gv5hDK2YQfA)"],
            "llm_model":        LLM_MODEL,
            "embedding_model":  EMBEDDING_MODEL,
            "memory_strategy":  "summary",
            "ood_threshold":    OOD_THRESHOLD,
            "total_turns":      len(entries),
            "ood_rejected":     sum(1 for e in entries if e["rejected"]),
            "memory_bypasses":  sum(1 for e in entries if e["memory_bypass"]),
        },
        "turns": entries,
    }
    with open("demo_log.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
