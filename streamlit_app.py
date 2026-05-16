import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from camel_tools.utils.dediac import dediac_ar
from camel_tools.utils.normalize import (
    normalize_alef_ar,
    normalize_teh_marbuta_ar,
    normalize_unicode,
)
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


APP_TITLE = "Arabic RAG Chatbot"
APP_SUBTITLE = "Multi-turn RAG over selected MS1 transcripts"
DATA_DIR = Path("Cleaned Dataset")
DEFAULT_EPISODES = ["IxsJEffQAZA", "3AwL93uolIA", "gv5hDK2YQfA"]
DEFAULT_MODEL = "llama-3.1-8b-instant"
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def remove_tatweel(text: str) -> str:
    return text.replace("ـ", "")


def camel_tools_normalize(text: str) -> str:
    normalized_text = normalize_unicode(text)
    normalized_text = normalize_alef_ar(normalized_text)
    normalized_text = normalize_teh_marbuta_ar(normalized_text)
    normalized_text = dediac_ar(normalized_text)
    return remove_tatweel(normalized_text)


def parse_transcript(filepath: Path):
    rows = []
    current_ts = None
    current_text_parts = []

    with filepath.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            match = re.match(r"^(\d+(?:\.\d+)?)\s*:\s*(.*)", line)
            if match:
                if current_ts is not None:
                    rows.append((current_ts, " ".join(current_text_parts).strip()))
                current_ts = float(match.group(1))
                current_text_parts = [match.group(2).strip()]
            elif current_ts is not None:
                current_text_parts.append(line)

    if current_ts is not None:
        rows.append((current_ts, " ".join(current_text_parts).strip()))
    return rows


def build_video_id_map(qa_dir: Path) -> dict[str, str]:
    video_id_map: dict[str, str] = {}
    for filename in sorted(qa_dir.iterdir()):
        if filename.suffix != ".csv":
            continue
        df = pd.read_csv(filename, nrows=1)
        row = df.iloc[0]
        normalized_title = str(row["video_title"]).replace(" | ", "  ").strip()
        video_id_map[normalized_title] = str(row["video_id"])
    return video_id_map


def build_transcripts_df(transcripts_dir: Path, qa_dir: Path) -> pd.DataFrame:
    video_id_map = build_video_id_map(qa_dir)
    all_rows = []

    for filename in sorted(transcripts_dir.iterdir()):
        if filename.suffix != ".txt":
            continue
        title = filename.stem
        video_id = video_id_map.get(title)
        for ts, text in parse_transcript(filename):
            all_rows.append(
                {
                    "video_id": video_id,
                    "video_title": title,
                    "timestamp": ts,
                    "transcript": text,
                }
            )

    return pd.DataFrame(
        all_rows,
        columns=["video_id", "video_title", "timestamp", "transcript"],
    )


def filter_episodes(df: pd.DataFrame, episode_ids: list[str]) -> pd.DataFrame:
    filtered = df[df["video_id"].isin(episode_ids)].copy()
    return filtered.reset_index(drop=True)


def build_chunks(df: pd.DataFrame, chunk_size: int = 10, overlap: int = 2) -> list[Document]:
    stride = max(1, chunk_size - overlap)
    docs: list[Document] = []

    for video_id, group in df.groupby("video_id", sort=False):
        group = group.reset_index(drop=True)
        if group.empty:
            continue

        video_title = group["video_title"].iloc[0]
        rows = group[["timestamp", "transcript"]].values

        for start in range(0, len(rows), stride):
            window = rows[start : start + chunk_size]
            if len(window) == 0:
                break

            text = camel_tools_normalize(" ".join(str(row[1]) for row in window))
            docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "video_id": video_id,
                        "video_title": video_title,
                        "start_ts": float(window[0][0]),
                        "end_ts": float(window[-1][0]),
                    },
                )
            )

    return docs


def format_docs(docs) -> str:
    return "\n\n".join(
        f"[Episode: {doc.metadata['video_title']} | ts={doc.metadata['start_ts']:.1f}-{doc.metadata['end_ts']:.1f}]\n{doc.page_content}"
        for doc in docs
    )


def get_api_key() -> str | None:
    return "YOUR_GROQ_API_KEY_HERE"


def build_prompt(prompt_name: str):
    if prompt_name == "arabic":
        return ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "أنت مساعد يجيب فقط اعتمادًا على السياق المسترجع وسجل المحادثة. إذا لم تجد الإجابة في السياق، قل بوضوح إن المعلومة غير موجودة. أجب بنفس لغة السؤال.\n\nالسياق:\n{context}",
                ),
                MessagesPlaceholder("history"),
                ("human", "{question}"),
            ]
        )

    if prompt_name == "minimal":
        return ChatPromptTemplate.from_messages(
            [
                ("system", "Context:\n{context}"),
                MessagesPlaceholder("history"),
                ("human", "{question}"),
            ]
        )

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You answer only from the retrieved context and the conversation history. If the answer is not present, say so clearly. Reply in the same language as the question.\n\nRetrieved context:\n{context}",
            ),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ]
    )


def build_llm(model_name: str, api_key: str) -> ChatGroq:
    return ChatGroq(model=model_name, api_key=api_key, temperature=0.1)


def normalize_session_history(history: ChatMessageHistory, memory_strategy: str, limit: int) -> ChatMessageHistory:
    if memory_strategy == "full":
        return history

    history.messages = history.messages[-(limit * 2) :]
    if memory_strategy == "summary" and history.messages:
        summary_text = "\n".join(f"{message.type}: {message.content}" for message in history.messages[:-2])
        if summary_text:
            history.messages = [SystemMessage(content=f"Previous conversation summary: {summary_text}")] + history.messages[-2:]
    return history


@st.cache_resource(show_spinner=False)
def build_runtime(episodes: tuple[str, ...], embedding_model: str, api_key: str):
    transcripts_df = build_transcripts_df(DATA_DIR / "Transcripts", DATA_DIR / "QA")
    transcripts_df = filter_episodes(transcripts_df, list(episodes))
    chunks = build_chunks(transcripts_df)

    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    vector_store = FAISS.from_documents(chunks, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    message_stores: dict[str, ChatMessageHistory] = {}

    def get_history(session_id: str) -> ChatMessageHistory:
        if session_id not in message_stores:
            message_stores[session_id] = ChatMessageHistory()
        return message_stores[session_id]

    return {
        "transcripts_df": transcripts_df,
        "chunks": chunks,
        "vector_store": vector_store,
        "retriever": retriever,
        "get_history": get_history,
        "message_stores": message_stores,
        "api_key": api_key,
    }


def ood_score(vector_store, question: str) -> float:
    results = vector_store.similarity_search_with_relevance_scores(question, k=1)
    if not results:
        return 0.0
    return max(0.0, float(results[0][1]))


def looks_arabic(text: str) -> bool:
    arabic_chars = sum(1 for char in text if "\u0600" <= char <= "\u06FF")
    return arabic_chars > max(1, len(text)) * 0.2


def rejection_message(question: str) -> str:
    if looks_arabic(question):
        return "عذرًا، سؤالك خارج نطاق محتوى الفيديوهات المتاحة. يمكنني فقط الإجابة عن الأسئلة المرتبطة بالمقاطع المختارة."
    return "Sorry, your question is out of scope of the available video content. I can only answer questions related to the selected episodes."


def render_sidebar(runtime):
    st.sidebar.title("Settings")
    model_name = st.sidebar.selectbox(
        "LLM model",
        ["llama-3.1-8b-instant", "openai/gpt-oss-120b"],
        index=0,
    )
    prompt_variant = st.sidebar.selectbox("Prompt style", ["english", "arabic", "minimal"], index=0)
    memory_strategy = st.sidebar.selectbox("Memory strategy", ["full", "window", "truncate", "summary"], index=0)
    ood_threshold = st.sidebar.slider("OOD threshold", min_value=0.05, max_value=0.60, value=0.25, step=0.01)
    show_logs = st.sidebar.checkbox("Show retrieved chunks and logs", value=True)

    st.sidebar.caption(f"Episodes loaded: {runtime['transcripts_df']['video_title'].nunique()}")
    st.sidebar.caption(f"Chunks indexed: {len(runtime['chunks'])}")

    return {
        "model_name": model_name,
        "prompt_variant": prompt_variant,
        "memory_strategy": memory_strategy,
        "ood_threshold": ood_threshold,
        "show_logs": show_logs,
    }


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="💬", layout="wide")
    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    api_key = get_api_key()
    if not api_key:
        st.error("Set GROQ_API_KEY in your environment before launching the app.")
        st.stop()

    runtime = build_runtime(tuple(DEFAULT_EPISODES), DEFAULT_EMBEDDING_MODEL, api_key)
    settings = render_sidebar(runtime)

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "logs" not in st.session_state:
        st.session_state.logs = []

    col_chat, col_info = st.columns([2, 1], gap="large")

    with col_chat:
        st.subheader("Conversation")
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        user_prompt = st.chat_input("Ask about the selected episodes in Arabic or English")
        if user_prompt:
            st.session_state.messages.append({"role": "user", "content": user_prompt})

            score = ood_score(runtime["vector_store"], user_prompt)
            log_entry = {
                "question": user_prompt,
                "ood_score": round(score, 3),
                "threshold": settings["ood_threshold"],
                "rejected": score < settings["ood_threshold"],
            }

            if score < settings["ood_threshold"]:
                answer = rejection_message(user_prompt)
            else:
                prompt = build_prompt(settings["prompt_variant"])
                llm = build_llm(settings["model_name"], api_key)

                def get_history(session_id: str):
                    history = runtime["get_history"](session_id)
                    return normalize_session_history(history, settings["memory_strategy"], limit=4)

                rag = (
                    RunnablePassthrough.assign(context=lambda x: format_docs(runtime["retriever"].invoke(x["question"])))
                    | prompt
                    | llm
                )
                chain = RunnableWithMessageHistory(
                    rag,
                    get_history,
                    input_messages_key="question",
                    history_messages_key="history",
                ) | StrOutputParser()

                try:
                    answer = chain.invoke(
                        {"question": user_prompt},
                        config={"configurable": {"session_id": "streamlit"}},
                    )
                except Exception as exc:
                    answer = rejection_message(user_prompt)
                    log_entry["error"] = f"{type(exc).__name__}: {exc}"

            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.logs.append(log_entry)
            st.rerun()

    with col_info:
        st.subheader("Logs")
        if st.session_state.logs:
            st.json(st.session_state.logs[-10:])
        else:
            st.info("No requests yet.")

        if settings["show_logs"]:
            st.subheader("Retrieved context preview")
            if st.session_state.messages:
                last_user = next((m["content"] for m in reversed(st.session_state.messages) if m["role"] == "user"), None)
                if last_user:
                    docs = runtime["retriever"].invoke(last_user)
                    for i, doc in enumerate(docs, 1):
                        with st.expander(f"Chunk {i}: {doc.metadata.get('video_title', 'Unknown')}"):
                            st.write(doc.page_content)
                            st.caption(doc.metadata)

        if st.button("Reset conversation"):
            st.session_state.messages = []
            st.session_state.logs = []
            st.rerun()


if __name__ == "__main__":
    main()