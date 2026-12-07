"""Streamlit UI for PathVQA RAG.

Run:  streamlit run app/streamlit_app.py
Needs: data built by scripts 01 and 02, and Ollama running with the qwen3 models pulled.
"""
import json

import streamlit as st
from PIL import Image

from pathrag import config, llm
from pathrag.rag import PathRAG

st.set_page_config(page_title="PathVQA RAG", layout="wide")

DISCLAIMER = ("**Research / education prototype, not a medical device.** Output is generated only from "
              "descriptions of *similar* textbook cases. It is **not** a diagnosis of the query image and "
              "must not be used for clinical decisions.")


@st.cache_resource(show_spinner="Loading PLIP and Milvus ...")
def get_rag() -> PathRAG:
    return PathRAG()


@st.cache_data
def get_test_records():
    return json.loads(config.TEST_QA.read_text())


def show_hits(hits):
    st.subheader(f"Similar cases (top {len(hits)})")
    cols = st.columns(5)
    for i, h in enumerate(hits):
        with cols[i % 5]:
            st.image(str(config.DATA_DIR / h["image_path"]), width="stretch")
            st.caption(f"Case {i + 1} · cosine {h['score']:.3f}")
            with st.expander("Description"):
                st.write(h["description"])


def show_answer(res, mode: str):
    if res.low_similarity:
        st.warning(f"⚠️ Weak match: the best similarity ({res.hits[0]['score']:.3f}) is below the "
                   f"threshold {res.threshold:.3f}. The retrieved cases may be unrelated to your query."
                   if res.hits else "⚠️ No similar cases retrieved.")
    if res.abstained:
        st.info("🛑 **Not found.** The similar cases do not clearly support an answer, so the system declines "
                "to answer rather than guess. Review the similar cases below yourself.")
    else:
        st.success(f"**{'Answer' if mode == 'ask' else 'Findings reported in similar cases'}:**\n\n{res.answer}")
        st.caption("Based only on the retrieved cases shown below. Not a diagnosis.")


# ---------------- sidebar ----------------
st.sidebar.title("Settings")
installed = llm.installed_models()
model_options = [m for m in config.LLM_MODELS if not installed or m in installed] or config.LLM_MODELS
model = st.sidebar.selectbox("LLM (Ollama)", model_options, help="qwen3:4b-instruct is faster; qwen3:8b is larger")
k = st.sidebar.radio("Top-k similar cases", config.TOP_K_OPTIONS, horizontal=True)
st.sidebar.markdown(f"**Vector DB:** Milvus Lite · `{config.COLLECTION}` · {config.MILVUS_INDEX} · cosine")
st.sidebar.markdown("**Embedder:** PLIP (`vinid/plip`), 512-d, image + text in one space")
if not installed:
    st.sidebar.error("Ollama is not reachable. Start it with `ollama serve`.")

st.title("🔬 PathVQA RAG: similar-case retrieval for pathology images")
st.error(DISCLAIMER)

try:
    rag = get_rag()
except Exception as e:  # most common cause: another process (e.g. the eval script) holds the Milvus Lite file lock
    st.error(f"Could not open the Milvus Lite database `{config.MILVUS_DB}`: {e}\n\n"
             "Milvus Lite allows one process per DB file: stop other scripts using it, or run "
             "`python scripts/02_build_index.py` if the DB has not been built yet.")
    st.stop()
tab_img, tab_txt = st.tabs(["🖼️ Image query", "🔤 Text query"])

# ---------------- image query ----------------
with tab_img:
    src = st.radio("Image source", ["Pick a held-out test image", "Upload an image"], horizontal=True)
    query_img, test_rec = None, None
    if src == "Upload an image":
        up = st.file_uploader("Pathology image", type=["jpg", "jpeg", "png"])
        if up:
            query_img = Image.open(up).convert("RGB")
    else:
        test = get_test_records()
        idx = st.number_input(f"Test image index (0-{len(test) - 1})", 0, len(test) - 1, 0)
        test_rec = test[idx]
        query_img = Image.open(config.DATA_DIR / test_rec["image_path"]).convert("RGB")

    if query_img is not None:
        c1, c2 = st.columns([1, 2])
        with c1:
            st.image(query_img, caption="Query image", width="stretch")
        with c2:
            if test_rec:
                with st.expander("Ground-truth QA for this test image (held out, never in the DB; demo only)"):
                    for qa in test_rec["qa"]:
                        st.write(f"- {qa['question']} → **{qa['answer']}**")
                    if test_rec.get("near_dup_in_train"):
                        st.warning("Near-duplicate of a train image (excluded from evaluation).")
            mode = st.radio("Task", ["Describe from similar cases", "Ask a question"], key="img_mode")
            question = st.text_input("Question about the image", key="img_q",
                                     placeholder="e.g. what organ is this? / is there necrosis?") \
                if mode == "Ask a question" else None
            go = st.button("Run", key="img_go", type="primary")

        if go:
            with st.spinner("Retrieving similar cases ..."):
                hits = rag.retrieve_by_image(query_img, k)
            with st.spinner(f"Generating with {model} ..."):
                if mode == "Ask a question" and question:
                    res = rag.ask(hits, question, model, kind="image")
                    show_answer(res, "ask")
                else:
                    res = rag.describe(hits, model, kind="image")
                    show_answer(res, "describe")
            show_hits(hits)

# ---------------- text query ----------------
with tab_txt:
    text = st.text_input("Describe what you are looking for", placeholder="e.g. liver cirrhosis with nodules")
    space = st.radio("Search against", ["Images (text → image, cross-modal)", "Descriptions (text → text)"],
                     horizontal=True)
    t_mode = st.radio("Task", ["Describe from similar cases", "Ask a question"], key="txt_mode", horizontal=True)
    t_question = st.text_input("Question", key="txt_q") if t_mode == "Ask a question" else None
    if st.button("Search", key="txt_go", type="primary") and text:
        field, kind = ("image_vec", "text->image") if space.startswith("Images") else ("text_vec", "text->text")
        with st.spinner("Retrieving ..."):
            hits = rag.retrieve_by_text(text, k, field)
        with st.spinner(f"Generating with {model} ..."):
            if t_mode == "Ask a question" and t_question:
                show_answer(rag.ask(hits, t_question, model, kind=kind), "ask")
            else:
                show_answer(rag.describe(hits, model, kind=kind, user_query=text), "describe")
        show_hits(hits)
