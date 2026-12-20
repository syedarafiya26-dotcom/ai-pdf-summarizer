import os
import fitz  # PyMuPDF
import streamlit as st
from dotenv import load_dotenv
from google import genai
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

st.set_page_config(page_title="AI PDF Summarizer", page_icon="📄", layout="wide")
st.title("📄 Lengthy PDF Summarizer & Q&A")

def get_client():
    api_key = ""
    if "GOOGLE_API_KEY" in st.secrets:
        api_key = st.secrets["GOOGLE_API_KEY"].strip()
    elif os.getenv("GOOGLE_API_KEY"):
        api_key = os.getenv("GOOGLE_API_KEY").strip()
    if not api_key:
        st.error("GOOGLE_API_KEY not found.")
        st.stop()
    return genai.Client(api_key=api_key)

def extract_text(uploaded_file):
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    full_text = []
    for page_num, page in enumerate(doc):
        text = page.get_text("text")
        if text.strip():
            full_text.append(f"[Page {page_num + 1}]\n{text}")
    return "\n\n".join(full_text)

def chunk_text(text: str, chunk_size: int = 8000, chunk_overlap: int = 500):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_text(text)

def generate_text(client, prompt: str) -> str:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )
    return response.text

with st.sidebar:
    st.header("Settings")
    style = st.selectbox("Summary Style", ["Comprehensive Executive Summary", "Concise Bullet Points", "Key Takeaways & Action Items"])
    chunk_size = st.slider("Chunk Size (characters)", 4000, 16000, 8000, step=1000)

uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])

# Save PDF text in memory when a new file is uploaded
if uploaded_file:
    if st.session_state.get("current_file") != uploaded_file.name:
        with st.spinner("Reading PDF..."):
            st.session_state.pdf_text = extract_text(uploaded_file)
            st.session_state.current_file = uploaded_file.name
            st.session_state.summary = ""
            st.session_state.messages = []

    if st.button("Generate Summary", type="primary"):
        client = get_client()
        raw_text = st.session_state.pdf_text
        if not raw_text.strip():
            st.warning("No readable text found in this PDF.")
            st.stop()

        chunks = chunk_text(raw_text, chunk_size=chunk_size)
        st.info(f"Extracted {len(raw_text):,} characters across {len(chunks)} chunks.")

        if len(chunks) == 1:
            with st.spinner("Generating summary..."):
                prompt = f"Provide a {style} of the following document:\n\n{chunks[0]}"
                st.session_state.summary = generate_text(client, prompt)
        else:
            progress_bar = st.progress(0, text="Analyzing document sections...")
            chunk_summaries = []
            for i, chunk in enumerate(chunks):
                map_prompt = f"Summarize the key facts, numbers, and main points from this section of a larger document. Keep it concise:\n\n{chunk}"
                chunk_summaries.append(generate_text(client, map_prompt))
                progress_bar.progress((i + 1) / len(chunks), text=f"Analyzed section {i + 1} of {len(chunks)}")

            with st.spinner("Combining sections into final summary..."):
                combined = "\n\n---\n\n".join(chunk_summaries)
                reduce_prompt = f"Combine these section summaries into a cohesive {style}:\n\n{combined}"
                st.session_state.summary = generate_text(client, reduce_prompt)

    # Display summary if generated
    if st.session_state.get("summary"):
        st.subheader("Summary")
        st.markdown(st.session_state.summary)
        st.download_button("Download Summary (.txt)", st.session_state.summary, file_name="summary.txt")

    # --- NEW: Q&A Section ---
    st.divider()
    st.subheader("💬 Ask Questions About This PDF")

    for msg in st.session_state.get("messages", []):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_question := st.chat_input("Ask anything about your PDF..."):
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("Searching PDF for answer..."):
                client = get_client()
                qa_prompt = f"Answer the question based ONLY on the PDF text below. Mention page numbers if helpful.\n\nPDF Text:\n{st.session_state.pdf_text[:250000]}\n\nQuestion: {user_question}"
                answer = generate_text(client, qa_prompt)
                st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
