import streamlit as st
import os
import tempfile
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

st.set_page_config(
    page_title="AI Medical Report Analyzer",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 AI Medical Report Analyzer")
st.markdown("Upload a medical report and ask questions about it in plain English.")


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )


@st.cache_resource
def load_llm():
    return ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )


def process_file(uploaded_file, embeddings):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                     delete=False, encoding="utf-8") as f:
        content = uploaded_file.read().decode("utf-8")
        f.write(content)
        tmp_path = f.name

    loader = TextLoader(tmp_path, encoding="utf-8")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(documents)
    vector_store = FAISS.from_documents(chunks, embeddings)
    os.unlink(tmp_path)
    return vector_store, len(chunks)


def build_rag_chain(vector_store, llm):
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    prompt = ChatPromptTemplate.from_template("""
You are an expert medical report analyzer.
Answer the question based ONLY on the provided medical report context.
If the information is not in the context, say "This information is not found in the report."
Highlight abnormal values clearly. Be precise and clinical.

MEDICAL REPORT CONTEXT:
{context}

PATIENT QUESTION:
{question}

YOUR ANALYSIS:
""")

    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


# Sidebar
with st.sidebar:
    st.header("Upload Report")
    uploaded_file = st.file_uploader(
        "Choose a .txt medical report",
        type=["txt"],
        help="Upload your medical report as a .txt file"
    )
    if uploaded_file:
        st.success(f"Uploaded: {uploaded_file.name}")

# Main area
if uploaded_file is None:
    st.info("Please upload a medical report (.txt) from the sidebar to get started.")
    st.markdown("""
    **What you can ask:**
    - What are the abnormal values in this report?
    - What do the kidney function tests indicate?
    - Summarize the patient's overall health status
    - Is there any risk of cardiovascular disease?
    - What follow-up tests are recommended?
    """)

else:
    embeddings = load_embeddings()
    llm = load_llm()

    with st.spinner("Processing your medical report..."):
        vector_store, num_chunks = process_file(uploaded_file, embeddings)
        rag_chain = build_rag_chain(vector_store, llm)

    st.success(f"Report processed into {num_chunks} chunks. Ready to answer questions!")

    st.markdown("### Try these questions:")
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Abnormal values?"):
            st.session_state.query = "What are all the abnormal values in this report?"

    with col2:
        if st.button("Kidney function?"):
            st.session_state.query = "What do the kidney function test results indicate?"

    with col3:
        if st.button("Overall summary?"):
            st.session_state.query = "Summarize the overall health status of the patient."

    query = st.text_input(
        "Or type your own question:",
        value=st.session_state.get("query", ""),
        placeholder="e.g. Is the patient at risk for diabetes?"
    )

    if query:
        with st.spinner("Analyzing report..."):
            answer = rag_chain.invoke(query)

        st.markdown("### Analysis")
        st.markdown(answer)

        st.session_state.query = ""