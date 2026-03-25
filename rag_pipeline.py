from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Step 1 - Load everything back from disk
print("=" * 50)
print("STEP 1: LOADING MODELS AND VECTOR STORE")
print("=" * 50)

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

vector_store = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

retriever = vector_store.as_retriever(search_kwargs={"k": 3})
print("Everything loaded!")

# Step 2 - Build the prompt template
print("\n" + "=" * 50)
print("STEP 2: BUILDING PROMPT TEMPLATE")
print("=" * 50)

prompt = ChatPromptTemplate.from_template("""
You are an expert medical report analyzer. 
Answer the question based ONLY on the provided medical report context below.
If the information is not in the context, say "This information is not found in the report."
Be precise, clinical, and highlight any abnormal values clearly.

MEDICAL REPORT CONTEXT:
{context}

PATIENT QUESTION:
{question}

YOUR ANALYSIS:
""")
print("Prompt template ready!")

# Step 3 - Build the RAG chain
print("\n" + "=" * 50)
print("STEP 3: BUILDING RAG CHAIN")
print("=" * 50)

def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
print("RAG chain built!")

# Step 4 - Ask medical questions!
print("\n" + "=" * 50)
print("STEP 4: QUERYING THE MEDICAL REPORT")
print("=" * 50)

questions = [
    "What are all the abnormal values in this report?",
    "What do the kidney function test results indicate?",
    "Summarize the overall health status of the patient.",
]

for question in questions:
    print(f"\nQ: {question}")
    print("-" * 40)
    answer = rag_chain.invoke(question)
    print(f"A: {answer}")
    print()