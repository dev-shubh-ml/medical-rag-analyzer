from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

# Step 1 - Load and chunk (same as before)
print("=" * 50)
print("STEP 1: LOADING AND CHUNKING")
print("=" * 50)

loader = TextLoader("sample_report.txt", encoding="utf-8")
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", " "]
)
chunks = splitter.split_documents(documents)
print(f"Chunks ready: {len(chunks)}")

# Step 2 - Load embedding model (runs locally on your laptop)
print("\n" + "=" * 50)
print("STEP 2: LOADING EMBEDDING MODEL")
print("=" * 50)

print("Loading sentence-transformers model... (first time takes ~1 min to download)")
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)
print("Embedding model loaded!")

# Step 3 - Create FAISS vector store
print("\n" + "=" * 50)
print("STEP 3: CREATING FAISS VECTOR STORE")
print("=" * 50)

print("Embedding all 27 chunks and storing in FAISS...")
vector_store = FAISS.from_documents(chunks, embeddings)
print("Vector store created successfully!")

# Step 4 - Save to disk so we don't re-embed every time
vector_store.save_local("faiss_index")
print("Vector store saved to 'faiss_index' folder!")

# Step 5 - Test a similarity search
print("\n" + "=" * 50)
print("STEP 4: TESTING SIMILARITY SEARCH")
print("=" * 50)

query = "What are the abnormal values in the kidney function test?"
print(f"Query: {query}")
print("\nTop 3 most relevant chunks retrieved:\n")

results = vector_store.similarity_search(query, k=3)
for i, doc in enumerate(results):
    print(f"--- Result {i+1} ---")
    print(doc.page_content)
    print()