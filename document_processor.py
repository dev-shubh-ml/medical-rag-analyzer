from dotenv import load_dotenv
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# Step 1 - Load the document
print("=" * 50)
print("STEP 1: LOADING DOCUMENT")
print("=" * 50)

loader = TextLoader("sample_report.txt", encoding="utf-8")
documents = loader.load()

print(f"Document loaded successfully!")
print(f"Total characters in document: {len(documents[0].page_content)}")
print(f"\nFirst 300 characters preview:")
print(documents[0].page_content[:300])

# Step 2 - Split into chunks
print("\n" + "=" * 50)
print("STEP 2: SPLITTING INTO CHUNKS")
print("=" * 50)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,        # each chunk = max 500 characters
    chunk_overlap=100,     # 100 character overlap between chunks
    separators=["\n\n", "\n", ".", " "]  # split priority order
)

chunks = splitter.split_documents(documents)

print(f"Total chunks created: {len(chunks)}")
print(f"Chunk size: 500 chars | Overlap: 100 chars")

# Step 3 - Inspect the chunks
print("\n" + "=" * 50)
print("STEP 3: INSPECTING CHUNKS")
print("=" * 50)

for i, chunk in enumerate(chunks):
    print(f"\n--- Chunk {i+1} ---")
    print(chunk.page_content)
    print(f"[Length: {len(chunk.page_content)} chars]")