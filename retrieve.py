from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Load the same embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load existing ChromaDB
vector_db = Chroma(
    persist_directory="db",
    embedding_function=embeddings
)

# Ask a test query
query = "Tell me about your final year projects"

# Retrieve top 3 matching chunks
results = vector_db.similarity_search(query, k=3)

print("\nRetrieved Chunks")
print("=" * 60)

for i, doc in enumerate(results, start=1):
    print(f"\nChunk {i}")
    print("-" * 40)
    print(doc.page_content)