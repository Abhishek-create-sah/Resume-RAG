from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load PDF
loader = PyPDFLoader("data/resume.pdf")
documents = loader.load()

# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# Split documents into chunks
chunks = text_splitter.split_documents(documents)

print(f"\nTotal Chunks: {len(chunks)}")
print("=" * 60)

# Print each chunk
for i, chunk in enumerate(chunks):
    print(f"\nChunk {i + 1}")
    print("-" * 40)
    print(chunk.page_content)