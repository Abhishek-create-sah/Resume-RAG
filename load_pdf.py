from langchain_community.document_loaders import PyPDFLoader

# Load PDF
loader = PyPDFLoader("data/resume.pdf")

# Read all pages
documents = loader.load()

print(f"Total Pages: {len(documents)}")
print("-" * 50)

# Print each page
for i, doc in enumerate(documents):
    print(f"\nPage {i+1}")
    print(doc.page_content)
    print("-" * 50)