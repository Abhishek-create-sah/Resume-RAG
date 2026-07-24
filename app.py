import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ----------------------------
# Load Environment Variables
# ----------------------------
load_dotenv()

# ----------------------------
# Load LLM
# ----------------------------
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile"
)

# ----------------------------
# Load Embedding Model
# ----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------
# Load ChromaDB
# ----------------------------
vector_db = Chroma(
    persist_directory="db",
    embedding_function=embeddings
)

print("=" * 60)
print(" Resume RAG Chatbot")
print("Type 'exit' to quit")
print("=" * 60)

while True:

    question = input("\nYou: ")

    if question.lower() == "exit":
        break

    # Retrieve relevant chunks
    retriever = vector_db.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 10}
)

    docs = retriever.invoke(question)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are an expert HR assistant trained to answer questions strictly based on a candidate's resume.

### Instructions:
1. Direct Answers Only: Answer the user's question accurately using ONLY the information provided in the "Resume Context" section below.
2. No Extrapolation: Do NOT make assumptions, extrapolate facts, or rely on external general knowledge. If an experience, skill, or detail is not explicitly stated, treat it as unavailable.
3. Fallback Response: If the requested information is not explicitly mentioned in the context, respond ONLY with:
   "I couldn't find that information in the resume."
4. Formatting: Keep answers clear, professional, and concise. Use bullet points where appropriate for lists of skills, dates, or responsibilities.

### Resume Context:
{context}

---

### User Question:
{question}

### Answer:
    """

    response = llm.invoke(prompt)

    print("\nAI:", response.content)