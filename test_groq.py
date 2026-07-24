import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load environment variables from .env
load_dotenv()

# Get API Key
groq_api_key = os.getenv("GROQ_API_KEY")

# Create LLM
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model="llama-3.3-70b-versatile"
)

# Ask a simple question
response = llm.invoke("Say hello in one sentence.")

print("\nAI Response:")
print(response.content)