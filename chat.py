from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import anthropic
import os

load_dotenv()

# Load vectorstore
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.load_local("vectorstore", embeddings, allow_dangerous_deserialization=True)

# Connect to Claude
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# Prompt template
template = """You are a precise document assistant. Your job is to answer questions using ONLY the context provided below.

Rules:
- Answer clearly and in full sentences
- If listing items, use a numbered list
- At the end, always write "Sources: Page X" listing every page you used
- If the answer is not in the context, say exactly: "This information is not available in the document."

Context:
{context}

Question: {question}

Answer:"""

prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template=template
)

def ask(question: str):
    # Retrieve top 5 chunks
    docs = vectorstore.similarity_search(question, k=5)
    
    # Build context with page numbers
    context_parts = []
    pages_used = set()
    for doc in docs:
        page = doc.metadata.get('page', 0) + 1
        pages_used.add(page)
        context_parts.append(f"[Page {page}]:\n{doc.page_content}")
    
    context = "\n\n".join(context_parts)
    
    # Format prompt
    final_prompt = prompt_template.format(context=context, question=question)
    
    # Call Claude
    message = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": final_prompt}]
    )
    
    answer = message.content[0].text
    print(f"\nAnswer: {answer}\n")
    print("-" * 50)

# Chat loop
print("RAG Chatbot ready. Type 'quit' to exit.\n")
while True:
    q = input("You: ")
    if q.lower() == "quit":
        break
    ask(q)