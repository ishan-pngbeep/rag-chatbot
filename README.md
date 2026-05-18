\# RAG Chatbot — PDF Q\&A System



A Retrieval-Augmented Generation (RAG) chatbot that answers natural language questions from any PDF or Word document using LangChain and Anthropic Claude API.



\## How It Works



1\. Documents are loaded and split into chunks

2\. Chunks are embedded and stored in a FAISS vector store

3\. User questions are matched against the most relevant chunks

4\. Claude answers using only the retrieved context and cites the source page



\## Tech Stack



\- Python

\- LangChain + LangChain-Core

\- FAISS (Facebook AI Similarity Search)

\- Anthropic Claude API (claude-sonnet-4-5)

\- HuggingFace Sentence Transformers (all-MiniLM-L6-v2)

\- python-dotenv



\## Setup



1\. Clone the repo

2\. Install dependencies: `pip install langchain langchain-community langchain-core langchain-huggingface langchain-text-splitters faiss-cpu anthropic pypdf python-dotenv sentence-transformers`

3\. Create a `.env` file with your Anthropic API key: `ANTHROPIC\_API\_KEY=your\_key\_here`

4\. Add your document as `sample.pdf` or `sample.docx`

5\. Run `python ingest.py` to build the vector store

6\. Run `python chat.py` to start the chatbot



\## Example

