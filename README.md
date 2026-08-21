# Clinical Guideline Retrieval-Augmented Generation (RAG) Agent

An evidence-based conversational assistant designed for healthcare workflows. This agent uses local vector embeddings with FAISS and Groq-hosted LLMs to retrieve and summarize clinical guidelines while strictly preventing hallucinations.

---

## Architecture Overview
- **Orchestration:** LangChain
- **Embeddings:** HuggingFace `all-MiniLM-L6-v2` (Local CPU inference)
- **Vector Database:** FAISS (Local persistent index caching)
- **LLM Inference:** Groq (`openai/gpt-oss-20b` / Meta Llama architecture)
- **Guardrails:** Grounded prompt boundaries with strict "I do not know" fallback and metadata source citation.

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/kbny0807/clinical-rag-agent.git](https://github.com/kbny0807/clinical-rag-agent.git)
   cd clinical-rag-agent