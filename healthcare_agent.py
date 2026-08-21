import os
import warnings
from dotenv import load_dotenv

# Suppress deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# 1. Load Environment Variables Securely
load_dotenv()
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Please set it in your .env file.")

INDEX_PATH = "faiss_cme_index"

def get_sample_documents() -> list[Document]:
    """Ingests medical guidelines with associated metadata."""
    return [
        Document(
            page_content="Guideline A: For adult patients with Type 2 Diabetes, initial pharmacological treatment should begin with Metformin unless contraindicated.",
            metadata={"source": "ADA Diabetes Guidelines 2026", "section": "Pharmacotherapy"}
        ),
        Document(
            page_content="Guideline B: In patients with a history of heart failure, SGLT2 inhibitors are recommended to reduce the risk of hospitalization.",
            metadata={"source": "ACC/AHA Heart Failure Guidelines", "section": "Comorbidities"}
        ),
        Document(
            page_content="Guideline C: Regular monitoring of HbA1c every 3 to 6 months is required to assess glycemic control.",
            metadata={"source": "ADA Diabetes Guidelines 2026", "section": "Monitoring"}
        )
    ]

def initialize_vector_store(embedding_model, docs: list[Document]):
    """Loads a cached FAISS index if available; otherwise builds and saves a new one."""
    if os.path.exists(INDEX_PATH):
        return FAISS.load_local(INDEX_PATH, embedding_model, allow_dangerous_deserialization=True)
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=150, chunk_overlap=20)
    chunks = text_splitter.split_documents(docs)
    vector_store = FAISS.from_documents(chunks, embedding_model)
    vector_store.save_local(INDEX_PATH)
    return vector_store

def build_rag_pipeline():
    """Initializes the retriever, prompt template, and RAG execution chain."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = initialize_vector_store(embeddings, get_sample_documents())
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})

    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.0)

    system_prompt = (
        "You are an evidence-based clinical assistant for healthcare professionals.\n"
        "Answer strictly based on the provided context. If the context does not "
        "contain enough information, respond with 'I do not know.'\n\n"
        "Context:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}")
    ])

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, question_answer_chain)

def main():
    rag_chain = build_rag_pipeline()
    print("\n--- Clinical Guideline RAG Agent Initialized (Type 'exit' to quit) ---")
    
    while True:
        query = input("\nEnter clinical query: ").strip()
        if not query:
            continue
        if query.lower() == "exit":
            print("Session ended.")
            break

        result = rag_chain.invoke({"input": query})
        
        print("\n" + "=" * 50)
        print("AGENT ANSWER:\n" + result["answer"])
        print("-" * 50)
        print("CITED SOURCES:")
        for doc in result["context"]:
            src = doc.metadata.get("source", "Unknown")
            sec = doc.metadata.get("section", "N/A")
            print(f"- [{src} | {sec}] {doc.page_content.strip()}")
        print("=" * 50)

if __name__ == "__main__":
    main()