"""
Core RAG logic, extracted from the original CLI script so it can be
reused by both the CLI (main.py) and the FastAPI service (app.py).

Nothing in here should print to stdout or call input() — that stays in
the CLI/HTTP layers. This module just builds the index and answers
questions.
"""

import glob
import gc
import os
import re
import shutil
import time

# Tesseract path (Windows). Configurable via TESSERACT_PATH env var,
# falling back to the common default install location. Harmless no-op
# on macOS/Linux if the path doesn't exist.
_tesseract_bin = os.getenv("TESSERACT_PATH", r"C:\Program Files\Tesseract-OCR")
if os.path.exists(_tesseract_bin):
    os.environ["PATH"] += os.pathsep + _tesseract_bin

from dotenv import load_dotenv
from langchain_unstructured import UnstructuredLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

PDF_DIR = "data/guidelines"
INDEX_PATH = "faiss_cme_index"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"
RETRIEVAL_K = 7
MEMORY_TURNS = 3  # how many past Q&A pairs to keep in context

JUNK_PATTERNS = [
    r"^cover-\d*",
    r"^editorial-board",
    r"^cme-activities-calendar",
    r"^table-of-contents",
    r"^masthead",
]

CATEGORY_RULES = {
    "guideline": ["guideline", "practice-guide", "consensus", "recommendation"],
    "cme_content": ["cme-", "-cme"],
    "genetics": ["genetic", "genomic", "epigenetic"],
}

VALID_CATEGORIES = {"guideline", "cme_content", "genetics", "research_article"}

# Content-level chunk filters — applied AFTER Unstructured has already
# split a PDF into chunks, to drop chunks that are structurally present
# but useless for answering questions (bibliography entries, bare
# headings). These are separate from JUNK_PATTERNS, which filters whole
# *files* by name; this filters individual *chunks* by content.

MIN_CHUNK_CHARS = 150  # chunks shorter than this are usually bare
                       # headings ("Definition of X") with no real content

# Reference-list chunks are deceptively "relevant": they're packed with
# the same drug names / disease terms as real clinical text, so they
# score highly on embedding similarity despite conveying zero guidance.
# Two independent signals, either of which flags a chunk as bibliography:
#   1. "Year;Volume:Pages" citation format, e.g. "2000;105:917-922"
#   2. Numbered reference entries at the start of a line, e.g. "279. Meltzer EO"
_CITATION_FORMAT_PATTERN = re.compile(r"\b(19|20)\d{2};\d+")
_NUMBERED_ENTRY_PATTERN = re.compile(r"(?:^|\n)\s*\d{1,3}\.\s+[A-Z]")


def is_reference_list_chunk(text: str) -> bool:
    """Heuristic: 2+ citation-format or numbered-entry matches means this
    chunk is bibliography text, not prose content."""
    hits = len(_CITATION_FORMAT_PATTERN.findall(text)) + len(
        _NUMBERED_ENTRY_PATTERN.findall(text)
    )
    return hits >= 2


def is_junk(filename_stem: str) -> bool:
    lowered = filename_stem.lower()
    return any(re.search(pattern, lowered) for pattern in JUNK_PATTERNS)


def categorize(filename_stem: str) -> str:
    lowered = filename_stem.lower()
    for category, keywords in CATEGORY_RULES.items():
        if any(kw in lowered for kw in keywords):
            return category
    return "research_article"


def check_env() -> None:
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Add it to a .env file in the project "
            "root, e.g.:\n  GROQ_API_KEY=your_key_here"
        )


def get_filtered_pdf_paths() -> list[str]:
    all_pdfs = glob.glob(os.path.join(PDF_DIR, "*.pdf"))
    kept, skipped = [], []

    for path in all_pdfs:
        stem = os.path.splitext(os.path.basename(path))[0]
        if is_junk(stem):
            skipped.append(path)
        else:
            kept.append(path)

    if skipped:
        print(f"Skipping {len(skipped)} junk file(s): "
              f"{[os.path.basename(s) for s in skipped]}")

    return kept


def load_and_tag_documents() -> list[Document]:
    if not os.path.exists(PDF_DIR):
        os.makedirs(PDF_DIR)
        print(f"Created '{PDF_DIR}'. Add your PDFs there and rerun.")
        return []

    pdf_files = get_filtered_pdf_paths()
    if not pdf_files:
        print(f"No usable PDFs found in '{PDF_DIR}'.")
        return []

    print(f"Parsing {len(pdf_files)} PDFs with hi-res layout detection...")

    loader = UnstructuredLoader(
        file_path=pdf_files,
        strategy="hi_res",
        skip_infer_table_types=[],
        chunking_strategy="by_title",
        max_characters=1000,
        new_after_n_chars=1500,
        combine_text_under_n_chars=250,
    )

    docs = loader.load()

    kept_docs = []
    dropped_short, dropped_reference = 0, 0

    for doc in docs:
        text = doc.page_content.strip()

        if len(text) < MIN_CHUNK_CHARS:
            dropped_short += 1
            continue

        if is_reference_list_chunk(text):
            dropped_reference += 1
            continue

        kept_docs.append(doc)

    print(
        f"Dropped {dropped_short} bare-heading/too-short chunk(s) and "
        f"{dropped_reference} bibliography/reference-list chunk(s)."
    )

    for doc in kept_docs:
        source_path = doc.metadata.get("source", "")
        stem = os.path.splitext(os.path.basename(source_path))[0]
        doc.metadata["category"] = categorize(stem)

    print(f"Extracted {len(kept_docs)} usable document chunks.")
    return kept_docs


def format_docs(docs: list[Document]) -> str:
    formatted = []
    for doc in docs:
        source = os.path.basename(doc.metadata.get("source", "Unknown"))
        formatted.append(f"[Source: {source}]\n{doc.page_content}")
    return "\n\n".join(formatted)


def format_history(history: list[tuple[str, str]]) -> str:
    if not history:
        return "(no previous turns)"
    lines = []
    for q, a in history[-MEMORY_TURNS:]:
        lines.append(f"Q: {q}\nA: {a}")
    return "\n\n".join(lines)


class RAGEngine:
    """
    Owns the vector store and LLM chain. Built once at process startup
    (see app.py's lifespan handler) and reused across every request —
    rebuilding the FAISS index per-request would be far too slow.
    """

    def __init__(self):
        self.vector_store: FAISS | None = None
        self.llm = ChatGroq(model_name=LLM_MODEL, temperature=0)
        self.prompt = PromptTemplate(
            template="""You are a clinical AI assistant. Use the retrieved context \
below to answer the question. If the context does not contain the answer, \
strictly reply with "I do not know." Do not hallucinate.

When you state a clinical fact, cite the source filename it came from in \
parentheses, e.g. "(Source: filename.pdf)". Pay close attention to table \
structures and clinical criteria in the context.

Conversation so far:
{history}

Context:
{context}

Question:
{question}

Answer:""",
            input_variables=["history", "context", "question"],
        )

    def _remove_index_dir_with_retries(
        self, max_attempts: int = 5, base_delay: float = 0.5
    ) -> None:
        """Deletes INDEX_PATH, retrying with backoff on Windows file-lock
        errors (WinError 5 / PermissionError). This commonly happens when
        antivirus is still scanning a just-read file, or a reference to
        the loaded index hasn't been garbage-collected yet.

        Releasing self.vector_store and forcing gc.collect() before the
        first attempt clears the most common cause: this same process
        still holding the previously-loaded FAISS index in memory.
        """
        self.vector_store = None
        gc.collect()

        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                shutil.rmtree(INDEX_PATH)
                return
            except (PermissionError, OSError) as e:
                last_error = e
                if attempt < max_attempts:
                    delay = base_delay * attempt
                    print(
                        f"  Delete attempt {attempt} failed ({e}); "
                        f"retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)

        raise PermissionError(
            f"Could not delete '{INDEX_PATH}' after {max_attempts} attempts. "
            "This is usually a Windows file lock — try closing any File "
            "Explorer windows open on that folder, pausing antivirus "
            "real-time scanning briefly, or manually deleting the "
            f"'{INDEX_PATH}' folder yourself and rerunning without "
            "--rebuild (it'll build fresh since the folder won't exist)."
        ) from last_error

    def _index_dir_is_valid(self) -> bool:
        """Checks that the required FAISS index files actually exist, not
        just that the folder exists. A folder can exist-but-be-empty if a
        previous rebuild was interrupted (e.g. by a Windows delete error)
        partway through, and loading a broken index gives a confusing
        low-level faiss C++ error rather than a clear Python one."""
        required_files = ["index.faiss", "index.pkl"]
        return all(
            os.path.exists(os.path.join(INDEX_PATH, f)) for f in required_files
        )

    def initialize(self, rebuild: bool = False) -> None:
        check_env()
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

        if rebuild and os.path.exists(INDEX_PATH):
            print("Rebuild requested — removing existing FAISS index...")
            self._remove_index_dir_with_retries()

        if os.path.exists(INDEX_PATH) and not self._index_dir_is_valid():
            print(
                f"'{INDEX_PATH}' exists but is missing index files — likely "
                "an interrupted rebuild. Removing and building fresh..."
            )
            self._remove_index_dir_with_retries()

        if os.path.exists(INDEX_PATH):
            print("Loading existing FAISS index...")
            self.vector_store = FAISS.load_local(
                INDEX_PATH, embeddings, allow_dangerous_deserialization=True
            )
            return

        print("Building new FAISS index from local PDFs...")
        docs = load_and_tag_documents()

        if not docs:
            raise ValueError(
                f"No documents found. Add PDFs to {PDF_DIR}/ and try again."
            )

        self.vector_store = FAISS.from_documents(docs, embeddings)

        # Save to a temp dir first, then rename into place. If the process
        # dies mid-write, INDEX_PATH either has the last complete index or
        # doesn't exist yet — never a half-written one.
        temp_path = f"{INDEX_PATH}__building"
        if os.path.exists(temp_path):
            shutil.rmtree(temp_path)
        self.vector_store.save_local(temp_path)
        if os.path.exists(INDEX_PATH):
            shutil.rmtree(INDEX_PATH)
        os.rename(temp_path, INDEX_PATH)

    def _build_chain(self, category_filter: str | None):
        search_kwargs = {"k": RETRIEVAL_K}
        if category_filter:
            search_kwargs["filter"] = {"category": category_filter}

        retriever = self.vector_store.as_retriever(search_kwargs=search_kwargs)

        return (
            RunnableParallel(
                {
                    "context": lambda x: retriever.invoke(x["question"]),
                    "question": lambda x: x["question"],
                    "history": lambda x: x["history"],
                }
            )
            | {
                "answer": (
                    RunnablePassthrough.assign(
                        context=lambda x: format_docs(x["context"])
                    )
                    | self.prompt
                    | self.llm
                    | StrOutputParser()
                ),
                "context": lambda x: x["context"],
            }
        )

    def debug_retrieve(
        self,
        question: str,
        k: int = RETRIEVAL_K,
        category_filter: str | None = None,
    ) -> list[dict]:
        """Runs retrieval only (no LLM call) and returns each chunk with
        its similarity score, source, category, and full text — for
        inspecting what the model actually saw for a given question.
        Lower score = more similar (FAISS uses L2 distance by default)."""
        if self.vector_store is None:
            raise RuntimeError("Engine not initialized — call initialize() first.")

        search_kwargs = {}
        if category_filter:
            search_kwargs["filter"] = {"category": category_filter}

        results = self.vector_store.similarity_search_with_score(
            question, k=k, **search_kwargs
        )

        return [
            {
                "rank": i + 1,
                "score": float(score),
                "source": os.path.basename(doc.metadata.get("source", "Unknown")),
                "category": doc.metadata.get("category", "Unknown"),
                "text": doc.page_content,
            }
            for i, (doc, score) in enumerate(results)
        ]

    def ask(
        self,
        question: str,
        history: list[tuple[str, str]] | None = None,
        category_filter: str | None = None,
    ) -> dict:
        """Runs one question through the RAG chain. Returns
        {"answer": str, "sources": list[str]}."""
        if self.vector_store is None:
            raise RuntimeError("Engine not initialized — call initialize() first.")

        if category_filter and category_filter not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category '{category_filter}'. "
                f"Must be one of: {sorted(VALID_CATEGORIES)}"
            )

        chain = self._build_chain(category_filter)
        response = chain.invoke(
            {"question": question, "history": format_history(history or [])}
        )

        sources = sorted(
            set(
                os.path.basename(doc.metadata.get("source", "Unknown"))
                for doc in response.get("context", [])
            )
        )

        return {"answer": response["answer"], "sources": sources}