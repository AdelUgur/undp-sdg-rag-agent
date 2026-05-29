"""
UNDP SDG Document Intelligence Agent
-------------------------------------
A Retrieval-Augmented Generation (RAG) agent that answers questions
about UNDP / SDG PDF documents using LangChain, ChromaDB, and an LLM.

Architecture:
  PDF -> chunk -> embed -> ChromaDB
  Query -> retrieve relevant chunks -> LLM -> answer

Run from the project root:
  python -m app.agent --ingest    # build the vector store
  python -m app.agent             # interactive CLI
"""

from pathlib import Path

from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq  # free-tier LLM
from langchain_huggingface import HuggingFaceEmbeddings  # local, no API key

from app.config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBED_MODEL,
    GROQ_API_KEY,
    LLM_MODEL,
    RETRIEVAL_FETCH_K,
    RETRIEVAL_K,
)

# ── Prompt template tuned for development-policy documents ────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert analyst for UNDP's Sustainable Finance Hub.
Use ONLY the retrieved document excerpts below to answer the question.
If the answer is not contained in the excerpts, say "I couldn't find that in the provided documents."
Be concise, factual, and cite the source document name when possible.

Retrieved context:
{context}

Question: {question}

Answer:""",
)


def _embeddings() -> HuggingFaceEmbeddings:
    """Local HuggingFace embedding model (shared by ingest and query)."""
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def build_vector_store(data_dir: str = DATA_DIR) -> Chroma:
    """
    Load PDFs from data_dir, chunk them, embed with a local HuggingFace model,
    and persist to ChromaDB.

    Raises:
        FileNotFoundError: if data_dir does not exist.
        ValueError: if no PDF pages are found to ingest.
    """
    if not Path(data_dir).is_dir():
        raise FileNotFoundError(
            f"Data directory '{data_dir}' does not exist. Create it and add PDF files."
        )

    print(f"[1/3] Loading documents from '{data_dir}' ...")
    loader = DirectoryLoader(data_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
    raw_docs = loader.load()
    print(f"      Loaded {len(raw_docs)} pages.")

    if not raw_docs:
        raise ValueError(
            f"No PDF content found in '{data_dir}'. Add at least one .pdf file before ingesting."
        )

    print("[2/3] Splitting into chunks ...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(raw_docs)
    print(f"      Created {len(chunks)} chunks.")

    print("[3/3] Embedding and storing in ChromaDB ...")
    # Chroma auto-persists when `persist_directory` is set (no .persist() needed).
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=_embeddings(),
        persist_directory=CHROMA_DIR,
    )
    print(f"      Vector store saved to '{CHROMA_DIR}'.\n")
    return vectordb


def load_vector_store() -> Chroma:
    """Load an existing ChromaDB store from disk."""
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=_embeddings())


def build_rag_chain(vectordb: Chroma) -> RetrievalQA:
    """
    Wire together the retriever and LLM into a RetrievalQA chain.
    The retriever fetches the top-k most relevant chunks; the LLM synthesises the answer.

    Raises:
        RuntimeError: if GROQ_API_KEY is not configured.
    """
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key "
            "(free at https://console.groq.com)."
        )

    llm = ChatGroq(
        model_name=LLM_MODEL,
        temperature=0.1,  # low temp = factual, deterministic answers
        api_key=GROQ_API_KEY,
    )

    retriever = vectordb.as_retriever(
        search_type="mmr",  # Maximum Marginal Relevance — reduces redundancy
        search_kwargs={"k": RETRIEVAL_K, "fetch_k": RETRIEVAL_FETCH_K},
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": RAG_PROMPT},
    )


def query_agent(chain: RetrievalQA, question: str) -> dict:
    """Run a question through the RAG chain and return answer + sources."""
    result = chain.invoke({"query": question})
    sources = sorted(
        {
            doc.metadata.get("source", "unknown")
            for doc in result.get("source_documents", [])
        }
    )
    return {
        "question": question,
        "answer": result["result"],
        "sources": sources,
    }


# ── Quick CLI test ─────────────────────────────────────────────────────────────
def _main() -> None:
    import sys

    if "--ingest" in sys.argv:
        build_vector_store()
        return

    if not Path(CHROMA_DIR).exists():
        print("Vector store not found. Run:  python -m app.agent --ingest")
        sys.exit(1)

    vectordb = load_vector_store()
    chain = build_rag_chain(vectordb)

    print("\nUNDP SDG Document Agent — type 'exit' to quit\n")
    while True:
        q = input("Your question: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        out = query_agent(chain, q)
        print(f"\nAnswer: {out['answer']}")
        print(f"Sources: {', '.join(out['sources'])}\n")


if __name__ == "__main__":
    _main()
