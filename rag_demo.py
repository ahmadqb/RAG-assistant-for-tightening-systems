"""
Quick RAG Demo: Manufacturing Knowledge Base
Ingests text files, embeds them, and answers questions using retrieved context.
"""
import os
import re

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from docling.document_converter import DocumentConverter
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode


# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5:7b"


# --- STEP 1: LOAD AND CHUNK ---
def load_documents():
    documents = []
    for filename in os.listdir(DOCS_DIR):
        path = os.path.join(DOCS_DIR, filename)
        if filename.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                documents.append({"content": f.read(), "source": filename})
        elif filename.endswith(".pdf"):
            md = DocumentConverter().convert(path).document.export_to_markdown()
            documents.append({"content": md, "source": filename})
    return documents


def split_markdown(md, max_len=800):
    """Prose is grouped by size; every table becomes its own chunk with its heading."""
    chunks, buf, heading = [], [], ""

    def flush():
        nonlocal buf
        if buf:
            chunks.append("\n\n".join(buf))
            buf = []

    for block in md.split("\n\n"):
        s = block.lstrip()
        if s.startswith("#"):
            flush()
            heading = s.splitlines()[0]
            buf.append(block)
        elif s.startswith("|"):
            flush()
            chunks.append(f"{heading}\n\n{block}" if heading else block)
        else:
            buf.append(block)
            if sum(len(b) for b in buf) > max_len:
                flush()
    flush()
    return chunks


def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = []
    for doc in documents:
        if doc["source"].endswith(".pdf"):
            pieces = split_markdown(doc["content"])
        else:
            pieces = splitter.split_text(doc["content"])
        for i, text in enumerate(pieces):
            chunks.append(
                {"content": text, "metadata": {"source": doc["source"], "chunk_id": i}}
            )
    return chunks


# --- STEP 2: EMBED AND STORE ---


def build_vectorstore(chunks):
    return QdrantVectorStore.from_texts(
        texts=[c["content"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
        embedding=OllamaEmbeddings(model=EMBEDDING_MODEL),
        sparse_embedding=FastEmbedSparse(model_name="Qdrant/bm25"),
        retrieval_mode=RetrievalMode.HYBRID,
        url="http://localhost:6333",
        collection_name="manuals",
        force_recreate=True,
    )

# --- STEP 3: RETRIEVE AND ANSWER ---
PROMPT = ChatPromptTemplate.from_template(
    """You are a manufacturing expert assistant. Answer the question based ONLY on the provided context.
If the answer is not in the context, say "I don't have information about that in the documentation."

Context:
{context}

Question: {question}

Answer:"""
)


def lookup_spindle_diameter(question: str, documents):
    """Extract the exact minimum circle diameter from a retrieved PDF table."""

    code_match = re.search(r"\b3W\d{3}\b", question, re.IGNORECASE)
    spindle_match = re.search(r"\b(\d+)\s+spindles?\b", question, re.IGNORECASE)

    if not code_match or not spindle_match:
        return None

    requested_code = code_match.group(0).upper()
    requested_spindles = spindle_match.group(1)

    for doc in documents:
        if not doc.metadata.get("source", "").endswith(".pdf"):
            continue

        lines = doc.page_content.splitlines()
        header = None

        for line in lines:
            if not line.strip().startswith("|"):
                continue

            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]

            # Find the table header containing the spindle-count columns.
            if (
                "number of tightening spindles" in line.lower()
                and any(
                    re.search(rf"-\s*{requested_spindles}\s*$", cell)
                    for cell in cells
                )
            ):
                header = cells
                continue

            if not header:
                continue

            # Ignore Markdown separator rows.
            if all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                continue

            # Find the exact requested angle-head code.
            if requested_code in [cell.upper() for cell in cells]:
                column_index = next(
                    (
                        i for i, cell in enumerate(header)
                        if re.search(rf"-\s*{requested_spindles}\s*$", cell)
                    ),
                    None,
                )

                if column_index is not None and column_index < len(cells):
                    value = cells[column_index]

                    if re.fullmatch(r"\d+(?:\.\d+)?", value):
                        return f"{value} mm"

    return None


def ask_question(vectorstore, question: str, k: int = 4):
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    relevant_docs = retriever.invoke(question)

    # Handle exact spindle-diameter table questions deterministically.
    table_answer = lookup_spindle_diameter(question, relevant_docs)

    if table_answer:
        return (
            f"The minimum circle diameter for the requested configuration "
            f"is {table_answer}.",
            relevant_docs,
        )

    # Otherwise, use the normal RAG + LLM pipeline.
    context = "\n\n---\n\n".join(d.page_content for d in relevant_docs)

    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    chain = PROMPT | llm
    response = chain.invoke({"context": context, "question": question})

    return response.content, relevant_docs

# --- MAIN ---
if __name__ == "__main__":
    print("Loading documents...")
    documents = load_documents()
    print(f"  Loaded {len(documents)} documents")

    print("Chunking...")
    chunks = chunk_documents(documents)
    print(f"  Created {len(chunks)} chunks")

    print("Embedding and storing in Qdrant...")
    vectorstore = build_vectorstore(chunks)
    

    print("\n" + "=" * 60)
    print("RAG SYSTEM READY")
    print("=" * 60)

    while True:
        question = input("\nYour question (or 'quit'): ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        answer, docs = ask_question(vectorstore, question)
        print(f"\nAnswer:\n{answer}")
        print("\nSources used:")
        for d in docs:
            print(f"  - {d.metadata['source']} (chunk {d.metadata['chunk_id']})")