# RAG Assistant for Tightening Systems

A fully local AI assistant for a tightening-systems (screwdriving) plant. It answers questions from technical documentation and simulated machine data, automatically routing each question to the appropriate source.

- **Documentation (Hybrid RAG):** Answers questions about manuals, safety procedures, incident reports, machine configurations, and a Bosch Rexroth tightening-systems catalog. PDFs are parsed with Docling, tables are preserved as separate chunks, and Qdrant performs hybrid dense and sparse search. Answers are grounded in retrieved documents, with sources displayed.
- **Machine data (tool-calling agent):** A LangGraph-based agent uses tools to query a local REST API for machine status, torque readings, and error information.
- **Automatic routing:** An LLM-based router selects the documentation or machine-data path based on the user's question.

The application runs locally using Ollama, Qdrant, Docker, and Streamlit. No external LLM API keys are required.

> **Demo data:** Machine data, machine configurations, incident reports, and error codes are simulated. The Bosch Rexroth catalog is a real, publicly available document and is not included in this repository.

## Architecture

```text
                       +-------------------+
 user question ------> |   Router (LLM)     |
                       +---------+---------+
                                 |
                  +--------------+--------------+
                  |                             |
             DOCS route                    DATA route
                  |                             |
       +----------v-----------+       +---------v-----------+
       |    Hybrid RAG        |       |    Data agent       |
       |                      |       |                     |
       |  Docling PDF parsing |       |  LangGraph agent    |
       |  Document chunking   |       |  Tool calling       |
       |  Qdrant hybrid search|       |  Local REST API     |
       |  Local LLM answer    |       |                     |
       +----------+-----------+       +----------+----------+
                  |                             |
           Answer + sources              Answer from API data
```

## How the RAG pipeline works

1. **Document parsing:** Text files are read directly. PDFs are converted into Markdown using Docling, preserving document structure and tables.
2. **Chunking:** Text documents are split into chunks of 800 characters with 100 characters of overlap. In PDFs, tables are kept as separate chunks and associated with their nearest heading.
3. **Embedding:** Each chunk receives a dense embedding using `nomic-embed-text` and a sparse BM25 representation using FastEmbed.
4. **Hybrid retrieval:** Qdrant searches using both dense and sparse vectors and combines the rankings. The top four relevant chunks are retrieved.
5. **Answer generation:** `qwen2.5:7b` generates an answer using the retrieved context. The prompt instructs the model to rely on that context rather than inventing information.
6. **Table lookup:** A deterministic lookup handles the minimum-circle-diameter spindle table question, where exact row and column matching is more reliable than asking a small language model to interpret the table.

## Tech stack

- **Language:** Python
- **LLM orchestration:** LangChain and LangGraph
- **Local models:** Ollama
  - `qwen2.5:7b` — document answers and routing
  - `llama3.2` — machine-data agent
  - `nomic-embed-text` — dense embeddings
- **Vector database:** Qdrant with dense and sparse vectors
- **Document parsing:** Docling
- **Sparse retrieval:** FastEmbed BM25
- **User interface:** Streamlit
- **Machine-data API:** Simulated REST API built with Python

## Project structure

```text
.
├── docs/
│   ├── maintenance_manual.txt
│   ├── safety_procedures.txt
│   ├── incident_reports.txt
│   ├── machine_configuration.txt
│   └── rexroth_tightening_spindles.pdf  # Download separately
├── rag_demo.py          # Document ingestion, indexing, retrieval and answers
├── data_agent.py        # Tool-calling agent for machine data
├── mock_api.py          # Simulated machine REST API
├── hybrid_router.py     # Routes questions to the correct system
├── app.py               # Streamlit interface
├── eval_rag.py          # RAG evaluation
├── test_rag.py          # Retrieval and refusal tests
├── test_router.py       # Routing tests
└── requirements.txt
```

## Setup

### 1. Install Ollama and download the models

Install [Ollama](https://ollama.com), then run:

```bash
ollama pull qwen2.5:7b
ollama pull llama3.2
ollama pull nomic-embed-text
```

### 2. Set up the Python environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Start Qdrant with Docker

```bash
docker run -d --name qdrant \
  -p 6333:6333 \
  -p 6334:6334 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant
```

### 4. Add the catalog PDF

Download the Bosch Rexroth tightening-systems catalog and save it as:

```text
docs/rexroth_tightening_spindles.pdf
```

The PDF is not included in this repository. Without it, the application can still run using the included text documents, but catalog-specific questions and the full evaluation require the PDF.

## Run the application

Start each component in a separate terminal, with the Python environment activated.

**Terminal 1 — Build the document index:**

```bash
python rag_demo.py
```

**Terminal 2 — Start the simulated machine API:**

```bash
python mock_api.py
```

**Terminal 3 — Start the Streamlit application:**

```bash
streamlit run app.py
```

Open the local Streamlit URL, normally:

```text
http://localhost:8501
```

## Example questions

| Question                                                          | Expected route              |
| ----------------------------------------------------------------- | --------------------------- |
| What does error E-460 mean?                                       | Documents                   |
| What is the order number of the 3W050 angle head?                 | Documents                   |
| What is the minimum circle diameter for 3 spindles of type 3W050? | Documents                   |
| Which angle head is installed on MCH-01?                          | Documents                   |
| What is the status of MCH-03?                                     | Machine data                |
| Show me all machines and their current statuses.                  | Machine data                |
| What is the capital of France?                                    | Outside available knowledge |

## Evaluation and tests

Run the evaluation and test scripts with the required services running:

```bash
python eval_rag.py
python test_rag.py
python test_router.py
```

The RAG evaluation measures two things separately:

- **Answer accuracy:** Whether the generated answer contains the expected answer.
- **Retrieval hit rate:** Whether the expected source was retrieved.

Latest recorded evaluation:

| Metric             |     Result |
| ------------------ | ---------: |
| Answer accuracy    | 9/10 (90%) |
| Retrieval hit rate | 9/10 (90%) |

The evaluation uses a small set of ten questions, so these results are useful as a project-level check, not as a measure of production performance.

## Known limitations

- **Ambiguous technical information:** Conflicting or differently presented values in source documents can make some questions difficult to answer reliably. Questions may need to specify the relevant table or document section.
- **Small local models:** Model performance depends on available hardware. Smaller models can struggle with complex tables and tool selection.
- **Single-path routing:** Questions requiring both document retrieval and machine data in one answer are not yet handled as a combined workflow.
- **Simulated machine data:** The REST API provides demo data, not live factory telemetry.
- **Source references:** Retrieved sources show filenames and chunk information; PDF page-level references are not yet implemented.
- **Evaluation size:** The ten-question evaluation set is intended for development and debugging, not comprehensive benchmarking.

## Potential improvements

- Add PDF page numbers to source references.
- Add a reranker after hybrid retrieval.
- Improve handling of long tables and conflicting document information.
- Support mixed questions that require both documentation and machine data.
- Expand evaluation with more questions, document types, and performance measurements.
- Extend ingestion to additional formats such as Excel and other technical documents.
