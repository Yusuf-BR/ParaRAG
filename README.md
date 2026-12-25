# ParaRAG — Parallel and Distributed Retrieval-Augmented Generation

**A Python implementation of parallel PDF ingestion and distributed information retrieval using multiprocessing, TCP communication, and TF-IDF-style ranking.**

ParaRAG explores how a document retrieval pipeline can be divided into independent processing and search workers. Instead of relying on a RAG framework, it implements the core mechanisms directly: PDF extraction, chunking, indexing, distributed search, result aggregation, and optional LLM-based answer generation.

## Overview

ParaRAG accepts a folder of PDF documents and builds a searchable corpus.

Its pipeline has three main stages:

1. **Parallel ingestion:** PDF files are processed using Python multiprocessing.
2. **Distributed retrieval:** Text chunks are distributed across independent TCP shard processes. Queries are sent concurrently, and the results are aggregated by a master process.
3. **Answer generation:** Retrieved passages can optionally be sent to a Groq-hosted language model to generate an answer with source references.

Without a Groq API key, the application still works as a document retrieval system and displays matching passages.

## Architecture

```mermaid
flowchart TB
    A[PDF Folder] --> B[Master Application]
    B --> C[Multiprocessing Pool]
    C --> D[PDF Extraction and Chunking]
    D --> E[Document Chunks]
    E --> F[Master / Cluster]

    F --> G[Shard 1]
    F --> H[Shard 2]
    F --> I[Shard N]

    G --> J[Local TF-IDF-style Index]
    H --> K[Local TF-IDF-style Index]
    I --> L[Local TF-IDF-style Index]

    Q[User Query] --> F
    F -->|Concurrent TCP requests| G
    F -->|Concurrent TCP requests| H
    F -->|Concurrent TCP requests| I

    J --> M[Result Aggregation]
    K --> M
    L --> M

    M --> N[Global Top-K Results]
    N --> O[Optional Groq LLM]
    O --> P[Answer with Source References]
```

All shard processes currently run on the same machine and communicate over localhost TCP.

## Core Components

| Module | Responsibility |
|---|---|
| `main.py` | Application entry point and interactive CLI |
| `ingest.py` | Parallel PDF extraction and text chunking |
| `master.py` | Cluster management, data distribution, query coordination and result aggregation |
| `shard.py` | TCP shard server, local index construction and retrieval |
| `net.py` | Length-prefixed TCP messaging using Python serialization |
| `generate.py` | Optional Groq-based answer generation |
| `make_corpus.py` | Synthetic PDF corpus generation |
| `test_pararag.py` | Automated functional tests |
| `bench.py` | Processing and retrieval benchmarks |

## Technical Implementation

### 1. Parallel PDF Ingestion

The ingestion stage uses Python's `multiprocessing.Pool` to distribute PDF extraction tasks across worker processes.

PyMuPDF extracts text from each page. The extracted text is divided into chunks of:

- 100 words per chunk.
- 80-word sliding step.
- 20-word overlap.

Each chunk retains its source filename and page number.

The implementation also skips certain table-of-contents pages and handles PDFs that cannot be extracted.

### 2. Distributed Indexing

The master process distributes chunks across shard processes using round-robin partitioning.

Before loading the shards, it calculates document frequency across the entire corpus.

This global information is shared with every shard so that the retrieval scores use a consistent IDF value.

### 3. TF-IDF-Style Retrieval

Each shard maintains an in-memory index containing its document chunks and term frequencies.

The scoring function uses:

- Term frequency within a chunk.
- Global document frequency.
- Total number of chunks.
- Chunk-length normalization.

The implementation uses a custom TF-IDF-style ranking formula rather than cosine similarity.

### 4. Scatter-Gather Search

When a user submits a query:

1. The master sends the query to all available shards.
2. Each shard searches its local index.
3. Each shard returns its local top-k results.
4. The master combines the results and calculates the global top-k.

The local top-k aggregation is sufficient for global top-k ranking when all shards use the same scoring function and corpus-wide IDF values.

### 5. TCP Communication

The networking layer uses TCP sockets with a simple message format:

- A four-byte message-length header.
- A serialized Python object containing the message.

The protocol supports shard loading and search requests.

### 6. Failure Simulation and Recovery

The CLI includes commands to simulate shard failures and recover stopped processes.

When a shard becomes unreachable, the master can report degraded retrieval results rather than treating the entire search operation as successful.

The `/revive` command restarts dead shard processes and reloads their assigned corpus partitions.

This demonstrates process-level failure handling, but does not provide replication or protection against permanent data loss.

### 7. Optional LLM Generation

Retrieved passages can be sent to a Groq-hosted language model.

The prompt instructs the model to answer using only the retrieved excerpts and cite their source filenames and page numbers.

If no API key is configured, the application displays retrieved passages without generating an LLM answer.

## Technology Stack

| Technology | Role |
|---|---|
| Python | Main implementation language |
| multiprocessing | Parallel PDF ingestion and shard processes |
| threading | Concurrent communication with shards |
| PyMuPDF | PDF text extraction |
| TCP sockets | Communication between master and shards |
| TF-IDF-style scoring | Keyword-based document ranking |
| Pickle | Message serialization |
| Groq API | Optional answer generation |
| unittest | Automated testing |
| FPDF2 | Synthetic PDF generation for testing |

## Installation

Requirements: Python 3 and pip.

```bash
git clone https://github.com/Yusuf-BR/ParaRAG.git
cd ParaRAG

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

LLM generation is optional.

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Without `GROQ_API_KEY`, retrieval remains available.

## Running the Application

Place PDF files directly inside a folder, then execute:

```bash
python main.py ./my_pdfs 4
```

The second argument controls the number of ingestion workers and search shards. It defaults to four.

### Interactive Commands

| Command | Description |
|---|---|
| A text question | Searches the document corpus |
| `/kill 1` | Terminates shard 1 |
| `/revive` | Restarts dead shards and reloads their data |
| `/quit` | Exits the application |

Shard indices start at zero.

## Testing

Run the automated tests:

```bash
python -m unittest -v test_pararag
```

The test suite covers:

- Equivalence between distributed retrieval and a single index.
- Search behavior after a shard failure.
- Recovery after restarting a shard.
- Equivalence between serial and parallel PDF ingestion.
- Handling of damaged PDF files.

## Benchmarking

Run:

```bash
python bench.py
```

The benchmark examines three areas:

1. CPU-bound serial, threaded and multiprocessing execution.
2. PDF ingestion performance with different worker counts.
3. Search latency with different shard counts.

Benchmark results depend on hardware, operating-system process management, corpus size and runtime conditions. No universal speedup is claimed.

## Current Limitations

- Shards run as separate processes on one machine; multi-machine deployment is not implemented.
- No replication is provided, so data belonging to a dead shard is temporarily unavailable.
- Indexes are held in memory and rebuilt when the application starts.
- Retrieval is keyword-based and does not use semantic embeddings.
- Scanned PDFs do not receive OCR processing.
- Only PDF files directly inside the specified folder are loaded.
- Pickle serialization is unsuitable for untrusted network communication.
- LLM generation requires a Groq API key.
- There is no persistent index storage or production deployment layer.

## Future Improvements

Potential extensions include:

- Persistent index storage.
- Semantic retrieval and embedding-based ranking.
- OCR support for scanned documents.
- Multi-machine shard deployment.
- Replication and more robust recovery mechanisms.
- Safer network serialization and protocol validation.
- Improved logging, monitoring and benchmark methodology.
- More comprehensive integration and failure-injection tests.

These are proposed extensions, not currently implemented features.

## Project Focus

ParaRAG demonstrates practical concepts in parallel programming, distributed process coordination, TCP networking, information retrieval, fault handling and retrieval-augmented generation.

The emphasis is on understanding and implementing the underlying mechanisms rather than hiding them behind a high-level framework.
