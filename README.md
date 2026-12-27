# ParaRAG — Parallel and Distributed Retrieval-Augmented Generation

**A Python implementation of parallel PDF ingestion and distributed information retrieval using multiprocessing, local TCP shard processes, and TF-IDF-style ranking.**

ParaRAG explores how a document retrieval pipeline can be divided into independent processing and search workers. Instead of relying on a RAG framework, it implements the core mechanisms directly: PDF extraction, chunking, indexing, distributed search, result aggregation, and optional LLM-based answer generation.

## Overview

ParaRAG accepts a folder of PDF documents and builds a searchable corpus.

Its pipeline has three main stages:

1. **Parallel ingestion:** PDF files are processed using Python multiprocessing.
2. **Distributed retrieval:** Text chunks are distributed across independent TCP shard processes on the local machine. Queries are sent concurrently, and the results are aggregated by a master process.
3. **Answer generation:** Retrieved passages can optionally be sent to a Groq-hosted language model to generate an answer with source references.

Without a Groq API key, the application still works as a document retrieval system and displays matching passages. The shards are separate processes, but they all run locally; there is no multi-machine deployment or replication layer.

## Architecture

```mermaid

<<<<<<< HEAD

=======
>>>>>>> 8c4f93c21ce96c99e5956b535359e3c0fd1d5aa8
flowchart TB
    PDF["PDF Folder"] --> MASTER["Master Process"]

    subgraph INGEST["1. Parallel PDF Ingestion"]
        MASTER --> POOL["multiprocessing.Pool"]
        POOL --> WORKERS["Worker Processes"]
        WORKERS --> EXTRACT["PyMuPDF Text Extraction"]
        EXTRACT --> CHUNK["Text Cleaning and Overlapping Chunking"]
        CHUNK --> RETURN["Extracted Chunks Returned to Master"]
    end

    RETURN --> MASTER
    MASTER --> CORPUS["In-Memory Corpus"]
    CORPUS --> DF["Compute Global Document Frequencies"]
    CORPUS --> PARTITION["Round-Robin Chunk Partitioning"]
    DF --> LOAD["Staged Index Loading"]

    subgraph PROTOCOL["2. TCP Communication Protocol"]
        LOAD --> BEGIN["load_begin"]
        BEGIN --> BATCH["load_chunks / load_df"]
        BATCH --> COMMIT["load_commit"]
        BATCH -. "On failure" .-> ABORT["load_abort"]
        ABORT --> ROLLBACK["Restore Previous Index"]
    end

    subgraph CLUSTER["3. Local TCP Shard Cluster"]
        S1["Shard 1"]
        S2["Shard 2"]
        SN["Shard N"]
    end

    COMMIT --> S1
    COMMIT --> S2
    COMMIT --> SN

    subgraph SHARDDETAIL["Inside Each Shard"]
        INDEX["In-Memory Index"]
        INDEX --> TF["Term Frequencies"]
        INDEX --> IDF["Shared Global IDF"]
        TF --> SCORE["TF-IDF-Style Scoring"]
        IDF --> SCORE
    end

    S1 --> INDEX
    S2 --> INDEX
    SN --> INDEX

    QUERY["User Query"] --> VALIDATE["Master Validates Query"]
    VALIDATE --> SCATTER["Concurrent Scatter-Gather<br/>One Thread per Shard"]
    SCATTER --> S1
    SCATTER --> S2
    SCATTER --> SN

    SCORE --> LOCAL["Local Top-K Results"]
    LOCAL --> GATHER["Master Collects Responses"]
    GATHER --> MERGE["Merge and Globally Rank Results"]
    MERGE --> STATUS["Global Top-K + Unreachable Shard Ports"]

    subgraph RECOVERY["4. Failure Detection and Recovery"]
        KILL["/kill"] --> DEAD["Shard Process Stopped"]
        DEAD --> DEGRADED["Continue Searching Live Shards"]
        DEGRADED --> STATUS

        REVIVE["/revive"] --> RESTART["Start Replacement Process"]
        RESTART --> READY["Readiness Signal via multiprocessing.Pipe"]
        READY --> RELOAD["Reload Assigned Chunks and Global DF"]
        RELOAD --> RESTORED["Recovered Shard Rejoins Cluster"]
    end

    STATUS --> OPTIONAL{"Groq API Key Configured?"}
    OPTIONAL -->|Yes| LLM["Groq LLM Generation"]
    OPTIONAL -->|No| DIRECT["Return Retrieved Passages"]
    LLM --> ANSWER["Answer with Source References"]
    DIRECT --> ANSWER

    classDef process fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef storage fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef network fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef recovery fill:#fee2e2,stroke:#dc2626,color:#7f1d1d

    class MASTER,POOL,WORKERS,EXTRACT,CHUNK,SCATTER,GATHER process
    class CORPUS,INDEX,TF,IDF storage
    class BEGIN,BATCH,COMMIT,ABORT,LOAD network
    class KILL,DEAD,DEGRADED,REVIVE,RESTART,READY,RELOAD,RESTORED recovery
<<<<<<< HEAD

=======
>>>>>>> 8c4f93c21ce96c99e5956b535359e3c0fd1d5aa8

```

The master computes corpus-wide term statistics, distributes chunks round-robin, and sends queries to all shards concurrently. Each shard owns an in-memory index and answers search requests from its local slice of the corpus. Shard readiness is signaled through a child-specific `multiprocessing.Pipe` created by the master; the master does not determine readiness by probing a TCP port.

All shard processes run on the same machine and bind to `127.0.0.1`. No remote-host or multi-machine mode is implemented.

## Core Components

| Module | Responsibility |
|---|---|
| `main.py` | Application entry point and interactive CLI |
| `ingest.py` | Multiprocessing PDF extraction and text chunking |
| `master.py` | `Cluster` lifecycle, staged loading and rollback, shard readiness, concurrent scatter-gather search, result merging, and revive handling |
| `shard.py` | Local TCP shard server, request validation, staged index loading, in-memory index construction, retrieval, and bounded search reply framing |
| `net.py` | Length-prefixed TCP messaging using UTF-8 JSON, size limits, and total receive deadlines |
| `generate.py` | Optional Groq-based answer generation |
| `make_corpus.py` | Synthetic PDF corpus generation for tests and benchmarks |
| `test_pararag.py` | Automated functional, protocol, lifecycle, and retrieval tests |
| `bench.py` | Processing, ingestion, and search benchmarks |

## Technical Implementation

### 1. Parallel PDF Ingestion

The ingestion stage uses Python's `multiprocessing.Pool` to distribute PDF extraction tasks across worker processes. Processes are used because PDF extraction and chunking are CPU-bound, and PyMuPDF does not support concurrent calls from multiple threads.

PyMuPDF extracts text from each page. The extracted text is divided into overlapping chunks:

- 100 words per chunk.
- 80-word sliding step.
- 20-word overlap between consecutive chunks.

Each chunk retains its source filename, page number (1-based), and text. Pages that look like a table of contents or list of figures are skipped (the implementation skips a page when `text.count(". .") > 20`). PDFs that cannot be repaired or read are reported and skipped rather than stopping the rest of the corpus.

`ingest.py` exposes both multiprocessing and serial modes; the CLI uses multiprocessing with the configured number of workers. Only `*.pdf` files directly inside the supplied folder are considered; subdirectories are not scanned.

### 2. Distributed Indexing

The master process distributes chunks across shard processes using round-robin partitioning (`chunks[i::n_shards]`).

Before loading the shards, `doc_freq` is computed over the entire corpus. This global document-frequency table and the total chunk count are sent to every shard so that scores from different shards are directly comparable. Each shard keeps its own local chunk data and term-frequency information, while using the shared global IDF values.

`Cluster.load()` uses staged loading across all shards:

1. `load_begin` starts a staging transaction identified by a load ID.
2. `load_chunks` and `load_df` send the shard's chunks and global document frequencies in bounded batches.
3. `load_commit` atomically swaps the shard's staged index into place.
4. `load_abort` discards staged data without changing the current index.

The shard server also accepts a single-message `load` command, but `Cluster.load()` always uses the staged commands.

Loading is coordinated by the master rather than being a single atomic transaction across all shards: each shard keeps its old index while data is staged and swaps in the new index when it receives `load_commit`. The master waits for every shard's commit reply. If a load fails at any stage, it aborts staging and attempts to restore the previously committed index on every shard by staging and committing that previous index again. If an initial load fails, rollback cannot be completed, or interruption recovery cannot be guaranteed, the cluster is marked unusable and refuses searches and revives until it is recreated or cleanly reloaded.

### 3. TF-IDF-Style Retrieval

Each shard maintains an in-memory index containing its prepared chunks, term counts, and a length normalization value. Text is tokenized into lowercased `\w+` tokens. Query terms are deduplicated and sorted before scoring so that results are deterministic.

The scoring function uses:

- Term frequency within a chunk.
- Global document frequency.
- Total number of chunks.
- Chunk-length normalization.

For a chunk containing query terms, the implementation uses:

```text
idf(w) = ln(1 + N / df(w))

score(chunk) = (sum over matching query words w of
                (1 + ln(tf(w))) * idf(w))
               / max(sqrt(chunk token count), 1)
```

`tf` is the term frequency in the chunk, `df` is the number of corpus chunks containing the word, and `N` is the total number of chunks across all shards. The implementation uses this custom TF-IDF-style ranking formula rather than cosine similarity. A zero-length chunk is normalized with a denominator of 1.

### 4. Scatter-Gather Search

When a user submits a query:

1. The master validates the query and `k`, then sends the search request to all shards concurrently (one thread per shard, using independent TCP connections).
2. Each shard searches its local index.
3. Each shard returns its local top-`k` results. If a reply is too large for one protocol message, the shard splits the hits into bounded continuation frames; the master reassembles them in order on the same connection.
4. The master combines the results, sorts them, and returns the global top-`k` results plus a separate list of unreachable shard ports.

Local top-`k` aggregation is sufficient for global top-`k` ranking because every shard uses the same scoring function and corpus-wide IDF values. A search is bounded by a total deadline (2 seconds by default, shared across connection, sending, receiving, and continuation frames). If a shard is unreachable or times out, it is reported in the `dead` list while results from live shards are still returned. The CLI prints a degraded-mode warning when it displays results with dead shards.

A single search hit that cannot fit within the protocol limit is reported by the shard as an explicit `__search_error__` message; the master treats that as a search failure rather than silently classifying the shard as merely unreachable.

### 5. TCP Communication and Protocol

The networking layer uses TCP sockets on localhost with a compact message format:

- A 4-byte unsigned big-endian payload-length header.
- A UTF-8 JSON payload.
- A maximum payload size of 10 MiB per message.
- Total receive deadlines rather than per-read deadlines.

The protocol supports search requests and both single-message and staged loading commands. Messages are validated before use:

- Malformed JSON, invalid UTF-8, lone surrogates, unknown commands, and invalid numeric ranges are rejected.
- Chunk records must contain valid text, a positive page number, and valid text content.
- Document-frequency entries must map valid text to positive integers not exceeding the declared corpus size.
- Staged load IDs and command arguments are validated, and a bad or leaving client cannot crash the shard process.

Search replies use a normal hit list, continuation frames marked `__search_chunks__` that include the frame index and total frame count, or an explicit `__search_error__` message when a single hit cannot fit. The master validates frame ordering and reassembles the hits. The protocol is intentionally local and is not authenticated or encrypted.

### 6. Failure Simulation, Recovery, and Process Lifecycle

The CLI includes commands to simulate shard failures and recover stopped processes.

- `/kill <i>` terminates and joins shard process `i` (zero-based). Searches continue against the remaining live shards and report the dead port in the `dead` list, producing degraded results. Because there is no replication, the dead shard's chunks are unavailable until it is revived.
- `/revive` starts replacement processes for dead shards using the same child-specific readiness pipe as initial startup, then reloads each dead shard's assigned corpus slice and the global document-frequency table through staged loading. On success, the old dead process handle is cleaned up. On reload failure or interruption, the master attempts to stop, join, and close the replacement process and restores the original dead-shard state when cleanup succeeds. If cleanup or state restoration cannot be guaranteed, the cluster is marked unusable. Interruptions during startup and revive propagate after cleanup.

A shard that refuses a connection or does not answer within the timeout is reported as unreachable rather than crashing the operation. Search scatter workers are cancelled and joined on failure or interruption, and shard startup interruption terminates, joins, and closes spawned children and handles. A cluster marked unusable rejects search and revive operations with an error until it is recreated or cleanly reloaded.

This demonstrates process-level failure handling, but does not provide replication, persistent recovery after the master exits, or protection against permanent data loss.

### 7. Optional LLM Generation

Retrieved passages can be sent to a Groq-hosted language model when `GROQ_API_KEY` is configured.

The prompt instructs the model to answer using only the retrieved excerpts, cite sources as `[file p.N]`, say when the excerpts do not contain the answer, and answer in the language of the question. The CLI prints the generated answer after the retrieved passages.

If no API key is configured, the application displays retrieved passages without generating an LLM answer. When a key is set, the user's question and the retrieved passage text are sent to Groq.

## Technology Stack

| Technology | Role |
|---|---|
| Python | Main implementation language |
| multiprocessing | Parallel PDF ingestion and independent shard processes |
| multiprocessing.Pipe | Child-specific shard readiness signaling |
| threading | Concurrent communication with shards |
| PyMuPDF | PDF text extraction and handling of damaged PDFs |
| TCP sockets | Local communication between master and shards |
| UTF-8 JSON | Message serialization on the length-prefixed protocol |
| Custom TF-IDF-style scoring | Keyword-based document ranking |
| Groq API | Optional answer generation |
| python-dotenv | Loading optional Groq configuration from `.env` |
| unittest | Automated testing |
| FPDF2 | Synthetic PDF generation for tests and benchmarks |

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

The requirements file includes `pymupdf`, `groq`, `python-dotenv`, and `fpdf2`.

## Configuration

LLM generation is optional.

Copy `.env.example` to `.env` in the project root and configure the optional Groq settings:

```bash
cp .env.example .env
```

On Windows:

```powershell
copy .env.example .env
```

```env
GROQ_API_KEY=your_api_key
# GROQ_MODEL=openai/gpt-oss-120b
```

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GROQ_API_KEY` | No | none | Enables Groq answer generation |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` | Groq model used for generated answers |

Without `GROQ_API_KEY`, retrieval remains available and the CLI displays matching passages without calling Groq.

## Running the Application

Place PDF files directly inside a folder, then execute:

```bash
python main.py ./my_pdfs 4
```

The second argument controls both the number of ingestion worker processes and the number of search shards. It defaults to four.

The default shard ports are `5000` through `5000 + n_workers - 1` on `127.0.0.1`. They must be free when the cluster starts. If a default port is already in use, stop the conflicting service or change the `base_port` passed to `Cluster` in `master.py`.

To generate a small synthetic corpus and try the planted fact:

```bash
python -c "from make_corpus import make_corpus; make_corpus('my_pdfs')"
```

Then run the application and ask `zorblax protocol leader`.

### Interactive Commands

| Command | Description |
|---|---|
| A non-empty text question | Searches the document corpus and optionally generates an answer |
| `/kill 1` | Terminates shard 1 (shard indices start at zero) |
| `/revive` | Restarts dead shards and reloads their assigned data |
| `/quit` | Exits the application and closes the cluster |

Search results show the score, source filename, page number, and a short excerpt. If a Groq API key is configured, the retrieved passages are also sent for optional answer generation.

## Testing

Run the automated tests:

```bash
python -m unittest -v test_pararag
```

The test suite covers:

- Equivalence between distributed retrieval and a single in-memory index.
- Search behavior after a shard failure and recovery after reviving a shard.
- Deterministic ranking across Python hash seeds and validation of search arguments.
- Protocol framing, JSON validation, invalid Unicode handling, message size limits, partial reads, and total deadlines.
- Chunked loading and chunked search replies that exceed a single large message.
- Scatter worker cleanup, stalled workers, shard timeouts, and malformed client handling.
- Parallel versus serial ingestion and handling of damaged PDFs.
- Startup interruption cleanup, constructor failure cleanup, port reuse, staged load rollback, and interrupted load/revive recovery.

## Benchmarking

Run:

```bash
python bench.py
```

The benchmark examines three areas:

1. CPU-bound serial, threaded, and multiprocessing execution to illustrate the GIL and process-based parallelism.
2. PDF ingestion performance with different process worker counts.
3. Search latency with different shard counts, using 1, 2, 4, and 8 shards.

If the corpus is not already present, the benchmark generates a synthetic 120-document, 100-page corpus once into `bench_corpus_120x100` in the current directory, then compares serial and process ingestion and runs repeated queries against the sharded cluster. Benchmark results depend on hardware, operating-system process management, corpus size, startup effects, and runtime conditions. No universal speedup is claimed.

## Current Limitations

- All shard processes run on one machine and bind to localhost TCP. Multi-machine deployment is not implemented.
- No replication is provided, so chunks belonging to a dead shard are temporarily unavailable until it is revived. The master's copy of the corpus is also in memory only.
- Indexes are held in memory and rebuilt when the application starts. There is no persistent index storage or production deployment layer.
- Retrieval is keyword-based using lowercased `\w+` tokens and a custom TF-IDF-style formula; it does not use semantic embeddings. Synonyms and cross-language queries may not match.
- Scanned or image-only PDFs do not receive OCR processing and yield no text.
- Only `*.pdf` files directly inside the specified folder are loaded; subfolders are not searched.
- The TCP JSON protocol is unauthenticated and unencrypted. Keep the localhost ports private and do not expose them to an untrusted network.
- Each individual message is limited to 10 MiB. Chunks and document frequencies are batched, but a single chunk or document-frequency entry that cannot fit within the limit is rejected rather than truncated. Large search replies are split into bounded continuation frames, and a single hit that cannot fit within the limit produces an explicit search error.
- Loading uses per-shard staged commits with master-coordinated rollback rather than a distributed atomic transaction. If the master itself is killed mid-load, shards may be left at different stages until cleanly reloaded.
- LLM generation requires a Groq API key and sends the question and retrieved passages to Groq; no local LLM is included.

## Future Improvements

Potential extensions include:

- Persistent index storage.
- Semantic retrieval and embedding-based ranking.
- OCR support for scanned documents.
- Multi-machine shard deployment.
- Replication and stronger coordinated recovery mechanisms.
- Authenticated or encrypted transport for non-local deployments.
- Improved logging, monitoring, and benchmark methodology.
- More comprehensive integration and failure-injection tests.

These are proposed extensions, not currently implemented features.

## Project Focus

ParaRAG demonstrates practical concepts in parallel programming, distributed process coordination, TCP networking, information retrieval, fault handling, and retrieval-augmented generation.

The emphasis is on understanding and implementing the underlying mechanisms rather than hiding them behind a high-level framework.
