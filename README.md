# ParaRAG

Parallel and distributed Retrieval-Augmented Generation (RAG) over a folder of PDFs, in plain Python.

PDFs are parsed by a pool of processes, the chunks are spread across TCP shard servers, and each question is searched on all shards at once. An LLM hosted on Groq can then write a cited answer from the best passages.

- **Parallel ingestion** with `multiprocessing`
- **Sharded TF-IDF search** (scatter-gather) that ranks the same as a single index
- **Fault tolerance:** a dead shard degrades results instead of crashing, and can be revived
- **Damaged PDFs** are repaired by MuPDF when possible, skipped otherwise

## Architecture

```mermaid
flowchart TB
    subgraph ING["1. Ingestion (process pool)"]
        PDF[PDF folder] --> W["Workers: extract and chunk"]
    end

    W -->|chunks| M["Master (Cluster)"]

    subgraph SH["2. Shards (one process each, TCP on 127.0.0.1)"]
        S0["Shard 0 :5000"]
        S1["Shard 1 :5001"]
        SN["Shard N-1"]
    end

    M <-->|load / search| S0
    M <-->|load / search| S1
    M <-->|load / search| SN

    U([Question]) --> M
    M -->|merged top 5| G["3. Generation (Groq LLM, optional)"]
    G --> A([Answer with citations])
```

**Ingestion.** Each worker extracts one PDF at a time into chunks of 100 words with a 20-word overlap, per page. Table-of-contents pages are skipped. Processes are used because the work is CPU-bound and PyMuPDF does not support multithreaded use.

**Indexing.** The master deals chunks round-robin to the shards. Document frequencies are computed over the **whole corpus** and sent to every shard, so scores from different shards are comparable.

**Search.** The master queries all shards in parallel, one thread per shard (the work is I/O waiting). Each shard returns its top `k`, and the master merges them into the global top `k` (default 5). A chunk is scored as:

```
score = Σ over query words in the chunk of (1 + ln tf) · ln(1 + N / df)  /  √(chunk length)
```

`tf`: occurrences in the chunk, `df`: chunks containing the word, `N`: total chunks.

**Protocol.** Each TCP message is a 4-byte length header followed by a pickled object. Messages are `load` and `search`.

**Failures.** A shard that refuses the connection or times out (2 s) is reported as unreachable. `/revive` restarts dead shard processes and reloads their slice.

## Getting started

Requires Python 3 (tested on 3.13). A [Groq API key](https://console.groq.com/keys) is optional.

```bash
git clone https://github.com/Yusuf-BR/ParaRAG.git
cd ParaRAG
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To enable generated answers, copy the example file and set your key:

```bash
cp .env.example .env             # Windows: copy .env.example .env
```

| Variable | Required | Default |
|---|---|---|
| `GROQ_API_KEY` | No (without it, only passages are shown) | none |
| `GROQ_MODEL` | No | `openai/gpt-oss-120b` |

## Usage

```bash
python main.py <folder_with_pdfs> [n_workers]
```

`n_workers` (default 4) sets both the number of ingestion processes and the number of shards.

```bash
mkdir my_pdfs                    # put your PDFs here
python main.py my_pdfs 4
```

| Input | Effect |
|---|---|
| any text | Search, and answer if a key is set |
| `/kill <i>` | Stop shard `i` (starting at 0) to simulate a failure |
| `/revive` | Restart and reload dead shards |
| `/quit` | Exit |

No PDFs at hand? Generate a synthetic test corpus, then ask `zorblax protocol leader`:

```bash
python -c "from make_corpus import make_corpus; make_corpus('my_pdfs')"
```

## Tests and benchmarks

```bash
python -m unittest -v test_pararag
python bench.py
```

The tests check that distributed search matches a single index, that killing and reviving shards works, that parallel ingestion matches serial, and that damaged PDFs are handled.

The benchmark measures serial vs. threads vs. processes (the GIL), ingestion speedup and efficiency, and search latency for 1, 2, 4 and 8 shards. It generates its corpus on the first run, and results depend on your machine.

## Project structure

| File | Role |
|---|---|
| `main.py` | Interactive command line |
| `ingest.py` | PDF extraction and chunking |
| `master.py` | `Cluster`: shard lifecycle, scatter-gather, merge |
| `shard.py` | TCP shard server and TF-IDF index |
| `net.py` | Length-prefixed message protocol |
| `generate.py` | Answer generation with Groq |
| `make_corpus.py` | Synthetic PDF generator |
| `bench.py` | Benchmarks |
| `test_pararag.py` | Tests |

## Limitations

- All shards run on one machine. Messages use `pickle`, which is unsafe with untrusted peers, so do not expose the ports to a network without replacing it.
- No replication: a dead shard's chunks are unavailable until revived.
- Retrieval is keyword-based (no embeddings), so synonyms and cross-language queries may not match.
- No OCR: scanned, image-only PDFs yield no text.
- Only `*.pdf` files directly inside the folder are read (no subfolders).
- The index is in memory and rebuilt at every start.
- With a key set, your question and the retrieved passages are sent to Groq.

## Troubleshooting

Shards use ports `5000` to `5000 + n_workers - 1`, which must be free. On macOS, AirPlay Receiver often occupies port 5000: disable it, or change `base_port` in `master.py`.
