# IEEE Handbook RAG

A small Retrieval-Augmented Generation (RAG) project that answers questions about an IEEE Student Branch handbook. It runs fully on your own machine with [Ollama](https://ollama.com).

The handbook is split into chunks, and each chunk is turned into a vector (embedded). For each question, the 3 chunks with the highest cosine similarity are found and passed to a local LLM, which answers using only those chunks.

## How it works

```
docs/ieee_handbook.md
        │
        ▼
chunk_handbook.py  ──►  15 chunks (≤ 1000 chars, each starts with its "## " heading)
        │
        ▼
rag.embed()        ──►  chunk vectors (nomic-embed-text)
        │
question ──► embed ──► similarity.top_k()  ──►  top 3 chunks
                                                    │
                                                    ▼
                                 rag.ask_llm()  ──►  answer (qwen3:4b-instruct)
```

1. **Chunking:** the handbook is split at every `## ` heading. Sections longer than `MAX_CHARS` (1000) are split on line boundaries, and each piece starts with its section heading again.
2. **Embedding:** every chunk is turned into a numpy vector by `nomic-embed-text`.
3. **Retrieval:** the question is embedded too. Cosine similarity, `cos(a, b) = (a · b) / (|a| × |b|)`, picks the 3 closest chunks.
4. **Generation:** the 3 chunks and the question go to `qwen3:4b-instruct`, which is told to answer only from that context.

## Project structure

```
.
├── main.py              # Entry point: interactive question loop
├── rag.py               # Ollama calls, index building, retrieval, answering
├── similarity.py        # Cosine similarity and top-k with numpy
├── chunk_handbook.py    # Splits the handbook into chunks
└── docs/
    └── ieee_handbook.md # The source document
```

## Requirements

- Python 3.9+
- [Ollama](https://ollama.com/download), installed and running
- Python packages: `requests`, `numpy`

## Setup

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd <your-repo-folder>

# 2. (Optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install the Python packages
pip install requests numpy

# 4. Download the models
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
```

Make sure Ollama is running (`ollama serve`, or open the Ollama app). It listens on `http://localhost:11434` by default.

## Usage

Run from the project's root folder, because `chunk_handbook.py` opens `docs/ieee_handbook.md` with a relative path:

```bash
python main.py
```

Example session:

```
Building the index...
Ready: 15 chunks. Type a question, or press Enter to quit.

Question: What do I need to get a track certificate?

You need at least 75% attendance, all weekly tasks submitted, and a final project reviewed by the instructor.

Sources:
  0.812  ## 3. Technical Tracks
  0.701  ## 3. Technical Tracks
  0.655  ## 2. Meetings
```

*(The answer and scores above are only an illustration; yours depend on the models.)*

To see how the handbook is chunked without running the whole pipeline:

```bash
python chunk_handbook.py
```

## Configuration

| Setting | File | Default |
|---|---|---|
| Ollama server URL | `rag.py` → `OLLAMA` | `http://localhost:11434` |
| Embedding model | `rag.py` → `EMBED_MODEL` | `nomic-embed-text` |
| Chat model | `rag.py` → `CHAT_MODEL` | `qwen3:4b-instruct` |
| Maximum chunk size | `chunk_handbook.py` → `MAX_CHARS` | `1000` |
| Number of retrieved chunks | `main.py` → `k=3` | `3` |

## Possible improvements

- Add the `search_document: ` and `search_query: ` prefixes that `nomic-embed-text` expects, for better retrieval.
- Save the chunk vectors with `np.save` so the handbook isn't embedded again on every run.
- Build the handbook path from `Path(__file__)` so the project runs from any folder.
