# Building a RAG System with Vector DB and LLM

> Based on the AC215 (Harvard) LLM RAG tutorial ([dlops-io/llm-rag](https://github.com/dlops-io/llm-rag)). Added here: [running notes](#running-notes) and [experiments and findings](#experiments-and-findings).

In this tutorial we will build a Retrieval-Augmented Generation (RAG) system using a vector database and a Large Language Model (LLM). The system chunks text documents, creates embeddings, stores them in a vector database, and uses them to enhance LLM responses.

**Step 1: Chunk -> Embed -> Load**

![RAG pipeline — Step 1: chunk documents, embed the chunks, and load them into the vector database](images/llm-rag-flow-1.png)

**Step 2: Query -> Embed -> Retrieve -> LLM -> Generate Answer**

![RAG pipeline — Step 2: embed the query, retrieve the most relevant chunks, and generate a grounded answer](images/llm-rag-flow-2.png)

## What you'll build

The goal: **answer questions about a corpus of cheese books using an LLM grounded in your own documents**. We build the pipeline up one stage at a time, each adding a piece of the RAG system:

1. 📦 **Chunk** the source books into small, overlapping pieces of text.
2. 🔢 **Embed** each chunk into a vector using a Gemini embeddings model.
3. 🗄️ **Load** the vectors into ChromaDB, a persistent vector database.
4. 🔍 **Query** the database to retrieve the chunks most similar to a question.
5. 💬 **Chat** — feed the retrieved chunks to the LLM so it answers grounded in your documents, not its own training data.

Two advanced stages then build on this: **semantic chunking** (splitting on meaning instead of character count) and an **agent** that decides which retrieval tool to call.

---



## Contents

- [Prerequisites](#prerequisites)
- [Run LLM RAG Container](#run-llm-rag-container)
- [Chunk Documents](#chunk-documents)
- [Generate Embeddings](#generate-embeddings)
- [Load Embeddings into Vector Database](#load-embeddings-into-vector-database)
- [Query the Vector Database](#query-the-vector-database)
- [Chat with LLM](#chat-with-llm)
- [Advanced RAG: Semantic Chunking](#advanced-rag-semantic-chunking-semantic-splitting)
- [Agents](#agents)
- [Experiments and findings](#experiments-and-findings)

---



## Prerequisites

- Have Docker installed
- Cloned this repository to your local machine — [https://github.com/dlops-io/llm-rag](https://github.com/dlops-io/llm-rag)



### Setup GCP Service Account

1. To set up a service account, go to the [GCP Console](https://console.cloud.google.com/home/dashboard), search for **"Service accounts"** in the top search box, or navigate to **IAM & Admin → Service accounts** from the top-left menu.
2. Create a new service account called `llm-service-account`.
3. In **"Grant this service account access to project"** select:
  - **Storage Admin**
  - **Gemini Enterprise Agent Platform User** (listed as "Vertex AI User" in older projects)
4. This will create a service account.
5. Click the service account and navigate to the tab **KEYS**.
6. Click the button **ADD Key (Create New Key)** and select **JSON**. This will download a private key JSON file to your computer.
7. Copy this JSON file into the **secrets** folder and rename it to `llm-service-account.json`.

Your folder structure should look like this:

```text
|-llm-rag
|-secrets
```

---



## Run LLM RAG Container

***Setup** — build and start the containers. You'll run every command in the rest of this tutorial from inside this container.*

1. Make sure you are inside the `llm-rag` folder and open a terminal at this location.
2. Update `GCP_PROJECT` to your own project ID in `docker-shell.sh`.
3. Run:

```bash
sh docker-shell.sh
```

### Running notes

- **Windows (Git Bash):** run `MSYS_NO_PATHCONV=1 sh docker-shell.sh`. Without it, Git Bash rewrites `/secrets/llm-service-account.json` into a Windows path (`C:/Program Files/Git/secrets/...`) and Google authentication fails inside the container.
- **Port 8000 already in use?** ChromaDB is published on host port 8000. Put a `docker-compose.override.yml` next to `docker-compose.yml` (Compose merges it automatically):

  ```yaml
  services:
      chromadb:
          ports: !override
              - "127.0.0.1:8001:8000"
  ```

  Inside Docker nothing changes: `cli.py` still reaches `llm-rag-chromadb:8000`.
- **Service account roles:** the **Vertex AI User** role is enough. `cli.py` never uses Cloud Storage, so Storage Admin isn't needed.
- **Hosted tools:** the ChunkViz, Chroma UI, Chat and Cheese Agent pages at `ac215-llm-rag.dlops.io` were offline as of December 2026. The original ChunkViz is at [chunkviz.up.railway.app](https://chunkviz.up.railway.app/); the other three have CLI equivalents below (`--query`/`--get`, `--chat`, `--agent`).

---



## Chunk Documents

***Step 1 of 5** — split each book into small, overlapping pieces of text. Smaller chunks retrieve more precisely, and the overlap keeps ideas from being cut in half at a boundary.*

Run the `cli.py` script with the `--chunk` flag to split your input texts into smaller chunks. To understand more about chunking check out this [visualization](https://ac215-llm-rag.dlops.io/chunkviz).

> [!NOTE]
> Use Chrome browser for best performance.

**Perform Character splitting:**

```bash
python cli.py --chunk --chunk_type char-split
```

**Perform Recursive Character splitting:**

```bash
python cli.py --chunk --chunk_type recursive-split
```

This will:

- Read each text file in the `input-datasets/books` directory
- Split the text into chunks using the specified method (character-based or recursive)
- Save the chunks as JSONL files in the `outputs` directory

---



## Generate Embeddings

***Step 2 of 5** — turn every chunk into a numeric vector that captures its meaning, so chunks can be compared by similarity later.*

Generate embeddings for the text chunks:

```bash
python cli.py --embed --chunk_type char-split
python cli.py --embed --chunk_type recursive-split
```

This will:

- Reads the chunk files created in the previous section
- Uses the **Gemini Enterprise Agent Platform** (formerly Vertex AI) text embeddings API to generate embeddings for each chunk
- Saves the chunks with their embeddings as new JSONL files
- We use the `gemini-embedding-001` model to generate the embeddings (the older `text-embedding-004` model was retired on January 14, 2026)

---



## Load Embeddings into Vector Database

***Step 3 of 5** — store the vectors and their metadata in ChromaDB so they can be searched. This is the one persistent piece: do it once and reuse it.*

Load the generated embeddings into ChromaDB:

```bash
python cli.py --load --chunk_type char-split
python cli.py --load --chunk_type recursive-split
```

This will:

- Connects to your ChromaDB instance
- Creates a new collection (or clears an existing one)
- Loads the embeddings and associated metadata into the collection
- Writes the data to `docker-volumes/chromadb`, which is bind-mounted into the ChromaDB container at `/data` (see `docker-compose.yml`). This makes the vector database **persistent** — it survives restarting or rebuilding the container, so you don't have to re-run the chunk → embed → load steps every time.

To view the contents of your Vector Database you can use this [Chroma UI Tool](https://ac215-llm-rag.dlops.io/chromaui).

> [!NOTE]
> Use Chrome browser for best performance.

---



## Query the Vector Database

***Step 4 of 5** — retrieve the chunks most similar to a question. No LLM yet: this is the retrieval half of RAG, so you can see exactly what the model will be given.*

Test querying the vector database:

```bash
python cli.py --query --chunk_type char-split
python cli.py --query --chunk_type recursive-split
```

This will:

- Generate an embedding for a sample query: "How is tolminc cheese made?"
- Perform similarity searches in the vector database
- Apply various types of filters on the queries

---



## Chat with LLM

***Step 5 of 5** — the full RAG loop: retrieve relevant chunks, hand them to the LLM as context, and get an answer grounded in your documents.*

Chat with the LLM using the RAG system:

```bash
python cli.py --chat --chunk_type char-split
python cli.py --chat --chunk_type recursive-split
```

This will:

Takes a sample query: "How is tolminc cheese made?"

- Retrieves relevant context from the vector database
- Sends the query and context to the LLM
- Displays the LLM's response

To test out chat with LLM using RAG, you can use this [Chat Tool](https://ac215-llm-rag.dlops.io/chat).

> [!NOTE]
> Use Chrome browser for best performance.

---



## Advanced RAG: Semantic Chunking (Semantic Splitting)

***Advanced** — instead of splitting on a fixed character count, split where the meaning shifts. This runs the full chunk → embed → load pipeline with a smarter splitter.*

Run the following command to perform chunking → embedding → loading the vector db:

```bash
python cli.py --chunk --embed --load --chunk_type semantic-split
```

This will:

- Read each text file in the `input-datasets/books` directory
- Split the text into chunks using semantic splitting method
- Save the chunks as JSONL files in the `outputs` directory
- Reads each JSONL file of chunks and converts to embeddings and saves them
- Loads each JSONL file with embeddings into the vector db

---



## Agents

***Advanced** — let the LLM decide how to retrieve. The agent picks a tool (search by author, or search across all books), then answers from what it gets back.*

In this section we will implement and use an AI Agent (Cheese Expert Agent) to perform question answering. AI agents are designed to perform specific tasks, answer questions, and automate processes for users. We will build a cheese agent which can perform the following tasks:

- Answer a question from a specific book given an author name
- Answer a question from any book (similar to our RAG approach above)

This is the flow of information as compared to the above RAG method:

![Agent flow: the LLM selects a retrieval tool, fetches the relevant chunks, then answers the question](images/llm-rag-flow-3.png)

Run the following command to perform:

```bash
python cli.py --agent --chunk_type char-split
```

This will:

- Take the user question and pass it to LLM to find the user intent (e.g: `Describe where cheese making is important in Pavlos's book?`)
- Perform function calling to get all the responses required to answer the question
- Pass the query and context to the LLM
- Displays the LLM's response

To test out the Cheese Agent, you can use this [Cheese Agent Tool](https://ac215-llm-rag.dlops.io/agent).

> [!NOTE]
> Use Chrome browser for best performance.

---

## Experiments and findings

The scripts in [`experiments/`](experiments/) poke at each stage of the pipeline. Run them inside the container from `/app` (for example `python experiments/step4_filters.py`) after the chunk → embed → load steps above. Each one uses the tutorial's own functions from `cli.py`.

| Script | What it shows |
|---|---|
| `step1_view_chunks.py` | The first chunks from char-split vs recursive-split, side by side |
| `step2_similarity.py` | Cosine similarity between sentences: meaning beats shared keywords, but a rare shared name pulls vectors together |
| `step3_inspect_db.py` | What ChromaDB stores per chunk (id, text, metadata, 256-number vector) |
| `step4_filters.py` | The demo question with no filter, a metadata filter and keyword filters |
| `step4_exact_vs_hnsw.py` | Exact brute-force search vs ChromaDB's approximate HNSW search |
| `step5_prompts_citations.py` | The same question and chunks asked three ways: plain, with a system prompt, with numbered chunks and citation rules |
| `step6_semantic_one_book.py` | Where the semantic splitter cuts one book, and why |
| `step6_chunk_sizes.py` | Chunk-size statistics for all three chunking methods |
| `step7_agent_tool_choice.py` | Which retrieval tool the agent picks for different questions |

What I found (December 2026, `gemini-embedding-001` at 256 dims and `gemini-3.1-flash-lite`):

- **Approximate search can miss the best match.** For "How is tolminc cheese made?" on char-split, the true nearest chunk (the Tolminc book's first chunk, cosine distance 0.254) is missing from ChromaDB's top 10, whose first nine results are exactly the true #2–#10. A `$contains: "Tolminc"` keyword filter finds it.
- **The plain chat hallucinates.** Only *Tolminc Cheese* mentions Tolminc, yet the recursive-split chat confidently lists "how Tolminc is made" using the recipes for **Barberey** and **"Cooked, or Pennsylvania pot"** cheese from *The Complete Book of Cheese*. Fixed-size chunks separate each cheese's name from its recipe, and the LLM attaches the nameless recipe to the cheese in the question.
- **A system prompt alone didn't fix it; citations did.** Passing `SYSTEM_INSTRUCTION` (defined in `cli.py` but never passed by `chat()`) still gave the made-up recipe. Numbering the chunks, labelling each with its book and requiring a citation per claim made the model answer "not enough information" in every run, though its citation numbers were sometimes wrong.
- **Semantic chunking fixes the cut but has no size control.** It keeps cheese names with their recipes, and in my runs its chat answered honestly that the book is a story, not a recipe. But chunks range from 14 to 147,363 characters, and 68 are longer than the embedding model's input limit (2,048 tokens, about 8,000 characters), so their tails are never embedded. The retrieved context grows about 9× (24.8k vs 2.8k characters).
- **The agent's tool choice is a new failure point.** It maps "Pavlos's book" to an author filter and plans two searches for a two-author comparison. With no author named, it still narrowed "How do you make cottage cheese at home?" to one book, and the *Cottage Cheese Recipe Book* can't be chosen because its author isn't in the tool's author list.
- **Small issues in the tutorial code:** `chat()` never passes `SYSTEM_INSTRUCTION`; book names are cut at the first `.`, so *Woman's Institute Library of Cookery. Volume 2…* gets no author or year metadata; `RecursiveCharacterTextSplitter` uses LangChain's default 200-character overlap on 350-character chunks (14,228 chunks vs 8,248 for char-split); `query()` prints `load()`.
