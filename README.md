# Forest RAG System

A hybrid RAG (Retrieval-Augmented Generation) system for querying information about forest species (plants, fungi, and animals) found in Mediterranean and European temperate forests.

---

## TL;DR

Forest RAG is a local, research-grade Retrieval-Augmented Generation system focused on Mediterranean & temperate European forest biodiversity. It combines vector search (ChromaDB) with a lightweight knowledge graph (NetworkX), supports text and image search (OpenAI text embeddings + CLIP image embeddings), and serves human-friendly answers via GPT-4o-mini. A Flask web frontend (`app.py`) is included for visually appealing demos.

---

## Features

* **Hybrid Retrieval**: Combines vector search (ChromaDB) with a knowledge graph (NetworkX)
* **Multi-modal**: Text and image search capabilities (OpenAI embeddings for text, CLIP for images)
* **Reranking**: Cross-encoder reranking for improved relevance
* **Knowledge Graph**: Taxonomic relationships and ecological connections
* **Rich Database**: ~1250 species with descriptions, images, and metadata
* **OpenAI Integration**: Uses GPT-4o-mini for natural language responses

---

## System Architecture

```
Query Input (Text/Image)
    ↓
Vector Search (ChromaDB)
    ├── Text Embeddings (OpenAI)
    └── Image Embeddings (CLIP)
    ↓
Knowledge Graph Enhancement
    ├── Taxonomic relationships
    └── Related species discovery
    ↓
Reranking (Cross-Encoder)
    ↓
Answer Generation (GPT-4o-mini)
    ↓
Results + Images
```

---



## 📸 System Examples

The Forest RAG system identifies species and ecological relationships using text queries or image uploads.

### 1. Text-Only Query Examples
The system uses **ChromaDB** and **NetworkX** to find species based on descriptions or taxonomic data.


**Example 1:**

<img src="demo/pinus1.png" width="250"> <img src="demo/pinus2.png" width="250"> <img src="demo/pinus3.png" width="250">


**Example 2:**

<img src="demo/oak1.png" width="360"> <img src="demo/oak2.png" width="360">

**Example 3:**

<img src="demo/fungi.png" width="360"> <img src="demo/european_wildcat1.png" width="360">


---

### 2. Multimodal Input Examples (Image Matching)
Using **CLIP embeddings**, the system identifies species by matching an uploaded image against our curated database.

**Example 1:**

<img src="demo/mustela1.png" width="380"> <img src="demo/mustela2.png" width="380">

**Example 2:**

<img src="demo/eagle1.png" width="380"> <img src="demo/eagle2.png" width="380">
---

## Prerequisites

* Python 3.8+
* OpenAI API key
* ~5 GB disk space for data and models (varies by how many images you download)
* Internet connection for data collection

---

## Installation

### 1. Clone / create the project structure

```bash
mkdir forest-rag
cd forest-rag
```

Create these folders (examples):

```
forest-rag/
├── data/
│   ├── raw/
│   ├── images/
│   └── processed/
├── database/
├── scripts/
└── src/
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

**Note**: Installing PyTorch may take some time. On some systems you may want to install PyTorch separately:

```bash
# For CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# For CUDA (if you have a GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 3. Configure environment

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your-openai-api-key-here
USER_EMAIL=your-email@example.com
```

---

## Setup Process (run these in order)

> **Important note about data collection**: The data collector aims to fetch **600** elements per kingdom (Plantae, Fungi, Animalia). In practice the script attempted to collect 600 per kingdom, but **for Fungi it obtained fewer than 100 records** due to sparseness in the selected sources / API availability and differing observation coverage. The collector is robust to partial data and will save partial downloads so you can resume.

### Step 1: Download species data (~30–60 minutes depending on network and API rates)

```bash
python scripts/1_download_species_data.py
```

What this does:

* Fetch species metadata and distribution from GBIF and iNaturalist
* Scrape summaries (and images) from Wikipedia where available
* Download species images to `data/images/`
* Save raw JSON/CSV to `data/raw/`

**Tip**: If you hit API rate limits, the collector will back off and save progress; you can re-run to resume.

### Step 2: Setup databases (~2–5 minutes)

```bash
python scripts/2_setup_databases.py
```

This will:

* Create an SQLite database for species metadata
* Initialize a local ChromaDB vector store and connect it to the DB
* Import processed metadata into the DB

### Step 3: Generate embeddings (~15–30 minutes)

```bash
python scripts/3_process_and_embed.py
```

This will:

* Generate text embeddings using the OpenAI embeddings model
* Generate image embeddings with CLIP (ViT-B/32)
* Store the vectors in ChromaDB

**Cost estimate (approx.)**: Embeddings and initial queries are very cheap: approximately **€1–2** for the initial embedding generation for ~1,800 species, and **~€0.01–0.02** per later query (these are approximate and depend on OpenAI pricing and usage).

> **Note**: This step uses the OpenAI API and will consume API credits.

### Step 4: Build the knowledge graph (~1–2 minutes)

```bash
python scripts/4_build_knowledge_graph.py
```

This will:

* Build taxonomic links (kingdom → phylum → class → order → family → genus → species)
* Extract ecological relationships (co-occurrence, predator/prey if present in data)
* Save the graph to `database/knowledge_graph.json`

---

## Usage

### Interactive mode

```bash
python query.py --interactive
```

Interactive commands:

* Type your query directly
* `image: <path>` - attach an image to the current query
* `info: <scientific_name>` - print full species metadata
* `stats` - system statistics
* `quit` - exit

### Single query mode

```bash
# Text-only
python query.py "What oak species are found in Mediterranean forests?"

# With image
python query.py "What is this tree?" --image path/to/tree.jpg

# Options
python query.py "mushrooms in temperate forests" --top-k 10 --no-kg
```

### CLI Options

```
--image, -i       Path to query image
--top-k, -k       Number of results (default: 5)
--no-kg           Disable knowledge graph
--no-rerank       Disable reranking
--interactive     Run in interactive mode
```

---

## Flask Web Frontend (`app.py`)

A ready-to-run Flask web interface is included. Key points:

* `app.py` initializes the `ForestRAGSystem` (from `src/rag_system.py`) and exposes endpoints:

  * `/` - frontend UI (templates/index.html)
  * `/query` - POST endpoint to run queries (supports text + image upload)
  * `/stats` - returns knowledge graph / system stats
* Uploaded images are saved to `uploads/` and cleaned up after the query
* Results are returned as JSON with base64-encoded images for easy rendering
* Max upload size is set to 16 MB in `app.py`

**Files included for the frontend**:

* `app.py` - Flask backend (described above)
* `templates/index.html` - web UI (modern layout; the theme/background color is **green**)
* `static/` - frontend assets (CSS, JS, images)
* `WEB_INTERFACE_SETUP.md` - detailed web setup guide
* `launch_web.sh` / `launch_web.bat` - quick launchers for Linux/Mac/Windows

**Quick run**

```bash
# ensure FLASK env (if needed) and dependencies
python app.py
# then open http://localhost:5000
```

---

## Technologies & Components

* **Data sources**: GBIF, iNaturalist, Wikipedia
* **Vector store**: ChromaDB (local)
* **Text embeddings**: OpenAI `text-embedding-3-small` (or similar)
* **Image embeddings**: CLIP ViT-B/32
* **Reranker**: sentence-transformers cross-encoder
* **Knowledge graph**: NetworkX
* **Database**: SQLite (small, portable)
* **LLM**: OpenAI GPT-4o-mini

---

## File sizes (approx.)

* Raw data: ~100–200 MB
* Images: ~1–2 GB (depending on how many you download)
* Database: ~500 MB
* ChromaDB indexes: ~500 MB–1 GB
* Models (local caches): ~500 MB (downloaded on first run)

---

## Troubleshooting

### API rate limits

* The collector includes automatic backoff and incremental saves; re-run to resume.

### Memory / OOM during embedding

* Reduce `batch_size` inside `scripts/3_process_and_embed.py`
* Run embeddings on CPU-only mode if GPU memory is limited

### ChromaDB issues

```bash
rm -rf database/chroma_db
python scripts/2_setup_databases.py
python scripts/3_process_and_embed.py
```

---

## Performance

* **Typical query latency**: 1–3 seconds (text queries)
* **Image query latency**: 2–4 seconds (depends on embedding time and reranking)
* **Setup time**: ~1–2 hours including downloads/embeddings

---

## Extending the system

* **Add more species**: change `limit_per_kingdom` in `scripts/1_download_species_data.py` and re-run the pipeline

```python
collector.collect_all_species(limit_per_kingdom=1000)
```

* **Add custom data**: insert rows into the SQLite database and regenerate embeddings
* **Replace reranker**: change the model in `src/reranker.py`
* **Extend KG**: add additional ecological relationships in `src/knowledge_graph.py`

---

## License & Data Use

Data is aggregated from public APIs, please respect source licenses and terms of use:

* GBIF: CC-BY 4.0
* iNaturalist: check observation licensing per item
* Wikipedia: CC-BY-SA 3.0

---

## Support & Contact

If you hit issues, please:

1. Re-read this README
2. Check error tracebacks printed by scripts
3. Verify API keys and internet
4. Validate data files in `data/` and `database/`

---

## Author / Contact

**Iñaki Lacunza** | Deep Learning Research Engineer

* LinkedIn: [https://www.linkedin.com/in/inaki-lacunza](https://www.linkedin.com/in/inaki-lacunza)
* Google Scholar: [https://scholar.google.com/citations?user=e7huPQcAAAAJ&hl=es](https://scholar.google.com/citations?user=e7huPQcAAAAJ&hl=es)
* GitHub: [https://github.com/inakiLakunza](https://github.com/inakiLakunza)
* BSC profile: [https://www.bsc.es/es/lacunza-castilla-inaki](https://www.bsc.es/es/lacunza-castilla-inaki)

CV available on LinkedIn.




