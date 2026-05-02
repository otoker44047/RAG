# Ad Compliance RAG Pipeline

## Overview

This repository is a retrieval-augmented classification pipeline for analyzing Taiwanese product advertisement text and judging whether the wording is likely to violate advertising rules. The code combines:

- A corpus of laws, allowed examples, and violation cases stored as JSON
- Dense retrieval with OpenAI embeddings + FAISS
- Sparse retrieval with BM25
- A diversity-oriented selector (`dart`)
- A reranker model
- A final LLM-based compliance judgment step

The current code is oriented toward experimentation and competition-style batch prediction rather than a polished application. Most of the logic lives in [`main.py`](./main.py).

## What The Code Does

At a high level, the repository takes ad-like product text, finds relevant legal references and historical examples, and then asks an LLM to return a formatted legal-risk judgment in Traditional Chinese.

The active execution path in `main.py` currently does the following:

1. Loads pre-rewritten ad texts from `rewritten_OPENAI.json`
2. Loads legal and example documents from the JSON files under `法規及案例 Vector Stores/`
3. Assigns row IDs and normalizes text
4. Loads or reuses a FAISS vector store from `./faiss`
5. Builds a BM25 index over the same documents
6. Retrieves candidate documents with a hybrid dense/sparse method
7. Applies a diversity-aware selection step via `dart(...)`
8. Reranks the selected documents with `BAAI/bge-reranker-v2-m3`
9. Sends the query plus top supporting documents to an OpenAI model for a final verdict
10. Writes batch outputs to `log5.csv` and `answer5.csv`

The final binary label is derived from the returned `違法機率` value:

- `>= 80%` becomes `0`
- `< 80%` becomes `1`

## Repository Structure

- [`main.py`](./main.py): Main retrieval, reranking, prompting, and batch inference pipeline
- [`baseline_prompt.txt`](./baseline_prompt.txt): Prompt template and formatting guidance for the final compliance judgment
- [`extract_imgs.py`](./extract_imgs.py): Converts PDFs in `./pdfs/` into high-resolution page images in `./imgs/`
- [`img_to_text.py`](./img_to_text.py): Uses `OpenGVLab/InternVL2_5-4B` to transcribe structured violation-case content from images
- [`final_project_query.csv`](./final_project_query.csv): Raw batch input file with `ID,Question`
- [`Task2_template.csv`](./Task2_template.csv): Output template with `ID,Answer`
- [`rewritten.json`](./rewritten.json): Query rewriting output from the local Phi model
- [`rewritten_OPENAI.json`](./rewritten_OPENAI.json): Query rewriting output from OpenAI; this is the current default query source
- [`pdfs.json`](./pdfs.json): Extracted violation descriptions and penalty notes from PDF-derived data
- [`faiss/`](./faiss): Prebuilt FAISS index used by the current main pipeline
- [`faiss_pdf/`](./faiss_pdf): Additional FAISS artifact directory present in the repo
- [`法規及案例 Vector Stores/`](./法規及案例%20Vector%20Stores): Legal texts, allowed phrases, and violation examples stored as JSON

## Data And Retrieval Pipeline

### 1. Query Preparation

The repository includes two query-rewriting paths intended to isolate the actual advertising-claim portion from noisy scraped product pages:

- `rewrite_query(df)`: Uses `microsoft/Phi-4-mini-instruct`
- `openAI_rewrite(df)`: Uses OpenAI to extract only the ad-claim text

In the current `__main__` block, these steps are commented out and the pipeline reads already-processed queries from `rewritten_OPENAI.json`.

### 2. Corpus Loading

`loadJSON()` converts the legal JSON files into LangChain `Document` objects. The corpus includes:

- Laws and articles such as `食品安全衛生管理法`
- Allowed advertising examples
- Violation examples
- Prohibited terms for cosmetics and traditional Chinese medicine contexts

Each document is stored with metadata such as article number, law name, or case ID when available.

### 3. Hybrid Retrieval

The main retrieval stack combines:

- Dense retrieval from `OpenAIEmbeddings` stored in FAISS
- Sparse retrieval from `rank_bm25.BM25Okapi`

`fusion_retrieval(...)` normalizes both score types and combines them with an `alpha` weight. The current main flow then passes those scores into `dart(...)`, which uses a greedy “dartboard search” style selection strategy to balance relevance and diversity across retrieved support documents.

### 4. Reranking

After selection, `rerank(...)` applies the cross-encoder model `BAAI/bge-reranker-v2-m3` and keeps the top 3 documents.

### 5. Final Judgment

`get_answers(...)` builds a Traditional Chinese prompt that:

- Explains the compliance task
- Includes examples of low-risk and high-risk outputs
- Appends the retrieved legal/case documents
- Requests a formatted final answer with `違法機率`, reasoning, relevant law, and penalty information

The final answer is generated with an OpenAI model and then converted to a binary label by `is_legal(...)`.

## Auxiliary PDF / OCR Workflow

This repository also contains a side workflow for turning PDF case materials into structured text:

- `extract_imgs.py` renders PDF pages into `./imgs/*.png`
- `img_to_text.py` prompts `OpenGVLab/InternVL2_5-4B` to extract JSON containing fields such as `項次`, `違規情節`, and `罰則註記`
- `writePDFs()` in `main.py` uses `camelot` to read tables from PDFs and write them into `pdfs.json`
- `readPDFs()` loads `pdfs.json` back into LangChain `Document` objects

This part appears to be used to build or enrich the violation-case corpus, but it is not enabled in the current default execution path.

## Inputs And Outputs

### Primary Inputs

- `final_project_query.csv`: Raw scraped or collected product/ad text
- `rewritten_OPENAI.json`: Pre-extracted ad-claim text used by the current pipeline
- `法規及案例 Vector Stores/*.json`: Legal and example corpus
- `OPENAI_KEY`: Plaintext file in repo root containing the OpenAI API key

### Primary Outputs

- `log5.csv`: Full model answer text plus derived binary label
- `answer5.csv`: Submission-style output with `ID` and binary `answer`

## Running The Code

There is no `requirements.txt`, `pyproject.toml`, or pinned environment file in the repository, so setup is partly inferential.

The code likely expects a Python environment with packages equivalent to:

- `openai`
- `langchain`
- `langchain-openai`
- `langchain-community`
- `transformers`
- `torch`
- `torchvision`
- `datasets`
- `pandas`
- `numpy`
- `scipy`
- `scikit-learn`
- `jieba`
- `rank-bm25`
- `camelot`
- `pymupdf`
- `Pillow`
- `faiss-cpu` or `faiss-gpu`

Likely runtime steps:

1. Create an `OPENAI_KEY` file in the repo root containing your API key.
2. Install the Python dependencies above.
3. Ensure the existing artifacts (`rewritten_OPENAI.json`, `faiss/`, legal JSON files) are present.
4. Run:

```bash
python main.py
```

### Important Caveats

- The repo does not currently provide a reproducible environment definition.
- Several workflows depend on large Hugging Face models and likely expect a CUDA-capable GPU.
- `img_to_text.py` explicitly calls `.cuda()` and is not CPU-safe as written.
- `camelot` may require extra system dependencies such as Ghostscript for PDF table extraction.
- The main script mixes preprocessing, retrieval, prompting, and output generation in one file.
- Some preparation steps are commented out in `main.py`, so the active batch flow assumes intermediate artifacts already exist.

## Current `main.py` Execution Path

The active `if __name__ == '__main__':` block currently:

- Does not read `final_project_query.csv` directly
- Does not regenerate rewritten queries unless you uncomment those lines
- Does not load `pdfs.json` into the active corpus
- Uses `loadJSON()` as the active document source
- Uses `embed('./faiss', docs)` to reuse or build the vector index
- Retrieves with `dart(docs, vector_store, sparse_store, query, 7, 0.7)`
- Reranks to the top 3 documents
- Saves outputs as `log5.csv` and `answer5.csv`

## Known Rough Edges

- `main.py` is a monolithic experiment script rather than a modular package.
- Dependency versions are not pinned, so behavior may drift across environments.
- The repository includes prebuilt artifacts but not all source inputs that may have produced them.
- Some local directories referenced by scripts, such as `./pdfs/`, `./imgs/`, and `./texts/`, may need to be created or populated manually.
- `faiss_pdf/` exists in the repo, but the current main execution path uses `faiss/`.

## Summary

This codebase is best understood as an experimental legal-advertising RAG system for Taiwanese compliance analysis. The core idea is:

- Extract the real ad claims from noisy product text
- Retrieve relevant laws and precedent examples
- Rerank the evidence
- Ask an LLM to produce a structured legal-risk judgment

If you are extending the repo, start with [`main.py`](./main.py), then inspect the JSON corpus under [`法規及案例 Vector Stores`](./法規及案例%20Vector%20Stores) and the precomputed artifacts in [`faiss`](./faiss).
