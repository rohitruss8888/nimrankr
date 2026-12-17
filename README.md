# nimrankr

**Zero-Python Neural Reranking and Retrieval-Augmented Generation (RAG) in R via NVIDIA NIM.**

`nimrankr` wraps NVIDIA NIM's hosted and self-hosted REST endpoints using `httr2`, giving R developers and Shiny apps native cross-encoder reranking (`nim_rerank()`), LLM chat completions (`nim_chat()`), and citation-grounded RAG pipelines (`nim_rag()`) without a Python runtime.

## Installation

```r
# Install from GitHub
remotes::install_github("rohitruss8888/nimrankr")
