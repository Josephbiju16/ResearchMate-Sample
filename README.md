# ResearchMate — College Lab Sample Prototype

A lightweight, single-workspace Retrieval-Augmented Generation (RAG) prototype built to validate the core technology stack and document-grounding architecture of the full **ResearchMate** platform.

## Technology Alignment: Sample Prototype vs. Main Project

| Layer / Component | Sample Prototype (`ResearchMate-Sample`) | Main Project (`ResearchMate-`) |
| :--- | :--- | :--- |
| **Frontend Framework** | React, TypeScript, Vite, Tailwind CSS (`frontend/`) | React, TypeScript, Vite (`frontend/`) |
| **Backend API** | Python, FastAPI, Uvicorn, Pydantic (`backend/main.py`) | Python, FastAPI, Uvicorn, Pydantic (`backend/app/`) |
| **Database & ORM** | SQLAlchemy ORM + SQLite (`documents`, `chunks`) | SQLAlchemy ORM + Alembic Migrations (`users`, `projects`, `documents`, `evidence`, `chats`, `jobs`) |
| **LLM Inference** | Local Ollama (`http://localhost:11434`) with BM25 extractive fallback | Local Ollama client (`ollama_client.py`) |
| **Core RAG Pipeline** | Single-PDF ingestion, 850-char page-indexed chunking, BM25 retrieval, page-cited Q&A | Multi-project workspaces, JWT authentication, background indexing jobs, evidence tracking |

## Project Structure

```text
ResearchMate-Sample/
├── backend/
│   ├── main.py              # FastAPI endpoints, SQLAlchemy models, pypdf parser, BM25 + Ollama RAG
│   └── requirements.txt     # Python dependencies
├── frontend/
│   ├── src/                 # React + TypeScript UI (Document Q&A, Chunk Inspector, Pipeline Guide)
│   ├── index.html
│   ├── package.json
│   └── vite.config.ts       # Vite dev server with /api proxy to FastAPI (port 8000)
└── README.md