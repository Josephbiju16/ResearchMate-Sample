# ResearchMate — College Lab Sample Prototype

A lightweight Retrieval-Augmented Generation (RAG) prototype built during college lab sessions as the foundational proof-of-concept for the main **ResearchMate** project (`https://github.com/Josephbiju16/ResearchMate-`).

## Overview
This sample application demonstrates an end-to-end document question-answering pipeline powered by Google Gemini, complete with interactive chunk inspection, source citations, and pipeline visualization.

## Key Features
* **RAG Retrieval Engine (`server/rag.ts`):** Handles document chunking, retrieval, and grounded answer synthesis.
* **Chunk Inspector (`src/components/ChunkInspector.tsx`):** Lets users inspect retrieved context chunks and relevance details behind each response.
* **Citation Tracking (`src/components/CitationList.tsx` & `MarkdownAnswer.tsx`):** Renders formatted Markdown responses with inline source citations.
* **Pipeline Guide (`src/components/PipelineGuide.tsx`):** Interactive walkthrough of how queries flow through ingestion, retrieval, and generation.

## Tech Stack
* **Frontend:** React, TypeScript, Vite, Tailwind CSS
* **Backend / API:** Express / Node.js (`server.ts`, `server/app.ts`, `api/index.ts`)
* **AI Model:** Google Gemini API (`@google/genai`)

## Local Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Josephbiju16/ResearchMate-Sample.git](https://github.com/Josephbiju16/ResearchMate-Sample.git)
   cd ResearchMate-Sample
