# EASY-ASSISTANT 🤖📚

EASY-ASSISTANT is an extension of our chat application featuring RAG (Retrieval-Augmented Generation) assistant management, full document ingestion per turn, context inspection, and token usage tracking. Built with **FastAPI** in the backend and pure **HTML, CSS, and JavaScript** in the frontend.

## Features

1. **Assistant Management:** Create, list, configure, and delete assistants stored in a local JSON file (`assistants.json`). Each assistant has a custom Name, System Prompt, and Prompt Template with `{context}` and `{user_input}` markers.
2. **Document Upload:** Upload plain text or Markdown documents (`.txt`, `.md`) associated with the selected assistant as its RAG knowledge source.
3. **Simple RAG Chat (Full File Injection):** On every conversation turn, the backend injects the full content of the assistant's document into `{context}` and the user message into `{user_input}`, sending the complete prompt along with the system prompt to the OpenAI-compatible endpoint (e.g., Ollama locally).
4. **Context & Prompt Inspector Panel:** Inspect the exact rendered prompt sent to the model in each turn, along with precise token usage metrics (`prompt_tokens`, `completion_tokens`, `total_tokens`), verifying that the complete document travels with every request.

---

## Quick Start Instructions

### 1. Configure Environment
Copy `.env.example` to `.env` and configure your OpenAI-compatible endpoint (such as Ollama):
```bash
cp .env.example .env
```
Ensure your `.env` contains:
```env
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
OPENAI_MODEL=ministral-3:8b
```

### 2. Install Dependencies & Run
Using `uv` (or `pip`):
```bash
uv pip install -e .
# Or with pip:
# pip install -e .

# Start the FastAPI backend server with Uvicorn:
uvicorn main:app --reload --port 8000
```

### 3. Open in Browser
Open your browser and navigate to:
[http://localhost:8000](http://localhost:8000)
