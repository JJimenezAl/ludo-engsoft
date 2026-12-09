# Week 1 - Exercise 5: EASY-CHATGPT

Baseline implementation for EASY-CHATGPT (non-streaming).

## Features
- **Backend (FastAPI):** Reads `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `OPENAI_MODEL` from `.env`, exposes `/api/chat` endpoint forwarding chat history to OpenAI-compatible endpoints, and returns responses along with token usage statistics.
- **Frontend (HTML + CSS + JS puro):** Served directly by FastAPI, featuring a functional chat UI, Markdown rendering via `marked.js` (for code blocks, lists, headers), and a context & token monitor sidebar tracking turn-by-turn context history and token growth.

## How to Run

### Option 1: Local with Virtual Environment

1. Ensure your `.env` is configured with your OpenAI/Gemini credentials.
2. Run the FastAPI development server using the existing virtual environment (`.venv`):

```bash
.venv/bin/uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

3. Open your browser at `http://127.0.0.1:8000`.

### Option 2: Using Docker Compose

1. Ensure your `.env` is configured with your OpenAI/Gemini credentials.
2. Run with Docker Compose:

```bash
docker compose up --build
```

3. Open your browser at `http://localhost:8000`.
