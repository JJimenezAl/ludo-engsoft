import os
import json
import datetime
import shutil
from typing import List, Optional
from pathlib import Path
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

from collections_manager import create_collection, insert, query
from chunking import chunk_by_chars, chunk_by_sections

load_dotenv()

OPENAI_ENDPOINT = os.getenv("OPENAI_ENDPOINT", "http://localhost:11434/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "ollama")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3:1.7b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
DEFAULT_TOP_K = int(os.getenv("TOP_K", "4"))
DEFAULT_THRESHOLD = float(os.getenv("THRESHOLD", "0.4"))
PERSIST_PATH = os.getenv("PERSIST_PATH", "./collections-store")

app = FastAPI(title="EASY-RAG Assistant System")

HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"
STATIC_DIR.mkdir(exist_ok=True)
Path(PERSIST_PATH).mkdir(exist_ok=True)

ASSISTANTS_FILE = HERE / "assistants.json"

def load_assistants() -> list[dict]:
    if ASSISTANTS_FILE.exists():
        try:
            return json.loads(ASSISTANTS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    # Default assistant if none exist
    default_ast = {
        "id": "handbook",
        "name": "Acme Handbook Assistant",
        "description": "Default assistant with company handbook knowledge",
        "created_at": datetime.date.today().isoformat()
    }
    save_assistants([default_ast])
    return [default_ast]

def save_assistants(assistants: list[dict]):
    ASSISTANTS_FILE.write_text(json.dumps(assistants, indent=2, ensure_ascii=False), encoding="utf-8")

client = OpenAI(
    base_url=OPENAI_ENDPOINT,
    api_key=OPENAI_API_KEY,
)

SYSTEM_PROMPT = "Answer using only the context. If it is not there, say so honestly and state that you do not know."
TEMPLATE = "Context:\n----\n{context}\n----\n\nQuestion: {user_input}"

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    top_k: Optional[int] = None
    threshold: Optional[float] = None

class AssistantCreate(BaseModel):
    id: str
    name: str
    description: Optional[str] = ""

@app.get("/", response_class=HTMLResponse)
async def read_root():
    html_path = STATIC_DIR / "index.html"
    if html_path.exists():
        return html_path.read_text(encoding="utf-8")
    return "<h1>Frontend not found</h1>"

@app.get("/api/assistants")
async def list_assistants():
    ast_list = load_assistants()
    # Attach chunk counts
    result = []
    for ast in ast_list:
        col_id = ast["id"]
        try:
            col = create_collection(col_id, metric="cosine", persist_path=PERSIST_PATH)
            count = col.count()
        except Exception:
            count = 0
        ast_copy = dict(ast)
        ast_copy["chunk_count"] = count
        result.append(ast_copy)
    return result

@app.post("/api/assistants")
async def create_assistant(data: AssistantCreate):
    ast_list = load_assistants()
    if any(a["id"] == data.id for a in ast_list):
        raise HTTPException(status_code=400, detail=f"Assistant ID '{data.id}' already exists.")
    
    new_ast = {
        "id": data.id.strip().lower().replace(" ", "-"),
        "name": data.name.strip(),
        "description": data.description.strip(),
        "created_at": datetime.date.today().isoformat()
    }
    ast_list.append(new_ast)
    save_assistants(ast_list)
    
    # Initialize collection
    create_collection(new_ast["id"], description=new_ast["description"], metric="cosine", persist_path=PERSIST_PATH)
    return new_ast

@app.get("/api/assistants/{assistant_id}")
async def get_assistant(assistant_id: str):
    ast_list = load_assistants()
    ast = next((a for a in ast_list if a["id"] == assistant_id), None)
    if not ast:
        raise HTTPException(status_code=404, detail="Assistant not found")
    
    col = create_collection(assistant_id, metric="cosine", persist_path=PERSIST_PATH)
    ast_copy = dict(ast)
    ast_copy["chunk_count"] = col.count()
    return ast_copy

@app.post("/api/assistants/{assistant_id}/ingest")
async def ingest_documents(
    assistant_id: str,
    files: List[UploadFile] = File(...),
    strategy: str = Form("chars"),
    size: int = Form(800),
    overlap: int = Form(100),
    level: int = Form(2)
):
    ast_list = load_assistants()
    ast = next((a for a in ast_list if a["id"] == assistant_id), None)
    if not ast:
        raise HTTPException(status_code=404, detail="Assistant not found")
    
    col = create_collection(assistant_id, description=ast["description"], metric="cosine", persist_path=PERSIST_PATH)
    
    ingestion_results = []
    from markitdown import MarkItDown
    md_converter = MarkItDown()

    for upload_file in files:
        temp_file_path = STATIC_DIR / upload_file.filename
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(upload_file.file, buffer)
        
        try:
            conversion_res = md_converter.convert(str(temp_file_path))
            markdown = conversion_res.text_content
            title = (conversion_res.title or Path(upload_file.filename).stem).strip()
            
            doc_url = f"/static/{upload_file.filename}"
            md_name = f"{Path(upload_file.filename).stem}.md" if Path(upload_file.filename).suffix.lower() != ".md" else f"{Path(upload_file.filename).stem}.distilled.md"
            md_url = f"/static/{md_name}"
            
            (STATIC_DIR / md_name).write_text(markdown, encoding="utf-8")
            
            if strategy == "sections":
                chunks = chunk_by_sections(markdown, level=level)
                strategy_label = f"sections(level={level})"
            else:
                chunks = chunk_by_chars(markdown, size=size, overlap=overlap)
                strategy_label = f"chars(size={size},overlap={overlap})"
            
            inserted_count = 0
            for n, chunk in enumerate(chunks):
                meta = {
                    "source": Path(upload_file.filename).stem,
                    "doc_url": doc_url,
                    "md_url": md_url,
                    "title": title,
                    "chunk_number": n,
                    "chunking_strategy": strategy_label,
                    "ingested_at": datetime.date.today().isoformat()
                }
                r = insert(col, chunk, meta)
                if r["ok"]:
                    inserted_count += 1
            
            ingestion_results.append({
                "filename": upload_file.filename,
                "title": title,
                "chunks_total": len(chunks),
                "chunks_inserted": inserted_count,
                "document_url": doc_url,
                "markdown_url": md_url
            })
        except Exception as e:
            ingestion_results.append({
                "filename": upload_file.filename,
                "error": str(e)
            })
            
    return {
        "status": "success",
        "assistant_id": assistant_id,
        "total_chunks_in_collection": col.count(),
        "results": ingestion_results
    }

def format_context(hits: list[dict]) -> str:
    blocks = []
    for h in hits:
        m = h["metadata"]
        blocks.append(f"[{m.get('title', 'Document')} · chunk {m.get('chunk_number', 0)} · {m.get('doc_url', '#')} "
                      f"· similarity {h.get('similarity', 0.0):.3f}]\n{h.get('chunk', '')}")
    return "\n\n".join(blocks)

@app.post("/api/assistants/{assistant_id}/chat")
async def chat_endpoint(assistant_id: str, req: ChatRequest):
    ast_list = load_assistants()
    ast = next((a for a in ast_list if a["id"] == assistant_id), None)
    if not ast:
        raise HTTPException(status_code=404, detail="Assistant not found")
    
    if not req.messages:
        raise HTTPException(status_code=400, detail="Messages list is empty")
    
    user_latest_msg = req.messages[-1].content
    top_k = req.top_k if req.top_k is not None else DEFAULT_TOP_K
    threshold = req.threshold if req.threshold is not None else DEFAULT_THRESHOLD
    
    col = create_collection(assistant_id, metric="cosine", persist_path=PERSIST_PATH)
    
    hits = query(col, user_latest_msg, top_k=top_k, threshold=threshold)
    
    # Retrieval Gate & Grounded Prompt / Honest Refusal
    if not hits:
        reply = "I do not know / the uploaded documents do not contain that information to answer your question."
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        return {
            "reply": reply,
            "usage": usage,
            "model": CHAT_MODEL,
            "provenance": []
        }
        
    augmented_context = format_context(hits)
    augmented_user_input = TEMPLATE.format(context=augmented_context, user_input=user_latest_msg)
    
    messages_payload = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Add history except last user message
    for m in req.messages[:-1]:
        messages_payload.append({"role": m.role, "content": m.content})
    messages_payload.append({"role": "user", "content": augmented_user_input})
    
    try:
        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages_payload
        )
        reply = response.choices[0].message.content
        usage = {
            "prompt_tokens": getattr(response.usage, "prompt_tokens", 0) if response.usage else 0,
            "completion_tokens": getattr(response.usage, "completion_tokens", 0) if response.usage else 0,
            "total_tokens": getattr(response.usage, "total_tokens", 0) if response.usage else 0
        }
        
        provenance = []
        for h in hits:
            m = h["metadata"]
            provenance.append({
                "title": m.get("title", "Doc"),
                "chunk_number": m.get("chunk_number", 0),
                "doc_url": m.get("doc_url", "#"),
                "md_url": m.get("md_url", "#"),
                "similarity": h.get("similarity", 0.0),
                "chunk": h.get("chunk", "")
            })
            
        return {
            "reply": reply,
            "usage": usage,
            "model": CHAT_MODEL,
            "provenance": provenance
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM generation error: {str(e)}")

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
