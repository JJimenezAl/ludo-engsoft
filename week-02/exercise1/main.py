import os
import json
import uuid
from typing import List, Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "ollama")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", os.getenv("OPiENAI_MODEL", "qwen2.5:7b"))

client = OpenAI(
    base_url=OPENAI_BASE_URL,
    api_key=OPENAI_API_KEY
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSISTANTS_FILE = os.path.join(BASE_DIR, "assistants.json")
DOCUMENTS_DIR = os.path.join(BASE_DIR, "documents")

os.makedirs(DOCUMENTS_DIR, exist_ok=True)

app = FastAPI(title="EASY-ASSISTANT", description="RAG Assistant Management & Chat with Context Inspection")

# Pydantic Models
class AssistantCreate(BaseModel):
    name: str
    system_prompt: str
    prompt_template: str

class AssistantUpdate(BaseModel):
    name: Optional[str] = None
    system_prompt: Optional[str] = None
    prompt_template: Optional[str] = None

class ChatRequest(BaseModel):
    message: str
    history: Optional[List[dict]] = []

def load_assistants() -> list:
    if not os.path.exists(ASSISTANTS_FILE):
        default_assistant = {
            "id": "default-assistant-1",
            "name": "Document Assistant",
            "system_prompt": "You are a knowledgeable assistant. Answer using only the provided context. If the answer cannot be found in the context, politely state that you don't know based on the document.",
            "prompt_template": "Context:\n----\n{context}\n----\n\nUser Question: {user_input}",
            "document_filename": None,
            "document_path": None
        }
        save_assistants([default_assistant])
        return [default_assistant]
    try:
        with open(ASSISTANTS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []

def save_assistants(assistants: list):
    with open(ASSISTANTS_FILE, "w", encoding="utf-8") as f:
        json.dump(assistants, f, indent=2, ensure_ascii=False)

@app.get("/api/config")
def get_config():
    return {
        "model": OPENAI_MODEL,
        "base_url": OPENAI_BASE_URL
    }

@app.get("/api/assistants")
def list_assistants():
    return load_assistants()

@app.post("/api/assistants")
def create_assistant(data: AssistantCreate):
    assistants = load_assistants()
    new_id = str(uuid.uuid4())[:8]
    new_assistant = {
        "id": new_id,
        "name": data.name,
        "system_prompt": data.system_prompt,
        "prompt_template": data.prompt_template,
        "document_filename": None,
        "document_path": None
    }
    assistants.append(new_assistant)
    save_assistants(assistants)
    return new_assistant

@app.get("/api/assistants/{assistant_id}")
def get_assistant(assistant_id: str):
    assistants = load_assistants()
    for a in assistants:
        if a["id"] == assistant_id:
            return a
    raise HTTPException(status_code=404, detail="Assistant not found")

@app.put("/api/assistants/{assistant_id}")
def update_assistant(assistant_id: str, data: AssistantUpdate):
    assistants = load_assistants()
    for a in assistants:
        if a["id"] == assistant_id:
            if data.name is not None:
                a["name"] = data.name
            if data.system_prompt is not None:
                a["system_prompt"] = data.system_prompt
            if data.prompt_template is not None:
                a["prompt_template"] = data.prompt_template
            save_assistants(assistants)
            return a
    raise HTTPException(status_code=404, detail="Assistant not found")

@app.delete("/api/assistants/{assistant_id}")
def delete_assistant(assistant_id: str):
    assistants = load_assistants()
    new_list = [a for a in assistants if a["id"] != assistant_id]
    if len(new_list) == len(assistants):
        raise HTTPException(status_code=404, detail="Assistant not found")
    save_assistants(new_list)
    return {"status": "success"}

@app.post("/api/assistants/{assistant_id}/upload")
async def upload_document(assistant_id: str, file: UploadFile = File(...)):
    assistants = load_assistants()
    target = None
    for a in assistants:
        if a["id"] == assistant_id:
            target = a
            break
    if not target:
        raise HTTPException(status_code=404, detail="Assistant not found")
    
    if not file.filename.endswith((".txt", ".md")):
        raise HTTPException(status_code=400, detail="Only .txt and .md files are supported")
    
    file_path = os.path.join(DOCUMENTS_DIR, f"{assistant_id}_{file.filename}")
    content_bytes = await file.read()
    try:
        content_text = content_bytes.decode("utf-8")
    except UnicodeDecodeError:
        content_text = content_bytes.decode("latin-1")
        
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content_text)
        
    target["document_filename"] = file.filename
    target["document_path"] = file_path
    save_assistants(assistants)
    
    return {
        "filename": file.filename,
        "size": len(content_text),
        "preview": content_text[:500] + ("..." if len(content_text) > 500 else "")
    }

@app.get("/api/assistants/{assistant_id}/document")
def get_document_content(assistant_id: str):
    assistants = load_assistants()
    target = None
    for a in assistants:
        if a["id"] == assistant_id:
            target = a
            break
    if not target or not target.get("document_path") or not os.path.exists(target["document_path"]):
        return {"filename": None, "content": ""}
    
    with open(target["document_path"], "r", encoding="utf-8") as f:
        content = f.read()
    return {"filename": target["document_filename"], "content": content}

@app.post("/api/assistants/{assistant_id}/chat")
def chat_with_assistant(assistant_id: str, req: ChatRequest):
    assistants = load_assistants()
    target = None
    for a in assistants:
        if a["id"] == assistant_id:
            target = a
            break
    if not target:
        raise HTTPException(status_code=404, detail="Assistant not found")
    
    # Load document content for RAG
    doc_content = ""
    doc_path = target.get("document_path")
    if doc_path and os.path.exists(doc_path):
        with open(doc_path, "r", encoding="utf-8") as f:
            doc_content = f.read()
    else:
        doc_content = "[No document uploaded yet for this assistant]"
    
    # Fill template
    template = target.get("prompt_template", "Context:\n----\n{context}\n----\n\nUser Question: {user_input}")
    
    # Replace {context} and {user_input} (and support {question} as fallback)
    filled_user_content = template.replace("{context}", doc_content).replace("{user_input}", req.message).replace("{question}", req.message)
    
    # Build messages: system prompt + history (bare turns) + filled user prompt
    messages = [{"role": "system", "content": target["system_prompt"]}]
    if req.history:
        for turn in req.history:
            messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": filled_user_content})
    
    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            temperature=0.7
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM API Error: {str(e)}")
    
    answer = response.choices[0].message.content
    usage = response.usage
    
    usage_data = {
        "prompt_tokens": usage.prompt_tokens if usage else 0,
        "completion_tokens": usage.completion_tokens if usage else 0,
        "total_tokens": usage.total_tokens if usage else 0
    }
    
    # For context inspection panel: show what was actually sent
    inspection_data = {
        "model": OPENAI_MODEL,
        "messages": messages,
        "document_chars": len(doc_content),
        "document_filename": target.get("document_filename")
    }
    
    return {
        "reply": answer,
        "usage": usage_data,
        "inspection": inspection_data
    }

# Mount static files for frontend
static_dir = os.path.join(BASE_DIR, "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/")
def read_root():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "EASY-ASSISTANT Backend is running. Please add static/index.html"}
