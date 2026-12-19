import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import anthropic
from google import genai

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

claude_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY) if ANTHROPIC_API_KEY else None
gemini_client = genai.Client(api_key=GOOGLE_API_KEY) if GOOGLE_API_KEY else None

app = FastAPI(title="Claude + Gemini Hub")


class ChatRequest(BaseModel):
    provider: str
    message: str
    history: List[Dict[str, Any]] = []


class ChatResponse(BaseModel):
    reply: str
    provider: str


def ask_claude(message: str, history: List[Dict[str, Any]]) -> str:
    if not claude_client:
        raise HTTPException(500, "ANTHROPIC_API_KEY .env faylida topilmadi")
    messages = history + [{"role": "user", "content": message}]
    try:
        resp = claude_client.messages.create(
            model="claude-sonnet-5-5",  # kerak bo'lsa boshqa Claude modeliga almashtiring
            max_tokens=1024,
            messages=messages,
        )
    except Exception as e:
        raise HTTPException(502, f"Claude API xatosi: {e}")
    return resp.content[0].text


def ask_gemini(message: str, history: List[Dict[str, Any]]) -> str:
    if not gemini_client:
        raise HTTPException(500, "GOOGLE_API_KEY .env faylida topilmadi")
    contents = [
        {"role": "user" if h["role"] == "user" else "model", "parts": [{"text": h["content"]}]}
        for h in history
    ]
    contents.append({"role": "user", "parts": [{"text": message}]})
    try:
        resp = gemini_client.models.generate_content(
            model="gemini-3.8-flash",  # kerak bo'lsa boshqa Gemini modeliga almashtiring
            contents=contents,
        )
    except Exception as e:
        raise HTTPException(502, f"Gemini API xatosi: {e}")
    return resp.text


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    message = req.message.strip()
    if not message:
        raise HTTPException(400, "Xabar bo'sh bo'lishi mumkin emas")

    provider = req.provider.lower().strip()
    if provider == "claude":
        reply = ask_claude(message, req.history)
    elif provider == "gemini":
        reply = ask_gemini(message, req.history)
    else:
        raise HTTPException(400, "provider 'claude' yoki 'gemini' bo'lishi kerak")
    return ChatResponse(reply=reply, provider=provider)


# Frontendni (static/index.html) ildiz manzilda ("/") xizmat qiladi.
# Diqqat: bu qator barcha boshqa route'lardan KEYIN bo'lishi shart,
# aks holda u "/api/chat" so'rovlarini ham o'ziga tortib, 404 xato beradi.
app.mount("/", StaticFiles(directory="static", html=True), name="static")
