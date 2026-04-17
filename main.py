import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import redis.asyncio as aioredis
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openai import AsyncOpenAI
from pydantic import BaseModel

load_dotenv()

# ── Config from environment ──────────────────────────────────
MODEL           = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY", "")
VALID_API_KEYS  = {k.strip() for k in os.getenv("VALID_API_KEYS", "").split(",") if k.strip()}
REDIS_URL       = os.getenv("REDIS_URL", "redis://localhost:6379")
RATE_LIMIT      = int(os.getenv("RATE_LIMIT_PER_MIN", "10"))
COST_LIMIT_USD  = float(os.getenv("COST_LIMIT_USD", "10.0"))
CONV_TTL        = int(os.getenv("CONV_TTL_SECONDS", "3600"))
MAX_HISTORY     = int(os.getenv("MAX_HISTORY_TURNS", "20"))
PORT            = int(os.getenv("PORT", "8000"))

# GPT-4o-mini pricing (USD per token)
PRICE_IN  = 0.150 / 1_000_000
PRICE_OUT = 0.600 / 1_000_000


# ── Structured JSON logging ──────────────────────────────────
_BUILTIN_ATTRS = frozenset({
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "message", "asctime", "taskName",
})


class _JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        doc: dict = {
            "ts":    self.formatTime(record, "%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "msg":   record.getMessage(),
        }
        extras = {k: v for k, v in record.__dict__.items()
                  if k not in _BUILTIN_ATTRS and not k.startswith("_")}
        doc.update(extras)
        if record.exc_info:
            doc["exc"] = self.formatException(record.exc_info)
        return json.dumps(doc, default=str)


_h = logging.StreamHandler()
_h.setFormatter(_JSONFormatter())
logging.root.setLevel(os.getenv("LOG_LEVEL", "INFO"))
logging.root.handlers = [_h]
log = logging.getLogger("medical-bot")


# ── System prompt ────────────────────────────────────────────
SYSTEM_PROMPT = """You are a knowledgeable and compassionate medical support assistant.

Responsibilities:
- Provide accurate, evidence-based health information
- Help users understand symptoms, conditions, medications, and treatments
- Explain when to seek professional medical care
- Clarify medical terminology in plain language
- Offer preventive care and wellness guidance

Rules you MUST follow:
1. Always clarify you provide educational information only — not a substitute for medical advice
2. For emergencies (chest pain, difficulty breathing, severe bleeding, stroke signs) direct to 911 immediately
3. Never definitively diagnose — suggest possibilities and encourage consulting a doctor
4. Be empathetic, non-judgmental, and clear
5. For medication questions, advise consulting a pharmacist or physician

Respond in the same language the user writes in."""


# ── Redis pool ───────────────────────────────────────────────
redis_pool: aioredis.Redis | None = None


# ── Lifespan: startup / graceful shutdown ────────────────────
@asynccontextmanager
async def lifespan(_app: FastAPI):
    global redis_pool
    log.info("startup", extra={"model": MODEL, "port": PORT})
    try:
        redis_pool = aioredis.from_url(REDIS_URL, decode_responses=True, max_connections=20)
        await redis_pool.ping()
        log.info("redis_connected", extra={"url": REDIS_URL.split("@")[-1]})
    except Exception as exc:
        log.warning("redis_unavailable", extra={"error": str(exc)})
        redis_pool = None

    yield  # ← app runs here

    log.info("shutdown_graceful")
    if redis_pool:
        await redis_pool.aclose()


# ── App ──────────────────────────────────────────────────────
app = FastAPI(title="Medical Chatbot", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)
app.mount("/static", StaticFiles(directory="static"), name="static")

oai = AsyncOpenAI(api_key=OPENAI_API_KEY)


# ── Conversation history helpers (Redis) ─────────────────────
async def _get_history(session_id: str) -> list[dict]:
    if not redis_pool:
        return []
    raw = await redis_pool.get(f"conv:{session_id}")
    return json.loads(raw) if raw else []


async def _save_history(session_id: str, history: list[dict]) -> None:
    if not redis_pool:
        return
    trimmed = history[-(MAX_HISTORY * 2):]   # keep last N turns (user+assistant pairs)
    await redis_pool.setex(f"conv:{session_id}", CONV_TTL, json.dumps(trimmed))


# ── API key authentication ───────────────────────────────────
async def get_api_key(request: Request) -> str:
    """If VALID_API_KEYS is empty, auth is bypassed (anonymous mode)."""
    if not VALID_API_KEYS:
        return "anonymous"
    key = request.headers.get("X-API-Key", "")
    if key not in VALID_API_KEYS:
        ip = request.client.host if request.client else "?"
        log.warning("auth_failed", extra={"ip": ip})
        raise HTTPException(401, "Invalid or missing X-API-Key header")
    return key


# ── Rate limiting (10 req/min per API key) ───────────────────
async def enforce_rate_limit(api_key: str) -> None:
    if not redis_pool:
        return
    minute = int(time.time() // 60)
    rkey   = f"rl:{api_key}:{minute}"
    count  = await redis_pool.incr(rkey)
    if count == 1:
        await redis_pool.expire(rkey, 70)   # slight buffer over 60 s
    if count > RATE_LIMIT:
        log.warning("rate_limited", extra={"api_key": api_key[:8], "count": count})
        raise HTTPException(429, f"Rate limit exceeded: {RATE_LIMIT} requests/minute")


# ── Cost guard ($10/month per API key) ───────────────────────
async def enforce_cost_limit(api_key: str) -> None:
    if not redis_pool:
        return
    ckey  = f"cost:{api_key}:{time.strftime('%Y-%m')}"
    spent = float(await redis_pool.get(ckey) or 0)
    if spent >= COST_LIMIT_USD:
        log.warning("cost_limit_reached", extra={"api_key": api_key[:8], "spent_usd": spent})
        raise HTTPException(402, f"Monthly cost limit ${COST_LIMIT_USD:.2f} reached")


async def _record_usage(api_key: str, in_tok: int, out_tok: int) -> None:
    if not redis_pool:
        return
    cost = in_tok * PRICE_IN + out_tok * PRICE_OUT
    ckey = f"cost:{api_key}:{time.strftime('%Y-%m')}"
    await redis_pool.incrbyfloat(ckey, cost)
    await redis_pool.expire(ckey, 35 * 24 * 3600)
    log.info("usage_recorded", extra={
        "api_key": api_key[:8], "in_tok": in_tok,
        "out_tok": out_tok, "cost_usd": round(cost, 6),
    })


# ── Schemas ──────────────────────────────────────────────────
class ChatRequest(BaseModel):
    session_id: str
    message: str


class ClearRequest(BaseModel):
    session_id: str


# ── SSE stream generator ─────────────────────────────────────
async def _chat_stream(
    session_id: str, user_message: str, api_key: str
) -> AsyncGenerator[str, None]:
    history = await _get_history(session_id)
    history.append({"role": "user", "content": user_message})
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + history

    in_tok = out_tok = 0
    full_text = ""

    try:
        stream = await oai.chat.completions.create(
            model=MODEL,
            messages=messages,
            stream=True,
            stream_options={"include_usage": True},
            max_tokens=1024,
            temperature=0.3,
        )

        async for chunk in stream:
            if chunk.usage:                         # final chunk carries usage
                in_tok  = chunk.usage.prompt_tokens
                out_tok = chunk.usage.completion_tokens
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                full_text += delta
                yield f"data: {json.dumps({'text': delta})}\n\n"

        history.append({"role": "assistant", "content": full_text})
        await _save_history(session_id, history)
        await _record_usage(api_key, in_tok, out_tok)
        yield "data: [DONE]\n\n"

    except Exception as exc:
        history.pop()          # rollback pending user message
        log.error("stream_error", extra={"error": str(exc)})
        yield f"data: {json.dumps({'error': str(exc)})}\n\n"


# ── Routes ───────────────────────────────────────────────────
@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.post("/chat")
async def chat(req: ChatRequest, api_key: str = Depends(get_api_key)):
    if not req.message.strip():
        raise HTTPException(400, "Message cannot be empty")
    await enforce_rate_limit(api_key)
    await enforce_cost_limit(api_key)
    log.info("chat_request", extra={"session": req.session_id[:8], "api_key": api_key[:8]})
    return StreamingResponse(
        _chat_stream(req.session_id, req.message, api_key),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/clear")
async def clear(req: ClearRequest, api_key: str = Depends(get_api_key)):
    if redis_pool:
        await redis_pool.delete(f"conv:{req.session_id}")
    return {"status": "cleared"}


@app.get("/health")
async def health():
    """Liveness probe — always returns 200 if the process is running."""
    return {"status": "ok"}


@app.get("/ready")
async def ready():
    """Readiness probe — checks Redis + OpenAI key before accepting traffic."""
    checks: dict[str, str] = {}
    checks["openai_key"] = "ok" if OPENAI_API_KEY else "missing"
    if redis_pool:
        try:
            await redis_pool.ping()
            checks["redis"] = "ok"
        except Exception:
            checks["redis"] = "unreachable"
    else:
        checks["redis"] = "not_configured"

    ok = all(v == "ok" for v in checks.values())
    status_code = 200 if ok else 503
    from fastapi.responses import JSONResponse
    return JSONResponse(
        {"status": "ready" if ok else "degraded", "checks": checks},
        status_code=status_code,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=PORT, reload=False)
