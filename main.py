import time
import uuid
import asyncio
from datetime import datetime, timezone

from anthropic import (
    AsyncAnthropic,
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)
from fastapi import FastAPI, HTTPException, Body, Header
from dotenv import load_dotenv
import os

from db import init_db, log_request
from rate_limiter import check_and_reserve, refund, _refill, _get_bucket
from quality_check import is_low_quality
from groq_fallback import call_groq_fallback

load_dotenv(override=True)

app = FastAPI(title="LLM Gateway v0")
client = AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

FALLBACK_TRIGGERS = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)

init_db()


@app.get("/health")
def health():
    return {"status": "ok", "api_key_loaded": bool(os.environ.get("ANTHROPIC_API_KEY"))}


def _new_log_entry(request_id: str, body: dict) -> dict:
    return {
        "request_id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": body.get("model"),
        "status": "error",
        "latency_ms": None,
        "input_tokens": None,
        "output_tokens": None,
        "stop_reason": None,
        "prompt": str(body.get("messages")),
        "response_text": None,
        "error": None,
        "served_by": None,
        "quality_flag": None,
    }


async def _write_log(log_entry: dict, start: float, updates: dict):
    log_entry["latency_ms"] = (time.perf_counter() - start) * 1000
    log_entry.update(updates)
    await asyncio.to_thread(log_request, log_entry)


async def _call_groq_and_check(body: dict, user_id: str, max_tokens: int):
    """Calls Groq, refunds whatever wasn't used, and runs the same quality check on its answer."""
    groq_result = await call_groq_fallback(body)
    actual_model = groq_result.pop("_actual_model")

    groq_total = groq_result["usage"]["input_tokens"] + groq_result["usage"]["output_tokens"]
    groq_refund = max_tokens - groq_total
    if groq_refund > 0:
        refund(user_id, groq_refund)

    groq_text = groq_result["content"][0]["text"]
    groq_low_quality, groq_reason = is_low_quality(groq_text, groq_result["stop_reason"])

    return groq_result, actual_model, groq_low_quality, groq_reason


# ---------- the route ----------

@app.post("/v1/messages")
async def proxy_messages(payload: dict = Body(...), x_user_id: str = Header(alias="X-User-Id")):
    body = payload
    user_id = x_user_id
    max_tokens = body.get("max_tokens", 0)

    try:
        allowed, bucket = check_and_reserve(user_id, max_tokens)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown user_id: {user_id}")

    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. {bucket['tokens']:.0f} tokens left, need {max_tokens}.",
        )

    request_id = str(uuid.uuid4())
    start = time.perf_counter()
    log_entry = _new_log_entry(request_id, body)

    # ---- 1. Call Claude (primary provider) ----
    try:
        response = await client.messages.create(**body)

    except FALLBACK_TRIGGERS as anthropic_error:
        # Claude is unavailable (down / overloaded / rate-limited) — go straight to Groq
        try:
            groq_result, actual_model, _, _ = await _call_groq_and_check(body, user_id, max_tokens)
            await _write_log(log_entry, start, {
                "status": "success",
                "input_tokens": groq_result["usage"]["input_tokens"],
                "output_tokens": groq_result["usage"]["output_tokens"],
                "stop_reason": groq_result["stop_reason"],
                "response_text": groq_result["content"][0]["text"],
                "served_by": actual_model,
                "quality_flag": "claude_unavailable",
            })
            return groq_result
        except Exception as groq_error:
            refund(user_id, max_tokens)
            await _write_log(log_entry, start, {
                "error": f"Anthropic failed: {anthropic_error}; Groq fallback failed: {groq_error}",
            })
            raise HTTPException(status_code=502, detail="Both primary and fallback providers failed")

    except Exception as e:
        # Bad request, auth failure, etc. — not a fallback case, just fail
        refund(user_id, max_tokens)
        await _write_log(log_entry, start, {"error": str(e)})
        raise HTTPException(status_code=502, detail=str(e))

    # ---- 2. Claude succeeded — refund whatever wasn't used ----
    response_text = "".join(block.text for block in response.content if block.type == "text")
    actual_total = response.usage.input_tokens + response.usage.output_tokens
    refund_amount = max_tokens - actual_total
    if refund_amount > 0:
        refund(user_id, refund_amount)

    claude_fields = {
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "stop_reason": response.stop_reason,
        "response_text": response_text,
        "served_by": body.get("model"),
    }

    # ---- 3. Quality check ----
    low_quality, reason = is_low_quality(response_text, response.stop_reason)

    if not low_quality:
        await _write_log(log_entry, start, {"status": "success", "quality_flag": None, **claude_fields})
        return response.model_dump()

    # ---- 4. Claude's answer was flagged — retry on Groq, only if there's budget ----
    retry_allowed, _ = check_and_reserve(user_id, max_tokens)

    if not retry_allowed:
        await _write_log(log_entry, start, {
            "status": "success",
            "quality_flag": f"{reason} (no budget for retry)",
            **claude_fields,
        })
        return response.model_dump()

    try:
        groq_result, actual_model, groq_low_quality, groq_reason = await _call_groq_and_check(body, user_id, max_tokens)

        flag = f"retried after claude:{reason}"
        flag += f"; groq also flagged:{groq_reason}" if groq_low_quality else "; groq passed"

        await _write_log(log_entry, start, {
            "status": "success",
            "input_tokens": groq_result["usage"]["input_tokens"],
            "output_tokens": groq_result["usage"]["output_tokens"],
            "stop_reason": groq_result["stop_reason"],
            "response_text": groq_result["content"][0]["text"],
            "served_by": actual_model,
            "quality_flag": flag,
        })
        return groq_result  # returned even if also flawed — one retry only, per your rule

    except Exception as groq_error:
        # Groq itself failed outright — give back the retry reservation, hand back Claude's flawed answer
        refund(user_id, max_tokens)
        await _write_log(log_entry, start, {
            "status": "success",
            "quality_flag": f"{reason} (retry call failed: {groq_error})",
            **claude_fields,
        })
        return response.model_dump()


@app.get("/debug/bucket/{user_id}")
def debug_bucket(user_id: str):
    _refill(user_id)
    return _get_bucket(user_id)


@app.post("/debug/test-groq")
async def test_groq(payload: dict = Body(...)):
    return await call_groq_fallback(payload)