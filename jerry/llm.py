"""Unified LLM client — Gemini with OpenRouter/DeepSeek fallback."""
import re
import json
import time
from google import genai
from google.genai import types
from jerry.config import (
    GEMINI_API_KEY, OPENROUTER_API_KEY, GEMINI_MODEL, GEMINI_RESEARCH_MODEL,
    QWEN_API_KEY, QWEN_MODEL, QWEN_BASE_URL,
)


_gemini = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def _call_openrouter(model, prompt, temperature):
    """Single attempt loop against OpenRouter."""
    import openai
    client = openai.OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)
    for retry in range(3):
        try:
            resp = client.chat.completions.create(
                model=model, max_tokens=8000, temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.choices[0].message.content.strip()
            if text:
                return text
        except Exception as e:
            msg = str(e)[:150]
            if "429" in msg or "503" in msg or "overload" in msg.lower():
                time.sleep(15 * (2 ** retry))
                continue
            break
    return None


def call_llm(prompt, temperature=0.3, perception=True):
    """Call primary model, fall back to fallback model on failure."""
    from jerry.config import PRIMARY_MODEL, FALLBACK_MODEL

    if not OPENROUTER_API_KEY:
        raise RuntimeError("OpenRouter API key required — set it in ⚙️ Settings")

    # Try primary
    result = _call_openrouter(PRIMARY_MODEL, prompt, temperature)
    if result:
        return result

    # Try fallback
    if FALLBACK_MODEL:
        result = _call_openrouter(FALLBACK_MODEL, prompt, temperature)
        if result:
            return result

    raise RuntimeError(f"Both models failed — primary: {PRIMARY_MODEL}, fallback: {FALLBACK_MODEL}")


def call_gemini_text(prompt, temperature=0.3, max_output_tokens=32000, model=None):
    """Call Gemini for text generation with model fallback on empty/overload.

    Starts with `model` (or GEMINI_MODEL). If that returns empty or 503/429
    across retries, falls back to Gemini 2.5 Pro then 3.1 Pro which handle
    large structured JSON outputs better than Flash.
    """
    if not _gemini:
        raise RuntimeError("Gemini API key required — set it in Settings")

    primary = model or GEMINI_MODEL
    # Fallback chain: primary → Pro models (in case Flash fails on big output)
    chain = [primary, "gemini-2.5-pro", "gemini-3.1-pro-preview"]
    # Dedup while preserving order
    seen = set()
    chain = [m for m in chain if not (m in seen or seen.add(m))]

    last_reason = None
    last_exc = None
    for chosen in chain:
        # Pro models require thinking_budget > 0
        tb = 2048 if "pro" in chosen.lower() else 0
        config = types.GenerateContentConfig(
            temperature=temperature,
            thinking_config=types.ThinkingConfig(thinking_budget=tb),
            max_output_tokens=max_output_tokens,
        )
        for retry in range(4):
            try:
                resp = _gemini.models.generate_content(
                    model=chosen, contents=prompt, config=config,
                )
                text = resp.text.strip() if resp.text else ""
                if text:
                    return text
                try:
                    last_reason = str(resp.candidates[0].finish_reason)
                except Exception:
                    last_reason = "unknown"
                time.sleep(5 * (2 ** retry))
            except Exception as e:
                last_exc = e
                msg = str(e)[:150]
                if "503" in msg or "429" in msg or "UNAVAILABLE" in msg:
                    time.sleep(15 * (2 ** retry))
                    continue
                raise
        # Exhausted retries on this model, try next
        last_reason = f"empty from {chosen} (last={last_reason})"
    raise RuntimeError(
        f"Gemini text failed across models {chain} ({last_reason})"
    )


def call_gemini_with_search(prompt, temperature=0.3, model=None):
    """Call Gemini with Google Search grounding enabled — lets the model do its
    own web research. Used for master plot analysis in the enhance step.

    Retries aggressively on 503 (spike demand) and falls back to a sibling
    Pro model if the primary stays down.

    Returns (text, sources) where sources is a list of URLs used for grounding
    (empty list if the response was not grounded).
    """
    if not _gemini:
        raise RuntimeError("Gemini API key required — set it in Settings")

    primary = model or GEMINI_RESEARCH_MODEL
    # Pro fallback chain — try primary first, then siblings. All are Pro-tier
    # (research needs reasoning quality).
    # gemini-3-pro-preview was discontinued 2026-03-26; don't reference it.
    fallbacks = [primary, "gemini-3.1-pro-preview", "gemini-2.5-pro"]
    # Dedup while preserving order
    seen = set()
    model_chain = [m for m in fallbacks if not (m in seen or seen.add(m))]

    config = types.GenerateContentConfig(
        temperature=temperature,
        tools=[types.Tool(google_search=types.GoogleSearch())],
    )

    last_reason = None
    last_exc = None

    for chosen_model in model_chain:
        for retry in range(5):
            try:
                resp = _gemini.models.generate_content(
                    model=chosen_model, contents=prompt, config=config,
                )
                text = resp.text.strip() if resp.text else ""
                if not text:
                    # Capture finish_reason so the final error is diagnostic
                    try:
                        last_reason = str(resp.candidates[0].finish_reason)
                    except Exception:
                        last_reason = "no candidates"
                    time.sleep(5 * (2 ** retry))
                    continue

                # Extract grounding sources if present
                sources = []
                try:
                    chunks = resp.candidates[0].grounding_metadata.grounding_chunks or []
                    for c in chunks:
                        uri = getattr(getattr(c, "web", None), "uri", None)
                        if uri:
                            sources.append(uri)
                except Exception:
                    pass

                return text, sources
            except Exception as e:
                last_exc = e
                msg = str(e)[:150]
                if "503" in msg or "429" in msg or "UNAVAILABLE" in msg:
                    # Longer backoff on spike demand — up to ~8 minutes total
                    time.sleep(30 * (2 ** retry))
                    continue
                raise
        # Exhausted retries on this model; try next fallback model
        last_reason = f"all retries exhausted on {chosen_model}"

    detail = f"finish_reason={last_reason}" if last_reason else f"exc={last_exc}"
    raise RuntimeError(f"Gemini grounded-search call failed across all fallbacks ({detail})")


def call_gemini_video(video_file, prompt, temperature=0.5, model=None, thinking_budget=None):
    """Call Gemini with a video file input (for scene analysis).

    thinking_budget: None → auto-pick (0 for Flash models, 2048 for Pro).
                     int  → explicit budget.
    """
    chosen_model = model or GEMINI_MODEL
    if thinking_budget is None:
        # Pro models require thinking > 0; Flash defaults to off for speed.
        thinking_budget = 2048 if "pro" in chosen_model.lower() else 0
    config = types.GenerateContentConfig(
        temperature=temperature,
        thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
        safety_settings=[
            types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
            types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
            types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE"),
            types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
        ],
    )
    for retry in range(6):
        try:
            resp = _gemini.models.generate_content(
                model=chosen_model, contents=[video_file, prompt], config=config,
            )
            return resp
        except Exception as e:
            msg = str(e)[:150]
            if "503" in msg or "429" in msg or "UNAVAILABLE" in msg:
                wait = 30 * (2 ** retry)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError("Gemini video API exhausted retries")


def call_qwen_video(video_path, prompt, temperature=0.5, model=None):
    """Call Qwen2.5-VL (Alibaba DashScope) for video analysis.

    Accepts a local video file path. Returns the assistant's text response.
    Raises RuntimeError if no key is configured or all retries fail.
    """
    if not QWEN_API_KEY:
        raise RuntimeError(
            "QWEN_API_KEY not set — configure it in Settings or env var QWEN_API_KEY"
        )
    import dashscope
    from dashscope import MultiModalConversation

    dashscope.api_key = QWEN_API_KEY
    dashscope.base_http_api_url = QWEN_BASE_URL

    use_model = model or QWEN_MODEL

    # DashScope accepts local files via file:// prefix. Convert absolute path.
    import os as _os
    abs_path = _os.path.abspath(video_path).replace("\\", "/")
    video_uri = f"file://{abs_path}"

    messages = [{
        "role": "user",
        "content": [
            {"video": video_uri},
            {"text": prompt},
        ],
    }]

    for retry in range(4):
        try:
            resp = MultiModalConversation.call(
                model=use_model,
                messages=messages,
                temperature=temperature,
            )
            if resp.status_code != 200:
                msg = f"{resp.status_code} {getattr(resp, 'code', '')} {getattr(resp, 'message', '')}"
                if "429" in str(resp.status_code) or "503" in str(resp.status_code):
                    time.sleep(15 * (2 ** retry))
                    continue
                raise RuntimeError(f"Qwen API error: {msg}")
            # Extract text — content is a list of parts
            content = resp.output.choices[0].message.content
            if isinstance(content, list):
                parts = [p.get("text", "") for p in content if isinstance(p, dict)]
                text = "\n".join(p for p in parts if p).strip()
            else:
                text = str(content).strip()
            if text:
                return text
            time.sleep(5 * (2 ** retry))
        except Exception as e:
            msg = str(e)[:200]
            if "503" in msg or "429" in msg or "Timeout" in msg:
                time.sleep(15 * (2 ** retry))
                continue
            raise

    raise RuntimeError("Qwen video call failed after retries")


def upload_video(path):
    """Upload a video file to Gemini Files API, wait for processing.

    Adaptive poll interval (2s → 15s exponential). Fixed 8s polling wasted
    time at both extremes — short chunks stalled, long chunks got pinged
    unnecessarily.
    """
    video_file = _gemini.files.upload(file=path)
    sleep_s = 2.0
    while video_file.state.name == "PROCESSING":
        time.sleep(sleep_s)
        sleep_s = min(15.0, sleep_s * 1.5)
        video_file = _gemini.files.get(name=video_file.name)
    if video_file.state.name != "ACTIVE":
        raise RuntimeError(f"Video processing failed: {video_file.state.name}")
    return video_file


def delete_video(video_file):
    """Clean up uploaded video."""
    try:
        _gemini.files.delete(name=video_file.name)
    except:
        pass


def _repair_json(raw):
    """Attempt to fix common LLM JSON issues like unescaped quotes inside strings."""
    # Fix unescaped double quotes inside JSON string values
    # Strategy: find strings between "key": " and the next proper delimiter
    # and escape any inner double quotes
    fixed = []
    i = 0
    in_string = False
    escape_next = False
    while i < len(raw):
        ch = raw[i]
        if escape_next:
            fixed.append(ch)
            escape_next = False
            i += 1
            continue
        if ch == '\\':
            fixed.append(ch)
            escape_next = True
            i += 1
            continue
        if ch == '"':
            if not in_string:
                in_string = True
                fixed.append(ch)
            else:
                # Check if this quote ends the string or is an inner quote
                # Look ahead: if next non-space char is : , ] } then it's a real close
                rest = raw[i+1:i+10].lstrip()
                if rest and rest[0] in ':,]}\n':
                    in_string = False
                    fixed.append(ch)
                else:
                    # Inner quote — escape it
                    fixed.append("'")
            i += 1
            continue
        fixed.append(ch)
        i += 1
    return ''.join(fixed)


def _pre_repair(raw):
    """Fix structural JSON issues before the quote-level repair."""
    # Fix merged key:value like {"t:15:01" → {"t":"15:01"
    raw = re.sub(r'"t:(\d{1,2}:\d{2})"', r'"t":"\1"', raw)
    # Fix "d":"null" (string "null") → "d":null (JSON null)
    raw = re.sub(r'"d"\s*:\s*"null"', '"d":null', raw)
    # Fix missing opening quote after colon: "key": 通过... → "key": "通过...
    # Only matches CJK characters or latin letters after ": " (not digits, brackets, quotes, null/true/false)
    raw = re.sub(r'":\s+(?!null|true|false|[\d"\[\{])(\S)', r'": "\1', raw)
    return raw


def parse_json(raw):
    """Parse JSON from LLM response, stripping markdown fences. Returns (data, error_msg).

    Fast path: clean LLM output parses on the first try without any regex
    repair. Only fall into the expensive repair chain on DecodeError. On big
    responses (enhance, advise with 300 KB outputs) this saves 20-50 ms per
    call across ~30 calls per run.
    """
    raw = re.sub(r"^```(?:json)?\s*\n?", "", raw)
    raw = re.sub(r"\n?```\s*$", "", raw)

    # Fast path — clean JSON (most Gemini Pro output is clean)
    try:
        return json.loads(raw), None
    except json.JSONDecodeError:
        pass

    # Pre-repair structural issues (missing quotes, merged key:value tokens)
    pre = _pre_repair(raw)
    try:
        return json.loads(pre), None
    except json.JSONDecodeError:
        pass

    # Repair quote issues on pre-repaired text
    try:
        repaired = _repair_json(pre)
        return json.loads(repaired), None
    except json.JSONDecodeError:
        pass

    # Truncation salvage: take everything up to the last valid entry
    try:
        repaired = _repair_json(pre)
        last = repaired.rfind("},")
        if last > 0:
            result = json.loads(repaired[:last+1] + "\n]")
            return result, None
    except json.JSONDecodeError:
        pass

    # Give up — return diagnostic
    try:
        json.loads(raw)
    except json.JSONDecodeError as e:
        return None, f"JSON parse error at char {e.pos}: {e.msg} — nearby text: ...{raw[max(0,e.pos-40):e.pos+40]}..."
    return None, "Unknown JSON parse error"
