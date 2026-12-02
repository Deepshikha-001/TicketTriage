"""LLM providers (used only when AGENT_MODE=llm). LLM_PROVIDER: gemini | ollama.

All HTTP calls use only the standard library, so no extra SDK is needed.
"""
import json
import os
import re
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


def _post_json(url: str, payload: dict, headers: dict, timeout: int = 90) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise LLMError(f"LLM HTTP {exc.code}: {exc.read().decode('utf-8', 'ignore')[:300]}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise LLMError(f"Could not reach LLM service: {exc}") from exc


def generate_gemini(system: str, prompt: str) -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise LLMError("GEMINI_API_KEY is not set (see .env.example).")
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {"systemInstruction": {"parts": [{"text": system}]},
               "contents": [{"role": "user", "parts": [{"text": prompt}]}],
               "generationConfig": {"temperature": 0.1}}
    data = _post_json(url, payload, {"x-goog-api-key": key})
    try:
        return "".join(part.get("text", "") for part in data["candidates"][0]["content"]["parts"]).strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"Unexpected Gemini response: {str(data)[:300]}") from exc


def generate_ollama(system: str, prompt: str) -> str:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model = os.environ.get("OLLAMA_MODEL", "llama3.2")
    payload = {"model": model, "stream": False, "options": {"temperature": 0.1},
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    data = _post_json(f"{host}/api/chat", payload, {}, timeout=300)
    try:
        return data["message"]["content"].strip()
    except (KeyError, TypeError) as exc:
        raise LLMError(f"Unexpected Ollama response: {str(data)[:300]}") from exc


def generate(system: str, prompt: str) -> str:
    provider = os.environ.get("LLM_PROVIDER", "gemini").lower()
    if provider == "gemini":
        return generate_gemini(system, prompt)
    if provider == "ollama":
        return generate_ollama(system, prompt)
    raise LLMError(f"Unknown LLM_PROVIDER '{provider}'. Use gemini or ollama.")


def generate_json(system: str, prompt: str) -> dict:
    """Call the LLM and parse a JSON object from its reply (tolerates code fences)."""
    text = generate(system, prompt)
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise LLMError(f"No JSON object in LLM reply: {text[:200]}")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise LLMError(f"Invalid JSON from LLM: {exc}") from exc
