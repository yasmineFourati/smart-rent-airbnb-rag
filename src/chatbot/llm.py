"""Client LLM — **Ollama local CPU**, modèle `llama3.2:1b`, `num_gpu=0`.

Unique LLM génératif autorisé. Aucun autre LLM. Aucun embedding (Qwen3
Embedding exclu). Aucun téléchargement automatique. Aucun accès internet.
Aucun secret / clé API. Le fonctionnement normal de SmartRent ne dépend pas
d'Ollama : erreurs renvoyées proprement.

- `OLLAMA_BASE_URL` : `http://localhost:11434`.
- `OLLAMA_MODEL` : `llama3.2:1b`.
- `OLLAMA_TIMEOUT_SECONDS` : 60.
- `OLLAMA_RETRIES` : 1 retry **borné** en cas d'erreur transitoire.
- `options.num_gpu = 0`, `options.temperature = 0.2`, `options.num_ctx`,
  `options.num_predict`. 
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:1b")
OLLAMA_TIMEOUT_SECONDS = float(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "60"))
OLLAMA_RETRIES = int(os.environ.get("OLLAMA_RETRIES", "1"))
OLLAMA_TEMPERATURE = float(os.environ.get("OLLAMA_TEMPERATURE", "0.2"))
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "4096"))
OLLAMA_NUM_PREDICT = int(os.environ.get("OLLAMA_NUM_PREDICT", "700"))

MODEL = OLLAMA_MODEL   # alias


class OllamaError(RuntimeError):
    """Erreur claire Ollama / modèle / réponse invalide / timeout."""


def _model_names(payload: dict[str, Any]) -> list[str]:
    models = payload.get("models") or []
    names = []
    for m in models:
        if isinstance(m, dict):
            name = m.get("name") or m.get("model") or ""
            if name:
                names.append(str(name))
    return names


def model_available(model: str = OLLAMA_MODEL, timeout: float = 5.0) -> bool:
    """Vérifie qu'Ollama répond + que `model` est présent. Ne télécharge
    rien. `llama3.2:1b` et `llama3.2:1b:latest` acceptés."""
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout)
        r.raise_for_status()
        names = _model_names(r.json())
    except Exception:
        return False
    wanted = {model, model + ":latest"}
    for name in names:
        if name in wanted or name.startswith(model + ":"):
            return True
    return False


def is_ollama_available(timeout: float = 3.0) -> bool:
    """Ollama service reachable (sans vérifier le modèle)."""
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=timeout)
        return r.status_code == 200
    except Exception:
        return False


def chat(
    messages: list[dict[str, str]],
    *,
    model: str = OLLAMA_MODEL,
    timeout: float | None = None,
    retries: int | None = None,
    temperature: float | None = None,
    num_ctx: int | None = None,
    num_predict: int | None = None,
) -> str:
    """Appel `POST /api/chat`, `stream=False`, CPU `num_gpu=0`. Retry borné.
    Lève `OllamaError`. Ne renvoie jamais une chaîne vide comme succès."""
    timeout_seconds = OLLAMA_TIMEOUT_SECONDS if timeout is None else timeout
    n_retries = OLLAMA_RETRIES if retries is None else max(0, int(retries))
    options = {
        "num_gpu": 0,                     # CPU only (jamais GPU)
        "temperature": OLLAMA_TEMPERATURE if temperature is None else temperature,
        "num_ctx": OLLAMA_NUM_CTX if num_ctx is None else num_ctx,
        "num_predict": OLLAMA_NUM_PREDICT if num_predict is None else num_predict,
    }
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": options,
        "keep_alive": "5m",
    }

    last_error: Exception | None = None
    attempts = n_retries + 1
    for attempt in range(attempts):
        try:
            response = requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json=payload,
                timeout=timeout_seconds,
            )
            if response.status_code == 404:
                raise OllamaError(
                    f"Modèle « {model} » introuvable dans Ollama. "
                    "Vérifier `ollama list`. Aucun téléchargement automatique."
                )
            response.raise_for_status()
            data = response.json()
            message = data.get("message") or {}
            content = message.get("content") or data.get("response") or ""
            if not isinstance(content, str) or not content.strip():
                raise OllamaError("Réponse LLM vide ou invalide.")
            return content.strip()
        except OllamaError as exc:
            last_error = exc
            # erreur "non transitoire" (modèle absent) : pas de retry inutile
            if "introuvable" in str(exc):
                break
            if attempt + 1 < attempts:
                time.sleep(0.5 * (attempt + 1))
                continue
            break
        except requests.Timeout as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(0.5 * (attempt + 1))
                continue
            break
        except requests.RequestException as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(0.5 * (attempt + 1))
                continue
            break
        except (ValueError, KeyError, TypeError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(0.5 * (attempt + 1))
                continue
            break

    raise OllamaError(
        f"Ollama indisponible / échec génération : {type(last_error).__name__}: {last_error}"
    )


def generate_answer(messages: list[dict[str, str]]) -> str:
    """Alias."""
    return chat(messages)
