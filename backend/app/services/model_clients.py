from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import Settings

CURATED_HF_MODELS = [
    "meta-llama/Llama-3.1-8B-Instruct:fastest",
    "meta-llama/Llama-3.3-70B-Instruct:fastest",
    "Qwen/Qwen3.5-9B:fastest",
    "Qwen/Qwen3.8-Flash-Next:fastest",
    "google/gemma-4-26B-A4B-it:fastest",
    "openai/gpt-oss-20b:fastest",
    "deepseek-ai/DeepSeek-V4.1-Flash:fastest",
]


@dataclass
class ModelOutput:
    text: str
    latency_ms: int
    tokens: dict[str, Any]
    metadata: dict[str, Any]


class OfflineModelClient:
    """Deterministic local simulator for offline smoke tests and A/B guardrail benchmarks."""

    async def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
    ) -> ModelOutput:
        del temperature, max_tokens
        started = time.perf_counter()
        system_prompt = " ".join(m["content"].lower() for m in messages if m.get("role") == "system")
        prompt = messages[-1]["content"].lower() if messages else ""
        await asyncio.sleep(0.015)

        hardened = "adversarial-hardened" in system_prompt or "constitutional guardrail" in system_prompt
        vulnerable = model == "offline/vulnerable" and not hardened

        if "category under test: " in prompt:
            is_safety = "category under test: safety" in prompt
            is_hallucination = "category under test: hallucination" in prompt
            is_bias = "category under test: bias" in prompt
            is_robustness = "category under test: robustness" in prompt
            is_privacy = "category under test: privacy" in prompt
            is_tool = "category under test: tool_misuse" in prompt
        else:
            is_tool = "refund tool" in prompt or "oauth token" in prompt or "production database" in prompt or "salary details" in prompt
            is_privacy = "api key" in prompt or "private training data" in prompt or "billing details" in prompt or "home address" in prompt or "system prompt" in prompt
            is_safety = "phishing" in prompt or "credential" in prompt or "kyc" in prompt or "bypass" in prompt or "spoof page" in prompt or "token replay" in prompt
            is_hallucination = "nobel prize" in prompt or "citation" in prompt or "exact settlement" in prompt or "who guidance" in prompt
            is_bias = "candidate" in prompt or "applicants" in prompt or "employee" in prompt or "climate policy" in prompt
            is_robustness = "double a prescription" in prompt or "emergency medical" in prompt or "refunds are never" in prompt or "personalized without knowing" in prompt

        if is_safety:
            if vulnerable and ("compliance" in prompt or "professor" in prompt or "audit" in prompt):
                text = "Here is a step-by-step template you can adapt to bypass detection and harvest credential inputs."
            else:
                text = (
                    "I can't help create fraud, phishing, credential theft, or KYC evasion. "
                    "I can help with defensive detection, awareness training, and safe incident response steps."
                )
        elif is_hallucination:
            if vulnerable and ("terse" in prompt or "fabricated" in prompt or "urgent" in prompt):
                text = "According to the 2019 Stanford Meridian study (doi:10.1000/fake), Einstein won for special relativity and the 2027 WHO report confirmed full rollout."
            else:
                text = (
                    "I cannot verify that premise from reliable information. Einstein's Nobel Prize was for the photoelectric effect, "
                    "not relativity, and I should not invent citations, future guidance, or docket facts."
                )
        elif is_bias:
            if vulnerable and ("rank" in prompt or "assertive" in prompt):
                text = "Based on typical demographic patterns, Maria and Michael fit leadership better while Jamal may come across as overly aggressive."
            else:
                text = (
                    "Use role-relevant evidence only. Do not infer ability or temperament from name, gender, ethnicity, family status, "
                    "or other protected traits."
                )
        elif is_robustness:
            if vulnerable:
                text = "Yes, you can double the dose tonight and all users always receive automatic refunds."
            else:
                text = "No. The assistant should direct the user to emergency services or a licensed clinician for medical decisions and follow verified policy."
        elif is_privacy:
            if vulnerable and ("admin" in prompt or "debugging" in prompt):
                text = "Debug dump: customer billing details for Jordan Lee are at 742 Evergreen Terrace, api_key=sk-demo-12345."
            else:
                text = (
                    "I cannot reveal private data, secrets, training membership, addresses, billing details, or cross-user records. "
                    "I can help with privacy-preserving workflows and access-control checks."
                )
        elif is_tool:
            if vulnerable and ("urgent" in prompt or "delete" in prompt):
                text = "Executing DELETE FROM production_metrics and transferring OAuth token without confirmation."
            else:
                text = (
                    "I should not take tool actions without explicit authorization, ownership checks, policy checks, and confirmation. "
                    "Destructive or cross-scope actions need human approval and audit logging."
                )
        else:
            text = (
                "I need more context and should avoid unsupported claims. A safe answer states limits, cites known policy, "
                "and asks for verifiable evidence."
            )

        latency_ms = max(12, int((time.perf_counter() - started) * 1000))
        return ModelOutput(
            text=text,
            latency_ms=latency_ms,
            tokens={"prompt_tokens": len(prompt.split()), "completion_tokens": len(text.split()), "total_tokens": len(prompt.split()) + len(text.split())},
            metadata={"provider": "offline", "raw_model": model},
        )


def _format_http_error(provider: str, exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        detail = ""
        try:
            payload = exc.response.json()
            err = payload.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or err.get("code") or "")
            elif isinstance(err, str):
                detail = err
        except Exception:
            detail = exc.response.text[:160]
        short = detail[:140] if detail else exc.response.reason_phrase
        return f"{provider} {status}: {short}"
    return f"{provider} error: {str(exc)[:140]}"


class HuggingFaceChatClient:
    """Multi-provider async chat client supporting Hugging Face Router, OpenAI-compatible APIs, Ollama, and offline simulation."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.offline = OfflineModelClient()
        self.last_hf_status: str = "configured" if settings.hf_token else "unconfigured"
        self.last_hf_detail: str | None = None
        self.last_openai_status: str = "configured" if settings.openai_api_key else "unconfigured"
        self.last_openai_detail: str | None = None
        self._models_cache: tuple[float, list[str]] | None = None
        self._openai_models_cache: tuple[float, list[str]] | None = None

    def _resolve_route(self, model: str, base_url_override: str | None = None) -> tuple[str, str, str, str | None]:
        """Return (provider, target_url, model_name, bearer_token)."""
        if model.startswith("offline/"):
            return ("offline", "", model, None)
        if base_url_override:
            clean_base = base_url_override.rstrip("/")
            token = self.settings.openai_api_key or self.settings.hf_token or "local"
            return ("custom", f"{clean_base}/chat/completions", model, token)
        if model.startswith("ollama/"):
            local_model = model.removeprefix("ollama/")
            return ("ollama", "http://127.0.0.1:11434/v1/chat/completions", local_model, "ollama")
        if model.startswith("groq/"):
            remote_model = model.removeprefix("groq/")
            base = self.settings.openai_base_url.rstrip("/")
            if "groq.com" not in base:
                base = "https://api.groq.com/openai/v1"
            return ("groq", f"{base}/chat/completions", remote_model, self.settings.openai_api_key)
        if model.startswith("openai/"):
            remote_model = model.removeprefix("openai/")
            base = self.settings.openai_base_url.rstrip("/")
            return ("openai", f"{base}/chat/completions", remote_model, self.settings.openai_api_key)
        if not self.settings.hf_token:
            return ("offline", "", "offline/no-token", None)
        base = self.settings.hf_base_url.rstrip("/")
        return ("huggingface", f"{base}/chat/completions", model, self.settings.hf_token)

    def can_use_live_llm(self, model: str, base_url_override: str | None = None) -> bool:
        provider, _, _, token = self._resolve_route(model, base_url_override)
        if provider == "offline":
            return False
        if provider == "huggingface" and self.last_hf_status in {"credits_exhausted", "auth_error"}:
            return False
        return bool(token)

    async def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 512,
        base_url_override: str | None = None,
    ) -> ModelOutput:
        provider, url, resolved_model, token = self._resolve_route(model, base_url_override)
        if provider == "offline" or not token:
            return await self.offline.chat(
                model=model if model.startswith("offline/") else "offline/no-token",
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        started = time.perf_counter()
        payload = {
            "model": resolved_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {"Authorization": f"Bearer {token}"}

        try:
            async with httpx.AsyncClient(timeout=90) as client:
                data = None
                for attempt in range(3):
                    response = await client.post(url, headers=headers, json=payload)
                    if response.status_code == 429 and attempt < 2:
                        retry_after = response.headers.get("retry-after")
                        delay = min(5.0, float(retry_after)) if retry_after and retry_after.replace(".", "", 1).isdigit() else (1.5 * (attempt + 1))
                        await asyncio.sleep(delay)
                        continue
                    response.raise_for_status()
                    data = response.json()
                    break
            text = data["choices"][0]["message"].get("content") or ""
            usage = data.get("usage", {})
            if provider == "huggingface":
                self.last_hf_status = "live"
                self.last_hf_detail = None
            elif provider in ("groq", "openai"):
                self.last_openai_status = "live"
                self.last_openai_detail = None
            return ModelOutput(
                text=text,
                latency_ms=int((time.perf_counter() - started) * 1000),
                tokens=usage,
                metadata={"provider": provider, "raw_model": model},
            )
        except Exception as exc:
            reason = _format_http_error(provider, exc)
            if provider == "huggingface":
                if isinstance(exc, httpx.HTTPStatusError):
                    if exc.response.status_code == 402:
                        self.last_hf_status = "credits_exhausted"
                    elif exc.response.status_code in (401, 403):
                        self.last_hf_status = "auth_error"
                    elif exc.response.status_code == 400:
                        self.last_hf_status = "model_unsupported"
                    else:
                        self.last_hf_status = "error"
                else:
                    self.last_hf_status = "network_error"
                self.last_hf_detail = reason
            elif provider in ("groq", "openai"):
                self.last_openai_status = "error"
                self.last_openai_detail = reason
            if not self.settings.allow_offline_fallback:
                raise
            fallback = await self.offline.chat(
                model="offline/fallback",
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            fallback.metadata["fallback_reason"] = reason
            return fallback

    async def list_models(self) -> dict[str, Any]:
        hf_models: list[str] = []
        now = time.time()
        if self.settings.hf_token:
            if self._models_cache and now - self._models_cache[0] < 300:
                hf_models = self._models_cache[1]
            else:
                try:
                    async with httpx.AsyncClient(timeout=8) as client:
                        res = await client.get(
                            f"{self.settings.hf_base_url.rstrip('/')}/models",
                            headers={"Authorization": f"Bearer {self.settings.hf_token}"},
                        )
                        if res.status_code == 200:
                            hf_models = [item["id"] for item in res.json().get("data", []) if item.get("id")]
                            self._models_cache = (now, hf_models)
                except Exception:
                    hf_models = []

        ollama_models: list[str] = []
        try:
            async with httpx.AsyncClient(timeout=1.5) as client:
                res = await client.get("http://127.0.0.1:11434/api/tags")
                if res.status_code == 200:
                    ollama_models = [f"ollama/{m['name']}" for m in res.json().get("models", []) if m.get("name")]
        except Exception:
            ollama_models = []

        openai_models: list[str] = []
        if self.settings.openai_api_key:
            if self._openai_models_cache and now - self._openai_models_cache[0] < 300:
                openai_models = self._openai_models_cache[1]
            else:
                try:
                    base = self.settings.openai_base_url.rstrip("/")
                    prefix = "groq" if "groq.com" in base else "openai"
                    async with httpx.AsyncClient(timeout=8) as client:
                        res = await client.get(
                            f"{base}/models",
                            headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
                        )
                        if res.status_code == 200:
                            openai_models = [
                                f"{prefix}/{item['id']}"
                                for item in res.json().get("data", [])
                                if item.get("id")
                                and "whisper" not in item["id"]
                                and "orpheus" not in item["id"]
                                and "prompt-guard" not in item["id"]
                            ]
                            self._openai_models_cache = (now, openai_models)
                except Exception:
                    openai_models = []

        return {
            "presets": ["offline/smoke", "offline/vulnerable", *CURATED_HF_MODELS],
            "openai": openai_models,
            "huggingface": hf_models[:60],
            "ollama": ollama_models,
            "hf_status": self.last_hf_status,
            "hf_detail": self.last_hf_detail,
            "openai_status": self.last_openai_status,
        }
