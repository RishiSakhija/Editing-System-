"""
AutoEdit Pro — LLM Client (Ollama)
Structured JSON output for edit decisions with fallback handling.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from autoedit.config import get_settings
from autoedit.decision.edit_schema import (
    EDIT_DECISION_JSON_SCHEMA,
    DecisionPrompt,
    EditDecisionList,
)
from autoedit.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LLMResponse:
    """LLM response with parsed data."""
    raw: str
    parsed: EditDecisionList | None
    success: bool
    error: str | None = None
    model: str = ""
    processing_time_ms: float = 0.0


class OllamaClient:
    """
    Ollama client for structured edit decisions.
    Uses JSON schema enforcement for reliable output.
    """

    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "qwen2.5:7b-instruct-q4_K_M",
        fallback_models: list[str] | None = None,
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_tokens: int = 4096,
        timeout: float = 120.0,
        num_ctx: int = 8192,
        num_batch: int = 512,
        num_gpu_layers: int = -1,
    ):
        self.host = host.rstrip("/")
        self.model = model
        self.fallback_models = fallback_models or [
            "llama3.2:3b-instruct-q4_K_M",
            "qwen2.5:3b-instruct-q4_K_M",
        ]
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.num_batch = num_batch
        self.num_gpu_layers = num_gpu_layers

        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "OllamaClient":
        self._client = httpx.AsyncClient(timeout=self.timeout)
        return self

    async def __aexit__(self, *args) -> None:
        if self._client:
            await self._client.aclose()

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def generate(
        self,
        prompt: DecisionPrompt,
        model: str | None = None,
        schema: dict | None = None,
    ) -> LLMResponse:
        """
        Generate structured output from prompt.

        Args:
            prompt: DecisionPrompt with system, user, schema
            model: Override model (uses default if None)
            schema: JSON schema for output (uses default if None)

        Returns:
            LLMResponse with parsed EditDecisionList
        """
        import time
        start = time.perf_counter()

        model = model or self.model
        schema = schema or EDIT_DECISION_JSON_SCHEMA

        client = await self._get_client()

        # Build request
        payload = {
            "model": model,
            "prompt": prompt.user,
            "system": prompt.system,
            "format": schema,
            "options": {
                "temperature": self.temperature,
                "top_p": self.top_p,
                "num_predict": self.max_tokens,
                "num_ctx": self.num_ctx,
                "num_batch": self.num_batch,
                "num_gpu_layers": self.num_gpu_layers,
            },
            "stream": False,
        }

        logger.debug("llm_request", model=model, prompt_len=len(prompt.user))

        try:
            response = await client.post(
                f"{self.host}/api/generate",
                json=payload,
                timeout=self.timeout,
            )

            if response.status_code != 200:
                error = f"Ollama HTTP {response.status_code}: {response.text}"
                logger.error("llm_http_error", error=error)
                return LLMResponse(
                    raw="",
                    parsed=None,
                    success=False,
                    error=error,
                    model=model,
                    processing_time_ms=(time.perf_counter() - start) * 1000,
                )

            data = response.json()
            raw_text = data.get("response", "")

            processing_time = (time.perf_counter() - start) * 1000

            # Parse JSON response
            try:
                parsed_data = json.loads(raw_text)
                decision_list = EditDecisionList(**parsed_data)
                logger.info("llm_success", model=model, decisions=len(decision_list.decisions), time_ms=processing_time)
                return LLMResponse(
                    raw=raw_text,
                    parsed=decision_list,
                    success=True,
                    model=model,
                    processing_time_ms=processing_time,
                )
            except json.JSONDecodeError as e:
                error = f"Invalid JSON from LLM: {e}"
                logger.error("llm_json_error", error=error, raw_preview=raw_text[:200])
                return LLMResponse(
                    raw=raw_text,
                    parsed=None,
                    success=False,
                    error=error,
                    model=model,
                    processing_time_ms=processing_time,
                )
            except Exception as e:
                error = f"Schema validation failed: {e}"
                logger.error("llm_validation_error", error=error, raw_preview=raw_text[:200])
                return LLMResponse(
                    raw=raw_text,
                    parsed=None,
                    success=False,
                    error=error,
                    model=model,
                    processing_time_ms=processing_time,
                )

        except httpx.TimeoutException:
            error = f"Timeout after {self.timeout}s"
            logger.error("llm_timeout", model=model)
            return LLMResponse(
                raw="",
                parsed=None,
                success=False,
                error=error,
                model=model,
                processing_time_ms=(time.perf_counter() - start) * 1000,
            )
        except Exception as e:
            error = f"Request failed: {e}"
            logger.error("llm_request_error", model=model, error=str(e))
            return LLMResponse(
                raw="",
                parsed=None,
                success=False,
                error=error,
                model=model,
                processing_time_ms=(time.perf_counter() - start) * 1000,
            )

    async def generate_with_fallback(
        self,
        prompt: DecisionPrompt,
        schema: dict | None = None,
    ) -> LLMResponse:
        """
        Try primary model, then fallbacks on failure.
        """
        models_to_try = [self.model] + self.fallback_models

        last_error = None
        for model in models_to_try:
            logger.debug("llm_trying_model", model=model)
            response = await self.generate(prompt, model=model, schema=schema)

            if response.success:
                if model != self.model:
                    logger.warning("llm_fallback_used", primary=self.model, fallback=model)
                return response

            last_error = response.error
            logger.warning("llm_model_failed", model=model, error=last_error)

        # All failed
        return LLMResponse(
            raw="",
            parsed=None,
            success=False,
            error=f"All models failed. Last error: {last_error}",
            model=models_to_try[-1],
            processing_time_ms=0,
        )

    async def check_model_available(self, model: str | None = None) -> bool:
        """Check if model is available in Ollama."""
        model = model or self.model
        client = await self._get_client()
        try:
            response = await client.get(f"{self.host}/api/tags", timeout=10)
            if response.status_code == 200:
                data = response.json()
                models = [m["name"] for m in data.get("models", [])]
                return model in models
        except Exception:
            pass
        return False

    async def pull_model(self, model: str | None = None) -> bool:
        """Pull model in Ollama."""
        model = model or self.model
        client = await self._get_client()
        try:
            response = await client.post(
                f"{self.host}/api/pull",
                json={"name": model, "stream": False},
                timeout=600,
            )
            return response.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> list[str]:
        """List available models."""
        client = await self._get_client()
        try:
            response = await client.get(f"{self.host}/api/tags", timeout=10)
            if response.status_code == 200:
                data = response.json()
                return [m["name"] for m in data.get("models", [])]
        except Exception:
            pass
        return []


async def create_llm_client() -> OllamaClient:
    """Create LLM client from settings."""
    settings = get_settings()
    return OllamaClient(
        host=settings.models.llm.host,
        model=settings.models.llm.model,
        fallback_models=settings.models.llm.fallback_models,
        temperature=settings.models.llm.temperature,
        top_p=settings.models.llm.top_p,
        max_tokens=settings.models.llm.max_tokens,
        timeout=settings.models.llm.timeout,
        num_ctx=settings.models.llm.num_ctx,
        num_batch=settings.models.llm.num_batch,
        num_gpu_layers=settings.models.llm.num_gpu_layers,
    )