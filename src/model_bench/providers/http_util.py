"""Shared HTTP helpers: retries, SSE parsing, JSON path lookup."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

from model_bench.providers.base import ProviderError

RETRY_STATUSES = {408, 409, 425, 429, 500, 502, 503, 504}


def lookup_path(data: Any, path: str | None) -> Any:
    if not path:
        return None
    current = data
    for part in path.split("."):
        if current is None:
            return None
        if isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(current, dict):
            current = current.get(part)
        else:
            return None
    return current


async def request_with_retries(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    json_body: dict[str, Any] | None,
    timeout_s: float,
    retries: int,
    backoff_s: float,
    stream: bool = False,
) -> httpx.Response:
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            if stream:
                req = client.build_request(
                    method, url, headers=headers, json=json_body, timeout=timeout_s
                )
                response = await client.send(req, stream=True)
            else:
                response = await client.request(
                    method, url, headers=headers, json=json_body, timeout=timeout_s
                )
            if response.status_code in RETRY_STATUSES and attempt < retries:
                retry_after = response.headers.get("retry-after")
                await response.aclose()
                delay = float(retry_after) if retry_after and retry_after.isdigit() else backoff_s * (2**attempt)
                await asyncio.sleep(delay)
                continue
            if response.status_code >= 400:
                body = (await response.aread()).decode("utf-8", errors="replace")
                await response.aclose()
                raise ProviderError(
                    f"HTTP {response.status_code} from {url}: {body[:500]}",
                    status_code=response.status_code,
                    retryable=response.status_code in RETRY_STATUSES,
                )
            return response
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            await asyncio.sleep(backoff_s * (2**attempt))
    raise ProviderError(f"Request failed after retries: {last_error}", retryable=True)


async def iter_sse(response: httpx.Response) -> AsyncIterator[str]:
    async for line in response.aiter_lines():
        if not line:
            continue
        if line.startswith("data:"):
            payload = line[5:].strip()
            if payload:
                yield payload


def now_ms() -> float:
    return time.perf_counter() * 1000.0


def parse_json_maybe(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


RateLimiter = Callable[[], Any]
