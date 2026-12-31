"""On-disk response cache so interrupted runs do not re-spend API money."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from model_bench.types import CompletionRequest, CompletionResponse


def cache_key(model_id: str, request: CompletionRequest) -> str:
    payload = {
        "model_id": model_id,
        "model": request.model,
        "messages": [m.model_dump() for m in request.messages],
        "params": request.params.model_dump(),
        "reasoning": request.reasoning.model_dump(),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class ResponseCache:
    def __init__(self, directory: str | Path, enabled: bool = True):
        self.directory = Path(directory)
        self.enabled = enabled
        if enabled:
            self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> CompletionResponse | None:
        if not self.enabled:
            return None
        path = self._path(key)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return CompletionResponse.model_validate(data)

    def put(self, key: str, response: CompletionResponse) -> None:
        if not self.enabled:
            return
        path = self._path(key)
        path.write_text(response.model_dump_json(), encoding="utf-8")


def load_completed_keys(jsonl_path: Path) -> set[tuple[str, str, str]]:
    done: set[tuple[str, str, str]] = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row: dict[str, Any] = json.loads(line)
            if row.get("error"):
                continue
            done.add((row["model_id"], row["suite_id"], row["item_id"]))
    return done
