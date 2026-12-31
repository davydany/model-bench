"""Token estimates used when a provider does not return usage."""

from __future__ import annotations

from model_bench.types import ChatMessage


def estimate_tokens(text: str) -> int:
    """Cheap, tokenizer-free estimate: ~4 characters per token, min 1 if nonempty."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def estimate_message_tokens(messages: list[ChatMessage]) -> int:
    total = 0
    for message in messages:
        total += 4  # role / framing overhead
        total += estimate_tokens(message.content)
    return total
