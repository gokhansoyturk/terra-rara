"""Shared LLM response text extraction and JSON repair helpers."""

from __future__ import annotations

import json
import re
from typing import Any


def extract_chat_message_content(data: dict[str, Any]) -> str:
    """Extract normalized text content from an OpenAI/OpenRouter chat completion response."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
        return "\n".join(text_parts).strip()
    return ""


def repair_json_string(s: str) -> str:
    """Apply common LLM JSON syntax repairs (trailing commas, smart quotes, bare keys)."""
    s = re.sub(r",\s*([}\]])", r"\1", s)
    s = re.sub(r"(?<=[{,\s])'([a-zA-Z0-9_]+)'\s*:", r'"\1":', s)
    s = re.sub(r"(?<=[{,\s])([a-zA-Z_][a-zA-Z0-9_]*)\s*:", r'"\1":', s)
    s = s.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    return s


def clean_json_content(
    content: str,
    *,
    expected_keys: tuple[str, ...] = ("stance", "commentary", "headline", "cuprum_daily"),
) -> str:
    """Normalize reasoning/fenced model text into a parseable JSON object string."""
    normalized = content.strip()

    # 1. Strip think/reasoning blocks emitted by reasoning models (e.g. IFM K2-Horizon)
    for tag in ("</ifm|think>", "</think>", "</thought>", "</reasoning>"):
        if tag in normalized:
            normalized = normalized.split(tag, 1)[-1].strip()

    # 2. Extract markdown code block if present
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", normalized)
    if fence_match:
        fenced = fence_match.group(1).strip()
        if fenced.startswith("{"):
            normalized = fenced

    if normalized.startswith("```"):
        lines = normalized.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        normalized = "\n".join(lines).strip()

    if normalized.startswith("json"):
        normalized = normalized[4:].strip()

    # Fast path: already valid JSON
    try:
        json.loads(normalized)
        return normalized
    except (ValueError, TypeError):
        pass

    decoder = json.JSONDecoder()
    last_brace = normalized.rfind("}")
    if last_brace != -1:
        candidates = [m.start() for m in re.finditer(r"\{", normalized)]
        for idx in reversed(candidates):
            if idx >= last_brace:
                continue
            chunk = normalized[idx : last_brace + 1]
            try:
                parsed = json.loads(chunk)
                if isinstance(parsed, dict) and any(k in parsed for k in expected_keys):
                    return chunk
            except (ValueError, TypeError):
                pass
            try:
                parsed, end_idx = decoder.raw_decode(normalized, idx)
                if isinstance(parsed, dict) and any(k in parsed for k in expected_keys):
                    return normalized[idx:end_idx]
            except (ValueError, TypeError):
                pass
            try:
                repaired = repair_json_string(chunk)
                parsed = json.loads(repaired)
                if isinstance(parsed, dict) and any(k in parsed for k in expected_keys):
                    return repaired
            except (ValueError, TypeError):
                try:
                    repaired_tail = repair_json_string(normalized[idx:])
                    parsed, end_idx = decoder.raw_decode(repaired_tail, 0)
                    if isinstance(parsed, dict) and any(k in parsed for k in expected_keys):
                        return repaired_tail[:end_idx]
                except (ValueError, TypeError):
                    continue

    # Fallback to nearest '{' before "stance"
    stance_match = re.search(r'["\']?stance["\']?\s*:', normalized, re.IGNORECASE)
    if stance_match and last_brace != -1:
        start_idx = normalized.rfind("{", 0, stance_match.start())
        if start_idx != -1 and last_brace > start_idx:
            chunk = normalized[start_idx : last_brace + 1]
            repaired = repair_json_string(chunk)
            try:
                json.loads(repaired)
                return repaired
            except (ValueError, TypeError):
                return chunk

    first = normalized.find("{")
    if first != -1 and last_brace != -1 and last_brace > first:
        chunk = normalized[first : last_brace + 1]
        repaired = repair_json_string(chunk)
        try:
            json.loads(repaired)
            return repaired
        except (ValueError, TypeError):
            return chunk

    return normalized
