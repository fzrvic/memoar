"""Hierarchical parent-child chunking, contextual prefixing, and small-to-big expansion."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from memoar.config import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL
from memoar.core.chunking import Chunk, fixed_size_chunk
from memoar.core.generation import LLMConfig, call_llm, call_ollama, resolve_llm_config

CONTEXTUALIZE_MODES = ("none", "structural", "llm")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")


@dataclass
class ParentSection:
    """A coarse document section returned to the LLM during small-to-big retrieval."""

    parent_id: str
    source: str
    heading_path: str
    level: int
    text: str
    start_char: int
    end_char: int
    summary: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the parent section to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParentSection:
        """Deserialize a parent section from a dictionary loaded from JSON."""
        raw_meta = data.get("metadata")
        raw_summary = data.get("summary")
        return cls(
            parent_id=str(data["parent_id"]),
            source=str(data["source"]),
            heading_path=str(data.get("heading_path", "")),
            level=int(data.get("level", 0)),
            text=str(data["text"]),
            start_char=int(data["start_char"]),
            end_char=int(data["end_char"]),
            summary=str(raw_summary) if raw_summary is not None else None,
            metadata=dict(raw_meta) if isinstance(raw_meta, dict) else {},
        )


def _extract_heading_blocks(text: str, source: str) -> list[tuple[str, int, int, int]]:
    """Split text into (heading_path, level, start_char, end_char) spans by Markdown headings."""
    lines = text.splitlines(keepends=True)
    headings: list[tuple[int, int, str]] = []
    offset = 0
    in_fence = False

    for line in lines:
        stripped = line.rstrip("\r\n")
        if _FENCE_RE.match(stripped):
            in_fence = not in_fence
        elif not in_fence:
            match = _HEADING_RE.match(stripped)
            if match:
                level = len(match.group(1))
                title = match.group(2).strip()
                headings.append((offset, level, title))
        offset += len(line)

    default_root = Path(source).stem.replace("-", " ").replace("_", " ").strip() or source
    if not headings:
        return [(default_root, 0, 0, len(text))]

    blocks: list[tuple[str, int, int, int]] = []
    if headings[0][0] > 0 and text[: headings[0][0]].strip():
        blocks.append((default_root, 0, 0, headings[0][0]))

    stack: list[tuple[int, str]] = []
    for idx, (pos, level, title) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        heading_path = " > ".join(item[1] for item in stack)
        end_pos = headings[idx + 1][0] if idx + 1 < len(headings) else len(text)
        if text[pos:end_pos].strip():
            blocks.append((heading_path, level, pos, end_pos))

    return blocks


def _split_span_windows(
    text: str,
    start_char: int,
    end_char: int,
    *,
    max_size: int,
    overlap: int,
) -> list[tuple[int, int]]:
    """Subdivide an oversized character span into overlapping paragraph-aware windows."""
    if end_char - start_char <= max_size:
        return [(start_char, end_char)]

    windows: list[tuple[int, int]] = []
    cursor = start_char
    while cursor < end_char:
        target_end = min(cursor + max_size, end_char)
        if target_end < end_char:
            # Prefer breaking on a paragraph boundary in the back half of the window.
            search_from = cursor + max(max_size // 2, 1)
            para_break = text.rfind("\n\n", search_from, target_end)
            if para_break > cursor:
                target_end = para_break + 2
        if text[cursor:target_end].strip():
            windows.append((cursor, target_end))
        if target_end >= end_char:
            break
        next_cursor = max(cursor + 1, target_end - overlap)
        cursor = next_cursor
    return windows


def split_parent_sections(
    text: str,
    source: str,
    *,
    parent_size: int = 1600,
    parent_overlap: int = 160,
    metadata: dict[str, Any] | None = None,
) -> list[ParentSection]:
    """Split a document into heading-aware parent sections bounded by parent_size."""
    if parent_size <= 0:
        raise ValueError(f"parent_size must be > 0, got {parent_size}")
    if parent_overlap < 0 or parent_overlap >= parent_size:
        raise ValueError(
            f"parent_overlap must satisfy 0 <= parent_overlap < parent_size ({parent_size}), got {parent_overlap}"
        )
    if not text.strip():
        return []

    raw_blocks = _extract_heading_blocks(text, source)
    parents: list[ParentSection] = []
    parent_idx = 0
    meta_copy = dict(metadata) if metadata else {}

    for heading_path, level, block_start, block_end in raw_blocks:
        for win_start, win_end in _split_span_windows(
            text, block_start, block_end, max_size=parent_size, overlap=parent_overlap
        ):
            section_text = text[win_start:win_end].strip()
            if not section_text:
                continue
            parents.append(
                ParentSection(
                    parent_id=f"{source}::parent_{parent_idx}",
                    source=source,
                    heading_path=heading_path,
                    level=level,
                    text=section_text,
                    start_char=win_start,
                    end_char=win_end,
                    metadata=dict(meta_copy),
                )
            )
            parent_idx += 1

    return parents


def _extract_lead_line(parent_text: str, max_chars: int = 140) -> str:
    """Return the first non-heading content line from a parent section."""
    for raw_line in parent_text.splitlines():
        line = raw_line.strip()
        if not line or _HEADING_RE.match(line):
            continue
        cleaned = " ".join(line.split())
        if len(cleaned) > max_chars:
            return cleaned[: max_chars - 3].rstrip() + "..."
        return cleaned
    return ""


def build_structural_context_prefix(
    source: str,
    heading_path: str,
    parent_text: str,
    *,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Build a deterministic document + section context prefix for a child chunk."""
    raw_title = (metadata or {}).get("title")
    doc_title = (
        str(raw_title).strip()
        if raw_title
        else Path(source).stem.replace("-", " ").replace("_", " ").strip() or source
    )
    header = f"Document: {doc_title} | Section: {heading_path}"
    lead = _extract_lead_line(parent_text)
    if lead:
        return f"{header}\nSection Summary: {lead}"
    return header


def generate_llm_context_prefix(
    chunk_text: str,
    parent_section: ParentSection,
    *,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> str | None:
    """Ask local Ollama to situate a child chunk within its parent section (1-2 sentences)."""
    prompt = (
        "<section>\n"
        f"Source: {parent_section.source}\n"
        f"Heading: {parent_section.heading_path}\n"
        f"{parent_section.text[:1800]}\n"
        "</section>\n\n"
        "<chunk>\n"
        f"{chunk_text}\n"
        "</chunk>\n\n"
        "Give a short 1-2 sentence context to situate this chunk within the section above "
        "for search retrieval. Answer only with the succinct context."
    )
    if llm_config is not None and llm_config.provider != "ollama":
        answer, _err = call_llm(prompt, llm_config, temperature=0.0)
    else:
        cfg = resolve_llm_config(llm_config, ollama_model=ollama_model, ollama_url=ollama_url)
        answer, _err = call_ollama(prompt, cfg.model, cfg.url, temperature=0.0)
    if answer and answer.strip():
        return " ".join(answer.split())
    return None


def build_hierarchical_chunks(
    text: str,
    source: str,
    *,
    parent_size: int = 1600,
    parent_overlap: int = 160,
    child_size: int = 280,
    child_overlap: int = 50,
    contextualize: str = "structural",
    metadata: dict[str, Any] | None = None,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> tuple[list[ParentSection], list[Chunk]]:
    """Build parent sections and linked contextualized child chunks for a document."""
    if contextualize not in CONTEXTUALIZE_MODES:
        raise ValueError(
            f"Unknown contextualize mode '{contextualize}'. Choose from {CONTEXTUALIZE_MODES}."
        )

    parents = split_parent_sections(
        text,
        source,
        parent_size=parent_size,
        parent_overlap=parent_overlap,
        metadata=metadata,
    )
    children: list[Chunk] = []
    global_idx = 0

    for parent in parents:
        structural_prefix = (
            build_structural_context_prefix(
                source, parent.heading_path, parent.text, metadata=metadata
            )
            if contextualize in ("structural", "llm")
            else None
        )
        raw_children = fixed_size_chunk(
            parent.text,
            source=source,
            chunk_size=child_size,
            overlap=child_overlap,
            metadata=metadata,
        )
        for child in raw_children:
            prefix = structural_prefix
            if contextualize == "llm":
                llm_prefix = generate_llm_context_prefix(
                    child.text,
                    parent,
                    ollama_model=ollama_model,
                    ollama_url=ollama_url,
                    llm_config=llm_config,
                )
                if llm_prefix:
                    prefix = f"Document: {source} | Section: {parent.heading_path}\n{llm_prefix}"

            children.append(
                Chunk(
                    chunk_id=f"{source}::chunk_{global_idx}",
                    source=source,
                    text=child.text,
                    start_char=parent.start_char + child.start_char,
                    end_char=parent.start_char + child.end_char,
                    metadata=dict(child.metadata),
                    parent_id=parent.parent_id,
                    section_title=parent.heading_path,
                    context_prefix=prefix,
                )
            )
            global_idx += 1

    return parents, children


def expand_to_parents(
    hits: list[tuple[Chunk, float]],
    parents_by_id: dict[str, ParentSection],
    *,
    top_k: int | None = None,
) -> list[tuple[Chunk, float]]:
    """Map child chunk hits to deduplicated parent sections, preserving rank order."""
    if not hits:
        return []
    if not parents_by_id:
        return hits[:top_k] if top_k is not None else list(hits)

    expanded: list[tuple[Chunk, float]] = []
    seen_keys: set[str] = set()

    for chunk, score in hits:
        if chunk.parent_id and chunk.parent_id in parents_by_id:
            parent = parents_by_id[chunk.parent_id]
            if parent.parent_id in seen_keys:
                continue
            seen_keys.add(parent.parent_id)
            expanded_chunk = Chunk(
                chunk_id=parent.parent_id,
                source=parent.source,
                text=parent.text,
                start_char=parent.start_char,
                end_char=parent.end_char,
                metadata=dict(parent.metadata) if parent.metadata else dict(chunk.metadata),
                parent_id=parent.parent_id,
                section_title=parent.heading_path,
                context_prefix=None,
            )
            expanded.append((expanded_chunk, score))
        else:
            if chunk.chunk_id in seen_keys:
                continue
            seen_keys.add(chunk.chunk_id)
            expanded.append((chunk, score))

        if top_k is not None and len(expanded) >= top_k:
            break

    return expanded
