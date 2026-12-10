"""Structured document metadata parsing, schema inference, filtering, and LLM self-query."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from memoar.config import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL
from memoar.core.generation import LLMConfig, call_llm, call_ollama, resolve_llm_config

FILTER_OPERATORS = ("eq", "ne", "lt", "lte", "gt", "gte", "contains", "in")
_OP_ALIASES = {
    "=": "eq",
    "==": "eq",
    "eq": "eq",
    "!=": "ne",
    "<>": "ne",
    "ne": "ne",
    "<": "lt",
    "lt": "lt",
    "<=": "lte",
    "lte": "lte",
    ">": "gt",
    "gt": "gt",
    ">=": "gte",
    "gte": "gte",
    "~": "contains",
    "contains": "contains",
    "in": "in",
}

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_EXPR_TOKEN_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_.-]*)\s*(<=|>=|!=|==|=|<|>|~)\s*(.+?)\s*$"
)


def _strip_quotes(raw: str) -> str:
    val = raw.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
        return val[1:-1]
    return val


def _coerce_scalar(raw: str) -> Any:
    """Coerce a frontmatter or filter scalar string into bool, int, float, or str."""
    trimmed = raw.strip()
    if not trimmed:
        return ""
    was_quoted = len(trimmed) >= 2 and trimmed[0] == trimmed[-1] and trimmed[0] in {'"', "'"}
    unquoted = _strip_quotes(trimmed)
    if was_quoted:
        return unquoted

    lower = unquoted.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if _ISO_DATE_RE.match(unquoted):
        return unquoted
    if re.fullmatch(r"-?\d+", unquoted):
        try:
            return int(unquoted)
        except ValueError:
            return unquoted
    if re.fullmatch(r"-?\d+\.\d+", unquoted):
        try:
            return float(unquoted)
        except ValueError:
            return unquoted
    return unquoted


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Extract leading YAML-subset frontmatter from Markdown text, returning (metadata, body)."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text

    raw_block = match.group(1)
    body = text[match.end() :].lstrip("\r\n")
    metadata: dict[str, Any] = {}
    current_list_key: str | None = None

    for line in raw_block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if stripped.startswith("- ") and current_list_key is not None:
            item = _coerce_scalar(stripped[2:])
            existing = metadata.get(current_list_key)
            if isinstance(existing, list):
                existing.append(item)
            else:
                metadata[current_list_key] = [item]
            continue

        if ":" not in line:
            current_list_key = None
            continue

        key, raw_val = line.split(":", 1)
        clean_key = key.strip()
        if not clean_key:
            current_list_key = None
            continue

        val_str = raw_val.strip()
        if not val_str:
            metadata[clean_key] = []
            current_list_key = clean_key
            continue

        current_list_key = None
        if val_str.startswith("[") and val_str.endswith("]"):
            inner = val_str[1:-1].strip()
            if not inner:
                metadata[clean_key] = []
            else:
                metadata[clean_key] = [_coerce_scalar(part) for part in inner.split(",") if part.strip()]
        else:
            metadata[clean_key] = _coerce_scalar(val_str)

    return metadata, body


def _infer_value_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, list):
        return "list"
    if isinstance(value, str) and _ISO_DATE_RE.match(value):
        return "date"
    return "string"


def infer_metadata_schema(chunks: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Summarize metadata field types, ranges, and sample values from indexed chunks."""
    per_field_values: dict[str, list[Any]] = {}
    per_field_types: dict[str, set[str]] = {}

    for chunk in chunks:
        meta = getattr(chunk, "metadata", None)
        if not isinstance(meta, dict):
            continue
        for key, value in meta.items():
            if value is None or value == "":
                continue
            vtype = _infer_value_type(value)
            per_field_types.setdefault(key, set()).add(vtype)
            if isinstance(value, list):
                per_field_values.setdefault(key, []).extend(value)
            else:
                per_field_values.setdefault(key, []).append(value)

    schema: dict[str, dict[str, Any]] = {}
    for field_name in sorted(per_field_values):
        types = per_field_types[field_name]
        if "list" in types:
            ftype = "list"
        elif "number" in types and not ("string" in types or "date" in types):
            ftype = "number"
        elif types == {"boolean"}:
            ftype = "boolean"
        elif types == {"date"}:
            ftype = "date"
        else:
            ftype = "string"

        values = per_field_values[field_name]
        entry: dict[str, Any] = {"type": ftype}
        if ftype == "number":
            nums = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if nums:
                entry["min"] = min(nums)
                entry["max"] = max(nums)
        elif ftype == "date":
            dates = sorted({str(v) for v in values if isinstance(v, str) and _ISO_DATE_RE.match(v)})
            if dates:
                entry["min"] = dates[0]
                entry["max"] = dates[-1]
        elif ftype == "boolean":
            entry["values"] = sorted({bool(v) for v in values})
        else:
            unique_strs = sorted({str(v) for v in values if str(v).strip()})
            entry["values"] = unique_strs[:25]
        schema[field_name] = entry

    return schema


@dataclass(frozen=True)
class FilterCondition:
    """A single structured metadata predicate."""

    field: str
    op: str
    value: Any

    def __post_init__(self) -> None:
        normalized_op = _OP_ALIASES.get(self.op.strip().lower())
        if normalized_op not in FILTER_OPERATORS:
            raise ValueError(f"Unsupported filter operator '{self.op}'. Choose from {FILTER_OPERATORS}.")
        object.__setattr__(self, "op", normalized_op)

    def to_dict(self) -> dict[str, Any]:
        return {"field": self.field, "op": self.op, "value": self.value}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FilterCondition:
        return cls(
            field=str(data["field"]).strip(),
            op=str(data.get("op", "eq")).strip(),
            value=data.get("value"),
        )


@dataclass(frozen=True)
class FilterGroup:
    """Boolean combination (AND / OR) of FilterConditions or nested FilterGroups."""

    logic: Literal["and", "or"] = "and"
    conditions: list[FilterCondition | FilterGroup] = field(default_factory=list)

    def __post_init__(self) -> None:
        norm = self.logic.strip().lower()
        if norm not in ("and", "or"):
            raise ValueError(f"FilterGroup logic must be 'and' or 'or', got '{self.logic}'.")
        object.__setattr__(self, "logic", norm)

    def is_empty(self) -> bool:
        return len(self.conditions) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "logic": self.logic,
            "conditions": [cond.to_dict() for cond in self.conditions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FilterGroup:
        if "conditions" not in data and "field" in data:
            return cls(logic="and", conditions=[FilterCondition.from_dict(data)])

        if "conditions" not in data and "logic" not in data:
            # Support flat dict shorthand like {"category": "travel", "reimbursable": True}.
            conds = [
                FilterCondition(field=str(k).strip(), op="eq", value=v)
                for k, v in data.items()
                if str(k).strip()
            ]
            return cls(logic="and", conditions=conds)

        logic_raw = str(data.get("logic", "and")).strip().lower()
        logic: Literal["and", "or"] = "or" if logic_raw == "or" else "and"
        raw_conditions = data.get("conditions") or []
        parsed: list[FilterCondition | FilterGroup] = []
        for item in raw_conditions:
            if not isinstance(item, dict):
                continue
            if "conditions" in item or "logic" in item:
                sub = cls.from_dict(item)
                if not sub.is_empty():
                    parsed.append(sub)
            elif "field" in item:
                parsed.append(FilterCondition.from_dict(item))
        return cls(logic=logic, conditions=parsed)


def parse_filter_expression(expr: FilterGroup | dict[str, Any] | str) -> FilterGroup:
    """Parse a FilterGroup from a dict, JSON string, or CLI expression (AND/OR)."""
    if isinstance(expr, FilterGroup):
        return expr
    if isinstance(expr, dict):
        return FilterGroup.from_dict(expr)

    raw = expr.strip()
    if not raw:
        return FilterGroup(logic="and", conditions=[])

    if raw.startswith("{"):
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON filter expression: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError("JSON filter expression must be an object.")
        return FilterGroup.from_dict(loaded)

    or_parts = re.split(r"\s+OR\s+", raw, flags=re.IGNORECASE)
    if len(or_parts) > 1:
        groups = [parse_filter_expression(part) for part in or_parts if part.strip()]
        flattened: list[FilterCondition | FilterGroup] = [
            g.conditions[0] if len(g.conditions) == 1 else g for g in groups if not g.is_empty()
        ]
        return FilterGroup(logic="or", conditions=flattened)

    and_parts = re.split(r"\s+AND\s+", raw, flags=re.IGNORECASE)
    conditions: list[FilterCondition | FilterGroup] = []
    for part in and_parts:
        clause = part.strip()
        if not clause:
            continue
        match = _EXPR_TOKEN_RE.match(clause)
        if not match:
            raise ValueError(
                f"Invalid filter clause '{clause}'. Expected '<field><op><value>' "
                "(e.g. 'prep_minutes<=30 AND dietary~vegan')."
            )
        field_name, op_symbol, raw_val = match.groups()
        conditions.append(
            FilterCondition(
                field=field_name,
                op=_OP_ALIASES[op_symbol],
                value=_coerce_scalar(raw_val),
            )
        )
    return FilterGroup(logic="and", conditions=conditions)


def _to_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _norm_str(value: Any) -> str:
    return str(value).strip().lower()


def _matches_condition(metadata: dict[str, Any], cond: FilterCondition) -> bool:
    if cond.field not in metadata:
        return False
    actual = metadata[cond.field]
    if actual is None:
        return False
    expected = cond.value
    op = cond.op

    if op == "contains":
        if isinstance(actual, list):
            target = _norm_str(expected)
            return any(_norm_str(item) == target or target in _norm_str(item) for item in actual)
        return _norm_str(expected) in _norm_str(actual)

    if op == "in":
        options = expected if isinstance(expected, (list, tuple, set)) else [expected]
        norm_opts = {_norm_str(opt) for opt in options}
        if isinstance(actual, list):
            return any(_norm_str(item) in norm_opts for item in actual)
        return _norm_str(actual) in norm_opts

    if op in ("lt", "lte", "gt", "gte"):
        num_actual = _to_number(actual)
        num_expected = _to_number(expected)
        if num_actual is not None and num_expected is not None:
            if op == "lt":
                return num_actual < num_expected
            if op == "lte":
                return num_actual <= num_expected
            if op == "gt":
                return num_actual > num_expected
            return num_actual >= num_expected

        str_actual = str(actual).strip()
        str_expected = str(expected).strip()
        if _ISO_DATE_RE.match(str_actual) and _ISO_DATE_RE.match(str_expected):
            if op == "lt":
                return str_actual < str_expected
            if op == "lte":
                return str_actual <= str_expected
            if op == "gt":
                return str_actual > str_expected
            return str_actual >= str_expected
        return False

    # eq / ne
    if isinstance(actual, list):
        matched = any(_norm_str(item) == _norm_str(expected) for item in actual)
        return matched if op == "eq" else not matched

    if isinstance(actual, bool) or isinstance(expected, bool):
        bool_actual = actual if isinstance(actual, bool) else _norm_str(actual) == "true"
        bool_expected = expected if isinstance(expected, bool) else _norm_str(expected) == "true"
        return (bool_actual == bool_expected) if op == "eq" else (bool_actual != bool_expected)

    num_actual = _to_number(actual)
    num_expected = _to_number(expected)
    if num_actual is not None and num_expected is not None:
        return (num_actual == num_expected) if op == "eq" else (num_actual != num_expected)

    eq_match = _norm_str(actual) == _norm_str(expected)
    return eq_match if op == "eq" else not eq_match


def matches_filter(metadata: dict[str, Any], filt: FilterGroup | FilterCondition) -> bool:
    """Evaluate a FilterGroup or FilterCondition against a document/chunk metadata dict."""
    if isinstance(filt, FilterCondition):
        return _matches_condition(metadata, filt)

    if filt.is_empty():
        return True

    if filt.logic == "or":
        return any(matches_filter(metadata, cond) for cond in filt.conditions)
    return all(matches_filter(metadata, cond) for cond in filt.conditions)


def filter_chunk_indices(chunks: Sequence[Any], filt: FilterGroup | None) -> set[int]:
    """Return indices of chunks whose metadata satisfies filt (all indices if filt is None/empty)."""
    if filt is None or filt.is_empty():
        return set(range(len(chunks)))
    return {
        idx
        for idx, chunk in enumerate(chunks)
        if matches_filter(getattr(chunk, "metadata", {}) or {}, filt)
    }


@dataclass(frozen=True)
class SelfQueryPlan:
    """Result of LLM self-query decomposition into semantic query and metadata filter."""

    semantic_query: str
    filter: FilterGroup | None = None
    raw_response: str | None = None
    fallback_used: bool = False
    error: str | None = None


def _sanitize_filter_dict(
    raw_filter: Any,
    metadata_schema: dict[str, dict[str, Any]],
) -> FilterGroup | None:
    """Validate LLM-generated filter JSON against known metadata_schema fields and operators."""
    if not isinstance(raw_filter, dict):
        return None

    def _sanitize_node(node: Any) -> FilterCondition | FilterGroup | None:
        if not isinstance(node, dict):
            return None
        if "conditions" in node or "logic" in node:
            logic_raw = str(node.get("logic", "and")).strip().lower()
            logic: Literal["and", "or"] = "or" if logic_raw == "or" else "and"
            children: list[FilterCondition | FilterGroup] = []
            for item in node.get("conditions") or []:
                cleaned_child = _sanitize_node(item)
                if cleaned_child is not None:
                    children.append(cleaned_child)
            if not children:
                return None
            return FilterGroup(logic=logic, conditions=children)

        field_name = str(node.get("field", "")).strip()
        if not field_name or field_name not in metadata_schema:
            return None
        raw_op = str(node.get("op", "eq")).strip().lower()
        op = _OP_ALIASES.get(raw_op)
        if op not in FILTER_OPERATORS:
            return None
        val = node.get("value")
        if val is None or val == "":
            return None

        field_type = metadata_schema[field_name].get("type", "string")
        if field_type == "list" and op == "eq":
            op = "contains"
        return FilterCondition(field=field_name, op=op, value=val)

    sanitized = _sanitize_node(raw_filter)
    if sanitized is None:
        return None
    if isinstance(sanitized, FilterCondition):
        return FilterGroup(logic="and", conditions=[sanitized])
    return None if sanitized.is_empty() else sanitized


def extract_self_query(
    question: str,
    metadata_schema: dict[str, dict[str, Any]],
    *,
    reference_date: date | None = None,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> SelfQueryPlan:
    """Use local Ollama (JSON mode) to split a natural-language query into semantic text + filters."""
    raw_q = question.strip()
    if not raw_q or not metadata_schema:
        return SelfQueryPlan(semantic_query=raw_q or question, filter=None, fallback_used=False)

    ref_date = reference_date or date.today()
    schema_json = json.dumps(metadata_schema, indent=2)
    prompt = (
        "You convert a natural-language search question into a JSON object with two fields:\n"
        '1. "semantic_query": concise topic/content keywords for vector/BM25 search (without filter constraints).\n'
        '2. "filter": either null or {"logic": "and"|"or", "conditions": [{"field": ..., "op": ..., "value": ...}]}.\n\n'
        "Allowed operators for \"op\": \"eq\", \"ne\", \"lt\", \"lte\", \"gt\", \"gte\", \"contains\", \"in\".\n"
        "Rules:\n"
        "- ONLY use field names that exist in the Metadata Schema below. Always extract ALL matching constraints.\n"
        "- For list fields (e.g., dietary, tags), use \"contains\" (or \"in\").\n"
        "- For categorical fields matching any of several values (e.g. \"meals or lodging\"), use \"op\": \"in\" with a list [\"meals\", \"lodging\"].\n"
        "- For numeric ranges (\"under 30\", \"over $50\"), use \"lt\"/\"lte\"/\"gt\"/\"gte\" with plain numbers.\n"
        "- For negative booleans (\"non-reimbursable\", \"not active\"), use \"op\": \"eq\" with \"value\": false (never \"ne\": false).\n"
        f"- Reference date (today) is {ref_date.isoformat()}. \"last month\" means the full previous calendar month "
        "(1st through last day of that month) using \"gte\" and \"lte\" YYYY-MM-DD bounds.\n"
        "- If the question has no metadata constraints, set \"filter\" to null.\n"
        "- Output ONLY valid JSON.\n\n"
        f"Metadata Schema:\n{schema_json}\n\n"
        f"Question: {raw_q}\n"
        "JSON:"
    )

    if llm_config is not None and llm_config.provider != "ollama":
        response, err = call_llm(
            prompt,
            llm_config,
            temperature=0.0,
            json_mode=True,
        )
    else:
        cfg = resolve_llm_config(llm_config, ollama_model=ollama_model, ollama_url=ollama_url)
        response, err = call_ollama(
            prompt,
            cfg.model,
            cfg.url,
            temperature=0.0,
            json_mode=True,
        )
    if err is not None or not response:
        return SelfQueryPlan(
            semantic_query=raw_q,
            filter=None,
            raw_response=response,
            fallback_used=True,
            error=err or "Empty self-query response from Ollama.",
        )

    try:
        parsed = json.loads(response)
    except json.JSONDecodeError as exc:
        return SelfQueryPlan(
            semantic_query=raw_q,
            filter=None,
            raw_response=response,
            fallback_used=True,
            error=f"Invalid JSON from self-query extractor: {exc}",
        )

    if not isinstance(parsed, dict):
        return SelfQueryPlan(
            semantic_query=raw_q,
            filter=None,
            raw_response=response,
            fallback_used=True,
            error="Self-query JSON root must be an object.",
        )

    semantic_query = str(parsed.get("semantic_query") or "").strip() or raw_q
    filt = _sanitize_filter_dict(parsed.get("filter"), metadata_schema)
    return SelfQueryPlan(
        semantic_query=semantic_query,
        filter=filt,
        raw_response=response,
        fallback_used=False,
    )
