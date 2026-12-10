"""Agentic RAG multi-source ReAct & native tool-calling orchestration."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import openai

from memoar.config import DEFAULT_AGENT_MAX_STEPS, AgentConfig
from memoar.core.agent_tools import AgentToolkit, ToolObservation
from memoar.core.chunking import Chunk
from memoar.core.generation import (
    LLMConfig,
    _extract_openai_message_text,
    _is_local_url,
    build_grounded_prompt,
    call_llm,
)

_ISSUE_CITATION_RE = re.compile(r"\[(issue:[A-Za-z0-9._-]+)\]")
_DB_CITATION_RE = re.compile(r"\[(db:[A-Za-z0-9._-]+)\]")


@dataclass(frozen=True)
class ToolCallRecord:
    """Single tool invocation and observation summary inside an agent step."""

    step: int
    tool_name: str
    arguments: dict[str, Any]
    ok: bool
    observation_preview: str
    citations: list[str] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class AgentStep:
    """One reasoning/acting iteration of the Agentic RAG loop."""

    step: int
    thought: str
    action: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    answer_preview: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "step": self.step,
            "thought": self.thought,
            "action": self.action,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "answer_preview": self.answer_preview,
        }


@dataclass
class AgentTrace:
    """Complete execution trace for an Agentic RAG query."""

    steps: list[AgentStep] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    total_steps: int = 0
    stopped_reason: str = "final_answer"
    fallback_used: bool = False
    mode: str = "react_json"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "steps": [s.to_dict() for s in self.steps],
            "tools_used": list(self.tools_used),
            "total_steps": self.total_steps,
            "stopped_reason": self.stopped_reason,
            "fallback_used": self.fallback_used,
            "mode": self.mode,
        }


def extract_issue_citations(text: str) -> list[str]:
    """Return unique [issue:ID] citations in text, preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for match in _ISSUE_CITATION_RE.findall(text):
        if match not in seen:
            seen.add(match)
            out.append(match)
    return out


def extract_db_citations(text: str) -> list[str]:
    """Return unique [db:...] citations in text, preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for match in _DB_CITATION_RE.findall(text):
        if match not in seen:
            seen.add(match)
            out.append(match)
    return out


def _preview_text(text: str, limit: int = 240) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 3] + "..."


def _canonical_call_key(tool_name: str, arguments: dict[str, Any]) -> str:
    try:
        args_key = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
    except TypeError:
        args_key = str(arguments)
    return f"{tool_name}:{args_key}"


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _build_agent_system_prompt(toolkit: AgentToolkit, *, history: str | None = None) -> str:
    history_note = (
        f"\nRecent Conversation (for context only, not a factual source):\n{history.strip()}\n"
        if history and history.strip()
        else ""
    )
    return (
        "You are a Multi-Source Project Assistant.\n"
        "You have access to multiple retrieval tools covering unstructured engineering docs, "
        "a read-only SQLite database, JSON issue logs, and optional web search.\n"
        "Decide whether you need to retrieve evidence, which tool(s) to call, and how many steps to take.\n"
        "Rules:\n"
        "1. Use `sql_query` for metrics, counts, rankings, SLA checks, or deployment tables.\n"
        "2. Use `issue_lookup` for incident status, severity, blockers, assignees, or root causes.\n"
        "3. Use `vector_search` for architecture, runbooks, policies, and error code playbooks.\n"
        "4. Combine multiple tools sequentially when a question spans multiple sources.\n"
        "5. Cite every factual claim using the exact bracketed tags returned by tools: "
        "[filename.md] for docs, [db:sqlite] for SQLite rows, [issue:ID] for issues, and [web:N] for web results.\n"
        "6. Never invent data not observed in tool outputs. If evidence is missing, state that clearly.\n"
        f"{history_note}"
    ).strip()


def _record_tool_use(
    toolkit: AgentToolkit,
    step: int,
    tool_name: str,
    arguments: dict[str, Any],
    seen_calls: set[str],
    tools_used: list[str],
) -> tuple[ToolObservation, ToolCallRecord]:
    call_key = _canonical_call_key(tool_name, arguments)
    if call_key in seen_calls:
        obs = ToolObservation(
            tool_name=tool_name,
            arguments=arguments,
            ok=False,
            summary=(
                f"Duplicate tool call '{tool_name}' with identical arguments was skipped. "
                "Try a different query/tool or synthesize final_answer from prior observations."
            ),
            error="Duplicate tool call.",
        )
    else:
        seen_calls.add(call_key)
        obs = toolkit.execute(tool_name, arguments)

    if tool_name not in tools_used:
        tools_used.append(tool_name)

    rec = ToolCallRecord(
        step=step,
        tool_name=tool_name,
        arguments=arguments,
        ok=obs.ok,
        observation_preview=_preview_text(obs.summary),
        citations=list(obs.citations),
        error=obs.error,
    )
    return obs, rec


def _synthesize_from_observations(
    question: str,
    observations: list[ToolObservation],
    *,
    llm_config: LLMConfig,
    llm_fn: Callable[[str, LLMConfig, bool], tuple[str | None, str | None]],
    history: str | None = None,
) -> tuple[str | None, str | None]:
    obs_blocks = [
        f"Observation from {obs.tool_name} ({json.dumps(obs.arguments, ensure_ascii=False)}):\n"
        f"{obs.to_prompt_text()}"
        for obs in observations
    ]
    obs_text = "\n\n---\n\n".join(obs_blocks) if obs_blocks else "No tool observations collected."
    history_block = f"Recent Conversation:\n{history.strip()}\n\n" if history and history.strip() else ""
    prompt = (
        "You are a concise Multi-Source Project Assistant.\n"
        "Answer the question using ONLY the Tool Observations below.\n"
        "Cite every factual claim inline using the exact bracketed tags shown in the observations "
        "(e.g., [troubleshooting-guide.md], [db:sqlite], [issue:INC-108], [web:1]).\n"
        "If the observations do not contain enough information, say so clearly.\n\n"
        f"Tool Observations:\n{obs_text}\n\n"
        f"{history_block}"
        f"Question: {question}\n"
        "Answer:"
    )
    return llm_fn(prompt, llm_config, False)


def _run_react_json_loop(
    question: str,
    toolkit: AgentToolkit,
    *,
    max_steps: int,
    llm_config: LLMConfig,
    llm_fn: Callable[[str, LLMConfig, bool], tuple[str | None, str | None]],
    history: str | None = None,
) -> tuple[str | None, str | None, AgentTrace]:
    system_prompt = _build_agent_system_prompt(toolkit, history=history)
    tool_catalog = toolkit.format_tool_descriptions()
    observations: list[ToolObservation] = []
    steps: list[AgentStep] = []
    tools_used: list[str] = []
    seen_calls: set[str] = set()

    for step_idx in range(1, max_steps + 1):
        obs_section = (
            "\n\n".join(
                f"[Step {i}] {obs.tool_name}({json.dumps(obs.arguments, ensure_ascii=False)}) ->\n"
                f"{obs.to_prompt_text()}"
                for i, obs in enumerate(observations, start=1)
            )
            if observations
            else "None yet."
        )
        prompt = (
            f"{system_prompt}\n\n"
            f"Available Tools:\n{tool_catalog}\n\n"
            f"Question: {question}\n\n"
            f"Prior Observations:\n{obs_section}\n\n"
            f"Step {step_idx} of {max_steps}. Respond with ONLY a JSON object in one of two shapes:\n"
            '1) {"thought": "...", "action": "tool_call", "tool": "<tool_name>", "arguments": {...}}\n'
            '2) {"thought": "...", "action": "final_answer", "answer": "..."}\n'
        )
        raw, err = llm_fn(prompt, llm_config, True)
        if raw is None:
            if observations:
                ans, synth_err = _synthesize_from_observations(
                    question, observations, llm_config=llm_config, llm_fn=llm_fn, history=history
                )
                return (
                    ans,
                    synth_err or err,
                    AgentTrace(
                        steps=steps,
                        tools_used=tools_used,
                        total_steps=len(steps),
                        stopped_reason="llm_error",
                        mode="react_json",
                    ),
                )
            return (
                None,
                err,
                AgentTrace(
                    steps=steps,
                    tools_used=tools_used,
                    total_steps=len(steps),
                    stopped_reason="llm_error",
                    mode="react_json",
                ),
            )

        parsed = _extract_json_object(raw)
        if parsed is None:
            # Treat non-JSON plain text after observations as a final answer; otherwise stop gracefully.
            steps.append(
                AgentStep(
                    step=step_idx,
                    thought="Non-JSON response returned by model.",
                    action="final_answer",
                    answer_preview=_preview_text(raw),
                )
            )
            return (
                raw.strip(),
                None,
                AgentTrace(
                    steps=steps,
                    tools_used=tools_used,
                    total_steps=len(steps),
                    stopped_reason="final_answer",
                    mode="react_json",
                ),
            )

        thought = str(parsed.get("thought", "")).strip()
        action = str(parsed.get("action", "")).strip().lower()

        if action == "final_answer" or ("answer" in parsed and action != "tool_call"):
            answer = str(parsed.get("answer", "")).strip()
            steps.append(
                AgentStep(
                    step=step_idx,
                    thought=thought,
                    action="final_answer",
                    answer_preview=_preview_text(answer),
                )
            )
            return (
                answer,
                None,
                AgentTrace(
                    steps=steps,
                    tools_used=tools_used,
                    total_steps=len(steps),
                    stopped_reason="final_answer",
                    mode="react_json",
                ),
            )

        # Parse single or multi-tool call
        raw_calls: list[dict[str, Any]] = []
        if isinstance(parsed.get("tool_calls"), list):
            for entry in parsed["tool_calls"]:
                if isinstance(entry, dict):
                    raw_calls.append(entry)
        elif parsed.get("tool"):
            raw_calls.append(
                {"tool": parsed.get("tool"), "arguments": parsed.get("arguments", {})}
            )

        if not raw_calls:
            break

        step_records: list[ToolCallRecord] = []
        for entry in raw_calls:
            t_name = str(entry.get("tool") or entry.get("name") or "").strip()
            t_args = entry.get("arguments")
            if not isinstance(t_args, dict):
                t_args = {}
            obs, rec = _record_tool_use(
                toolkit, step_idx, t_name, t_args, seen_calls, tools_used
            )
            observations.append(obs)
            step_records.append(rec)

        steps.append(
            AgentStep(
                step=step_idx,
                thought=thought,
                action="tool_call",
                tool_calls=step_records,
            )
        )

    ans, synth_err = _synthesize_from_observations(
        question, observations, llm_config=llm_config, llm_fn=llm_fn, history=history
    )
    return (
        ans,
        synth_err,
        AgentTrace(
            steps=steps,
            tools_used=tools_used,
            total_steps=len(steps),
            stopped_reason="max_steps",
            mode="react_json",
        ),
    )


def _run_openai_tool_loop(
    question: str,
    toolkit: AgentToolkit,
    *,
    max_steps: int,
    llm_config: LLMConfig,
    history: str | None = None,
    openai_client: Any | None = None,
) -> tuple[str | None, str | None, AgentTrace, bool]:
    """Run native OpenAI tool calling. Returns (answer, error, trace, unsupported_tools_flag)."""
    cleaned_key = llm_config.api_key.strip() if isinstance(llm_config.api_key, str) else ""
    if openai_client is None and not cleaned_key and not _is_local_url(llm_config.url):
        return (
            None,
            f"[!] Missing API key for OpenAI-compatible endpoint ({llm_config.url}). "
            "Set 'models.api_key' or 'models.api_key_env' in config / .env.",
            AgentTrace(stopped_reason="llm_error", mode="openai_tools"),
            False,
        )

    client = openai_client or openai.OpenAI(
        api_key=cleaned_key or "not-needed",
        base_url=llm_config.url,
        timeout=float(llm_config.timeout),
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _build_agent_system_prompt(toolkit, history=history)},
        {"role": "user", "content": question},
    ]
    tools_schema = toolkit.to_openai_tools()
    steps: list[AgentStep] = []
    tools_used: list[str] = []
    seen_calls: set[str] = set()

    for step_idx in range(1, max_steps + 1):
        try:
            response = client.chat.completions.create(
                model=llm_config.model,
                messages=messages,
                tools=tools_schema,
                tool_choice="auto",
                temperature=0.0,
            )
        except openai.APIStatusError as exc:
            if exc.status_code in (400, 404, 422):
                # Endpoint may not support OpenAI native tool calling; caller can fall back to ReAct JSON.
                return None, str(exc), AgentTrace(mode="openai_tools"), True
            return (
                None,
                f"[!] OpenAI-compatible API returned HTTP {exc.status_code} ({llm_config.url}): {exc}",
                AgentTrace(
                    steps=steps,
                    tools_used=tools_used,
                    total_steps=len(steps),
                    stopped_reason="llm_error",
                    mode="openai_tools",
                ),
                False,
            )
        except (openai.APIConnectionError, openai.APITimeoutError, openai.OpenAIError) as exc:
            return (
                None,
                f"[!] Could not reach OpenAI-compatible API at {llm_config.url} ({exc}).",
                AgentTrace(
                    steps=steps,
                    tools_used=tools_used,
                    total_steps=len(steps),
                    stopped_reason="llm_error",
                    mode="openai_tools",
                ),
                False,
            )

        choices = getattr(response, "choices", None) or []
        if not choices:
            return (
                None,
                f"[!] OpenAI-compatible API ({llm_config.url}) returned no choices.",
                AgentTrace(
                    steps=steps,
                    tools_used=tools_used,
                    total_steps=len(steps),
                    stopped_reason="llm_error",
                    mode="openai_tools",
                ),
                False,
            )

        message = choices[0].message
        tool_calls = getattr(message, "tool_calls", None) or []
        content_text = _extract_openai_message_text(getattr(message, "content", None))

        if not tool_calls:
            steps.append(
                AgentStep(
                    step=step_idx,
                    thought=content_text or "Synthesized final answer.",
                    action="final_answer",
                    answer_preview=_preview_text(content_text),
                )
            )
            return (
                content_text,
                None,
                AgentTrace(
                    steps=steps,
                    tools_used=tools_used,
                    total_steps=len(steps),
                    stopped_reason="final_answer",
                    mode="openai_tools",
                ),
                False,
            )

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": content_text or None,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}",
                    },
                }
                for tc in tool_calls
            ],
        }
        messages.append(assistant_msg)

        step_records: list[ToolCallRecord] = []
        for tc in tool_calls:
            t_name = tc.function.name
            try:
                parsed_args = json.loads(tc.function.arguments or "{}")
                if not isinstance(parsed_args, dict):
                    parsed_args = {}
            except json.JSONDecodeError:
                parsed_args = {}

            obs, rec = _record_tool_use(
                toolkit, step_idx, t_name, parsed_args, seen_calls, tools_used
            )
            step_records.append(rec)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": obs.to_prompt_text(),
                }
            )

        steps.append(
            AgentStep(
                step=step_idx,
                thought=content_text or f"Called {', '.join(r.tool_name for r in step_records)}.",
                action="tool_call",
                tool_calls=step_records,
            )
        )

    # Max steps reached: request one final synthesis without tools
    messages.append(
        {
            "role": "user",
            "content": (
                "You have reached the maximum tool-call steps. "
                "Synthesize the final answer now using ONLY the tool observations above, "
                "with inline citations ([filename.md], [db:sqlite], [issue:ID], [web:N])."
            ),
        }
    )
    try:
        final_resp = client.chat.completions.create(
            model=llm_config.model,
            messages=messages,
            temperature=0.0,
        )
        final_choices = getattr(final_resp, "choices", None) or []
        final_text = (
            _extract_openai_message_text(getattr(final_choices[0].message, "content", None))
            if final_choices
            else None
        )
        return (
            final_text,
            None,
            AgentTrace(
                steps=steps,
                tools_used=tools_used,
                total_steps=len(steps),
                stopped_reason="max_steps",
                mode="openai_tools",
            ),
            False,
        )
    except (openai.APIStatusError, openai.APIConnectionError, openai.APITimeoutError, openai.OpenAIError) as exc:
        return (
            None,
            f"[!] OpenAI-compatible API error during final synthesis ({llm_config.url}): {exc}",
            AgentTrace(
                steps=steps,
                tools_used=tools_used,
                total_steps=len(steps),
                stopped_reason="max_steps",
                mode="openai_tools",
            ),
            False,
        )


def _run_heuristic_fallback(
    question: str,
    toolkit: AgentToolkit,
    *,
    history: str | None = None,
) -> tuple[list[tuple[Chunk, float]], str, AgentTrace]:
    """Deterministic offline routing when --llm none is used."""
    q_lower = question.lower()
    seen_calls: set[str] = set()
    tools_used: list[str] = []
    records: list[ToolCallRecord] = []

    if "issue_lookup" in toolkit.tools and any(
        kw in q_lower
        for kw in ("issue", "incident", "inc-", "p0", "p1", "p2", "blocker", "assignee", "open")
    ):
        obs, rec = _record_tool_use(
            toolkit, 1, "issue_lookup", {"query": question}, seen_calls, tools_used
        )
        records.append(rec)

    if "sql_query" in toolkit.tools and any(
        kw in q_lower
        for kw in ("sla", "uptime", "latency", "p99", "error rate", "metric", "budget", "deployment", "service")
    ):
        obs, rec = _record_tool_use(
            toolkit,
            1,
            "sql_query",
            {
                "sql": (
                    "SELECT s.name, s.tier, s.sla_target_pct, m.week_start, "
                    "m.uptime_pct, m.error_rate_pct, m.p99_latency_ms "
                    "FROM services s JOIN metrics_weekly m ON s.id = m.service_id "
                    "ORDER BY m.week_start DESC, m.error_rate_pct DESC"
                )
            },
            seen_calls,
            tools_used,
        )
        records.append(rec)

    if not records or any(
        kw in q_lower
        for kw in ("runbook", "policy", "architecture", "canary", "rollback", "mitigate", "err_", "how")
    ):
        _obs, rec = _record_tool_use(
            toolkit, 1, "vector_search", {"query": question}, seen_calls, tools_used
        )
        records.append(rec)

    trace = AgentTrace(
        steps=[
            AgentStep(
                step=1,
                thought="Heuristic offline routing (--llm none).",
                action="tool_call",
                tool_calls=records,
            )
        ],
        tools_used=tools_used,
        total_steps=1,
        stopped_reason="no_llm_fallback",
        fallback_used=True,
        mode="heuristic",
    )
    prompt = build_grounded_prompt(
        question,
        toolkit.collected_chunks,
        history=history,
        web_results=toolkit.collected_web_results,
    )
    return toolkit.collected_chunks, prompt, trace


def run_agentic_rag(
    question: str,
    toolkit: AgentToolkit,
    *,
    llm_config: LLMConfig,
    llm_enabled: bool = True,
    agent_config: AgentConfig | None = None,
    max_steps: int | None = None,
    history: str | None = None,
    llm_fn: Callable[[str, LLMConfig, bool], tuple[str | None, str | None]] | None = None,
    openai_client: Any | None = None,
) -> tuple[list[tuple[Chunk, float]], str, str | None, str | None, AgentTrace]:
    """Execute Agentic RAG loop and return (chunks, prompt, answer, error, trace)."""
    cfg = agent_config or AgentConfig()
    effective_max_steps = max(1, max_steps if max_steps is not None else cfg.max_steps)

    if not llm_enabled:
        chunks, prompt, trace = _run_heuristic_fallback(question, toolkit, history=history)
        return chunks, prompt, None, None, trace

    def _default_llm_fn(
        prompt_text: str, active_cfg: LLMConfig, json_mode: bool
    ) -> tuple[str | None, str | None]:
        return call_llm(prompt_text, active_cfg, temperature=0.0, json_mode=json_mode)

    active_llm_fn = llm_fn or _default_llm_fn

    if llm_config.provider == "openai" and cfg.native_tool_calling and llm_fn is None:
        answer, err, trace, unsupported = _run_openai_tool_loop(
            question,
            toolkit,
            max_steps=effective_max_steps,
            llm_config=llm_config,
            history=history,
            openai_client=openai_client,
        )
        if not unsupported:
            prompt = build_grounded_prompt(
                question,
                toolkit.collected_chunks,
                history=history,
                web_results=toolkit.collected_web_results,
            )
            return toolkit.collected_chunks, prompt, answer, err, trace

    answer, err, trace = _run_react_json_loop(
        question,
        toolkit,
        max_steps=effective_max_steps,
        llm_config=llm_config,
        llm_fn=active_llm_fn,
        history=history,
    )
    prompt = build_grounded_prompt(
        question,
        toolkit.collected_chunks,
        history=history,
        web_results=toolkit.collected_web_results,
    )
    return toolkit.collected_chunks, prompt, answer, err, trace
