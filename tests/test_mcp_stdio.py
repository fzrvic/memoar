"""End-to-end stdio MCP protocol verification tests."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from memoar.core.chunking import Chunk
from memoar.core.store import save_index


def _seed_fixture_workspace(tmp_path: Path) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    index_dir = tmp_path / "index"
    data_dir.mkdir()

    doc_text = (
        "# Webhook Runbook\n\n"
        "Error ERR_WEBHOOK_5042 occurs when downstream workers time out.\n"
        "Replay failed events with `deployctl --replay-dead-letter`.\n"
    )
    (data_dir / "webhook-runbook.md").write_text(doc_text, encoding="utf-8")

    chunks = [
        Chunk(
            chunk_id="webhook-runbook.md::chunk_0",
            source="webhook-runbook.md",
            text=doc_text,
            start_char=0,
            end_char=len(doc_text),
            metadata={"category": "runbook"},
        )
    ]
    save_index(
        index_dir,
        model="sentence-transformers/all-MiniLM-L6-v2",
        chunk_size=400,
        overlap=80,
        chunks=chunks,
        embeddings=np.ones((1, 384), dtype=np.float32),
        metadata_schema={"category": {"type": "string", "values": ["runbook"]}},
    )
    return data_dir, index_dir


def test_mcp_stdio_tools_and_resources(tmp_path: Path) -> None:
    data_dir, index_dir = _seed_fixture_workspace(tmp_path)

    async def _run() -> None:
        env = {
            **os.environ,
            "MEMOAR_DATA_DIR": str(data_dir),
            "MEMOAR_INDEX_DIR": str(index_dir),
            "MEMOAR_EVAL_DIR": str(tmp_path / "eval"),
        }
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "memoar.mcp_server"],
            env=env,
        )

        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                tools_resp = await session.list_tools()
                tool_names = {tool.name for tool in tools_resp.tools}
                assert {
                    "memoar_search",
                    "memoar_ask",
                    "memoar_session",
                    "memoar_ingest",
                    "memoar_list_sources",
                    "memoar_read_document",
                }.issubset(tool_names)

                resources_resp = await session.list_resources()
                resource_uris = {str(res.uri) for res in resources_resp.resources}
                assert "memoar://index/status" in resource_uris

                templates_resp = await session.list_resource_templates()
                template_uris = {tpl.uri_template for tpl in templates_resp.resource_templates}
                assert "memoar://docs/{source}" in template_uris

                sources_res = await session.call_tool("memoar_list_sources", {})
                assert not sources_res.is_error
                sources_payload = json.loads(sources_res.content[0].text)
                assert sources_payload["indexed"] is True
                assert sources_payload["total_chunks"] == 1
                assert sources_payload["sources"][0]["source"] == "webhook-runbook.md"

                search_res = await session.call_tool(
                    "memoar_search",
                    {
                        "query": "ERR_WEBHOOK_5042",
                        "strategy": "bm25",
                        "top_k": 3,
                        "transform": "none",
                    },
                )
                assert not search_res.is_error
                search_payload = json.loads(search_res.content[0].text)
                assert search_payload["strategy"] == "bm25"
                assert search_payload["transform"] == "none"
                assert search_payload["results"][0]["source"] == "webhook-runbook.md"

                doc_res = await session.call_tool(
                    "memoar_read_document", {"source": "webhook-runbook.md"}
                )
                assert not doc_res.is_error
                doc_payload = json.loads(doc_res.content[0].text)
                assert "ERR_WEBHOOK_5042" in doc_payload["content"]

                traversal_res = await session.call_tool(
                    "memoar_read_document", {"source": "../pyproject.toml"}
                )
                assert traversal_res.is_error

                status_read = await session.read_resource("memoar://index/status")
                status_payload = json.loads(status_read.contents[0].text)
                assert status_payload["indexed"] is True
                assert status_payload["index_mode"] == "flat"
                assert status_payload["num_parents"] == 0
                assert status_payload["num_chunks"] == 1
                assert "category" in status_payload["metadata_schema"]

                filtered_hit = await session.call_tool(
                    "memoar_search",
                    {
                        "query": "webhook timeout",
                        "strategy": "bm25",
                        "metadata_filter": "category=runbook",
                    },
                )
                assert not filtered_hit.is_error
                assert json.loads(filtered_hit.content[0].text)["top_k"] == 1

                filtered_miss = await session.call_tool(
                    "memoar_search",
                    {
                        "query": "webhook timeout",
                        "strategy": "bm25",
                        "metadata_filter": "category=recipes",
                    },
                )
                assert not filtered_miss.is_error
                assert json.loads(filtered_miss.content[0].text)["top_k"] == 0

                doc_read = await session.read_resource("memoar://docs/webhook-runbook.md")
                assert "ERR_WEBHOOK_5042" in doc_read.contents[0].text

                sess_list = await session.call_tool("memoar_session", {"action": "list"})
                assert not sess_list.is_error
                sess_list_payload = json.loads(sess_list.content[0].text)
                assert sess_list_payload["total_sessions"] == 0

                sess_hist = await session.call_tool(
                    "memoar_session", {"action": "history", "session_id": "study-1"}
                )
                assert not sess_hist.is_error
                sess_hist_payload = json.loads(sess_hist.content[0].text)
                assert sess_hist_payload["turn_count"] == 0

                sess_clear = await session.call_tool("memoar_session", {"action": "clear"})
                assert not sess_clear.is_error
                sess_clear_payload = json.loads(sess_clear.content[0].text)
                assert sess_clear_payload["cleared_count"] == 0

                sess_bad = await session.call_tool("memoar_session", {"action": "unknown"})
                assert sess_bad.is_error

    asyncio.run(_run())
