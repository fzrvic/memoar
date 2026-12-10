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


def _seed_fixture_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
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

    tech_dir = tmp_path / "tech_docs"
    tech_index = tmp_path / "index_tech"
    tech_dir.mkdir()
    tech_text = "# Gateway Guide\n\nError ERR_GATEWAY_4012 indicates TLS handshake timeout.\n"
    (tech_dir / "gateway.md").write_text(tech_text, encoding="utf-8")
    save_index(
        tech_index,
        model="sentence-transformers/all-MiniLM-L6-v2",
        chunk_size=400,
        overlap=80,
        chunks=[
            Chunk(
                chunk_id="gateway.md::chunk_0",
                source="gateway.md",
                text=tech_text,
                start_char=0,
                end_char=len(tech_text),
            )
        ],
        embeddings=np.ones((1, 384), dtype=np.float32),
    )

    config_path = tmp_path / "memoar.json"
    config_path.write_text(
        json.dumps(
            {
                "active_profile": "runbooks",
                "paths": {
                    "data_dir": "./data",
                    "index_dir": "./index",
                    "eval_dir": "./eval",
                },
                "retrieval": {
                    "strategy": "bm25",
                    "transform": "none",
                    "top_k": 3,
                },
                "profiles": {
                    "runbooks": {
                        "description": "Default runbooks",
                        "paths": {
                            "data_dir": "./data",
                            "index_dir": "./index",
                        },
                    },
                    "tech": {
                        "description": "Tech gateway docs",
                        "paths": {
                            "data_dir": "./tech_docs",
                            "index_dir": "./index_tech",
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return data_dir, index_dir, config_path


def test_mcp_stdio_tools_and_resources(tmp_path: Path) -> None:
    _data_dir, _index_dir, config_path = _seed_fixture_workspace(tmp_path)

    async def _run() -> None:
        env = {
            **os.environ,
            "MEMOAR_CONFIG": str(config_path),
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
                tools_by_name = {tool.name: tool for tool in tools_resp.tools}
                assert {
                    "memoar_search",
                    "memoar_ask",
                    "memoar_session",
                    "memoar_ingest",
                    "memoar_list_sources",
                    "memoar_read_document",
                    "memoar_profiles",
                }.issubset(tools_by_name.keys())

                # Verify strategy & transform remain available on search/ask while static tuning params are removed
                search_props = set(tools_by_name["memoar_search"].input_schema["properties"].keys())
                assert {"query", "strategy", "transform", "top_k"}.issubset(search_props)
                assert "candidate_k" not in search_props
                assert "num_variations" not in search_props

                ask_props = set(tools_by_name["memoar_ask"].input_schema["properties"].keys())
                assert {
                    "question",
                    "strategy",
                    "transform",
                    "session_id",
                    "crag",
                    "web_search",
                    "self_rag",
                }.issubset(ask_props)
                assert "model" not in ask_props
                assert "rewrite_query" not in ask_props

                ingest_props = set(tools_by_name["memoar_ingest"].input_schema.get("properties", {}).keys())
                assert ingest_props == {"profile"}

                resources_resp = await session.list_resources()
                resource_uris = {str(res.uri) for res in resources_resp.resources}
                assert "memoar://index/status" in resource_uris
                assert "memoar://config" in resource_uris
                assert "memoar://profiles" in resource_uris

                templates_resp = await session.list_resource_templates()
                template_uris = {tpl.uri_template for tpl in templates_resp.resource_templates}
                assert "memoar://docs/{source}" in template_uris

                sources_res = await session.call_tool("memoar_list_sources", {})
                assert not sources_res.is_error
                sources_payload = json.loads(sources_res.content[0].text)
                assert sources_payload["indexed"] is True
                assert sources_payload["total_chunks"] == 1
                assert sources_payload["sources"][0]["source"] == "webhook-runbook.md"

                # Omitting strategy/transform uses JSON config defaults (bm25, none, top_k=3)
                search_res = await session.call_tool(
                    "memoar_search",
                    {"query": "ERR_WEBHOOK_5042"},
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
                assert status_payload["config_path"] == str(config_path.resolve())
                assert status_payload["indexed"] is True
                assert status_payload["index_mode"] == "flat"
                assert status_payload["num_parents"] == 0
                assert status_payload["num_chunks"] == 1
                assert "category" in status_payload["metadata_schema"]

                cfg_read = await session.read_resource("memoar://config")
                cfg_payload = json.loads(cfg_read.contents[0].text)
                assert cfg_payload["retrieval"]["strategy"] == "bm25"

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

                profiles_read = await session.read_resource("memoar://profiles")
                profiles_payload = json.loads(profiles_read.contents[0].text)
                assert profiles_payload["active_profile"] == "runbooks"
                assert [p["name"] for p in profiles_payload["profiles"]] == ["runbooks", "tech"]

                # Per-call profile override routes to isolated tech index
                tech_search = await session.call_tool(
                    "memoar_search",
                    {"query": "ERR_GATEWAY_4012", "profile": "tech"},
                )
                assert not tech_search.is_error
                tech_payload = json.loads(tech_search.content[0].text)
                assert tech_payload["results"][0]["source"] == "gateway.md"

                # Switch active profile in memory via memoar_profiles
                use_res = await session.call_tool(
                    "memoar_profiles",
                    {"action": "use", "profile": "tech"},
                )
                assert not use_res.is_error
                use_payload = json.loads(use_res.content[0].text)
                assert use_payload["active_profile"] == "tech"

                tech_sources = await session.call_tool("memoar_list_sources", {})
                assert not tech_sources.is_error
                assert json.loads(tech_sources.content[0].text)["sources"][0]["source"] == "gateway.md"

                bad_profile = await session.call_tool(
                    "memoar_search",
                    {"query": "test", "profile": "unknown_profile"},
                )
                assert bad_profile.is_error

    asyncio.run(_run())
