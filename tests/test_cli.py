"""Tests for streamlined CLI parser, config commands, and core stdout hygiene."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from memoar.cli import build_parser, main


def test_cli_parser_supports_streamlined_subcommands_and_config_flag() -> None:
    parser = build_parser()

    args_ingest = parser.parse_args(["--config", "custom.json", "--profile", "tech", "ingest"])
    assert args_ingest.config == Path("custom.json")
    assert args_ingest.profile == "tech"
    assert args_ingest.command == "ingest"

    args_profiles = parser.parse_args(["config", "profiles", "--json"])
    assert args_profiles.command == "config"
    assert args_profiles.config_command == "profiles"
    assert args_profiles.json is True

    args_use = parser.parse_args(["config", "use", "project"])
    assert args_use.command == "config"
    assert args_use.config_command == "use"
    assert args_use.profile_name == "project"
    assert args_use.clear is False

    args_query = parser.parse_args(
        [
            "query",
            "How do I reload nginx?",
            "--strategy",
            "hybrid-rerank",
            "--transform",
            "hyde",
            "--top-k",
            "4",
            "--llm",
            "none",
        ]
    )
    assert args_query.command == "query"
    assert args_query.strategy == "hybrid-rerank"
    assert args_query.transform == "hyde"
    assert args_query.top_k == 4
    assert args_query.llm == "none"

    args_cmp = parser.parse_args(["compare-tfidf"])
    assert args_cmp.command == "compare-tfidf"

    args_hybrid = parser.parse_args(["compare_hybrid"])
    assert args_hybrid.command == "compare_hybrid"

    args_conv = parser.parse_args(["compare-conversational", "--strategy", "bm25", "--top-k", "3"])
    assert args_conv.command == "compare-conversational"
    assert args_conv.strategy == "bm25"
    assert args_conv.top_k == 3

    args_tf = parser.parse_args(["compare-transforms", "--strategy", "hybrid", "--top-k", "4"])
    assert args_tf.command == "compare-transforms"
    assert args_tf.strategy == "hybrid"
    assert args_tf.top_k == 4

    args_eval = parser.parse_args(
        ["eval", "--retrieval-only", "--strategy", "bm25", "--transform", "multi-query"]
    )
    assert args_eval.command == "eval"
    assert args_eval.retrieval_only is True
    assert args_eval.strategy == "bm25"
    assert args_eval.transform == "multi-query"

    args_mcp = parser.parse_args(["mcp"])
    assert args_mcp.command == "mcp"

    args_sq = parser.parse_args(
        ["query", "vegan pasta", "--self-query", "--filter", "prep_minutes<30", "--reference-date", "2026-12-09"]
    )
    assert args_sq.command == "query"
    assert args_sq.self_query is True
    assert args_sq.metadata_filter == "prep_minutes<30"
    assert args_sq.reference_date == "2026-12-09"

    args_cmp_sq = parser.parse_args(["compare-self-query", "--top-k", "3", "--reference-date", "2026-12-09"])
    assert args_cmp_sq.command == "compare-self-query"
    assert args_cmp_sq.top_k == 3
    assert args_cmp_sq.reference_date == "2026-12-09"

    args_no_expand = parser.parse_args(["query", "stipend", "--no-expand-parents"])
    assert args_no_expand.expand_parents is False

    args_cmp_hier = parser.parse_args(["compare-hierarchical", "--top-k", "3"])
    assert args_cmp_hier.command == "compare-hierarchical"
    assert args_cmp_hier.top_k == 3

    args_openai = parser.parse_args(["query", "hello", "--llm", "openai"])
    assert args_openai.llm == "openai"

    args_crag = parser.parse_args(
        ["query", "hello", "--crag", "--no-web-search", "--no-self-rag"]
    )
    assert args_crag.crag is True
    assert args_crag.web_search is False
    assert args_crag.self_rag is False

    args_cmp_crag = parser.parse_args(
        ["compare-corrective", "--strategy", "bm25", "--top-k", "3", "--no-web-search"]
    )
    assert args_cmp_crag.command == "compare-corrective"
    assert args_cmp_crag.strategy == "bm25"
    assert args_cmp_crag.top_k == 3
    assert args_cmp_crag.web_search is False

    args_agent = parser.parse_args(
        ["query", "status?", "--agent", "--max-steps", "4", "--no-web-search"]
    )
    assert args_agent.agent is True
    assert args_agent.max_steps == 4
    assert args_agent.web_search is False

    args_cmp_agent = parser.parse_args(
        ["compare-agentic", "--strategy", "bm25", "--top-k", "2", "--max-steps", "3", "--no-web-search"]
    )
    assert args_cmp_agent.command == "compare-agentic"
    assert args_cmp_agent.strategy == "bm25"
    assert args_cmp_agent.top_k == 2
    assert args_cmp_agent.max_steps == 3
    assert args_cmp_agent.web_search is False


def test_cli_rejects_removed_static_flags() -> None:
    parser = build_parser()
    for removed in (
        ["ingest", "--data-dir", "data"],
        ["ingest", "--chunk-size", "300"],
        ["query", "hello", "--index-dir", "idx"],
        ["query", "hello", "--ollama-model", "phi4-mini"],
        ["mcp", "--strategy", "bm25"],
    ):
        with pytest.raises(SystemExit):
            parser.parse_args(removed)


def test_cli_config_init_and_show(tmp_path: Path, capsys) -> None:
    cfg_path = tmp_path / "memoar.json"
    main(["config", "init", "--output", str(cfg_path)])
    assert cfg_path.is_file()
    out_init = capsys.readouterr().out
    assert "Wrote default Memoar config" in out_init

    # Refuses overwrite without --force
    with pytest.raises(SystemExit):
        main(["config", "init", "--output", str(cfg_path)])

    main(["--config", str(cfg_path), "config", "show"])
    shown = json.loads(capsys.readouterr().out)
    assert shown["config_path"] == str(cfg_path.resolve())
    assert shown["paths"]["data_dir"] == str((tmp_path / "data").resolve())


def test_cli_config_profiles_use_and_profile_override(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    monkeypatch.delenv("MEMOAR_PROFILE", raising=False)
    cfg_path = tmp_path / "memoar.json"
    cfg_path.write_text(
        json.dumps(
            {
                "active_profile": "runbooks",
                "profiles": {
                    "runbooks": {
                        "description": "Default runbooks",
                        "paths": {"data_dir": "./data", "index_dir": "./index"},
                    },
                    "tech": {
                        "description": "Tech CRAG",
                        "paths": {"data_dir": "./tech_docs", "index_dir": "./index_tech"},
                        "corrective": {"enabled": True},
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    main(["--config", str(cfg_path), "config", "profiles", "--json"])
    listed = json.loads(capsys.readouterr().out)
    assert listed["active_profile"] == "runbooks"
    assert len(listed["profiles"]) == 2

    main(["--config", str(cfg_path), "config", "use", "tech"])
    use_out = capsys.readouterr().out
    assert "Activated profile 'tech'" in use_out

    main(["--config", str(cfg_path), "config", "show"])
    shown = json.loads(capsys.readouterr().out)
    assert shown["active_profile"] == "tech"
    assert shown["paths"]["data_dir"] == str((tmp_path / "tech_docs").resolve())
    assert shown["corrective"]["enabled"] is True

    main(["--config", str(cfg_path), "--profile", "runbooks", "config", "show"])
    overridden = json.loads(capsys.readouterr().out)
    assert overridden["active_profile"] == "runbooks"
    assert overridden["paths"]["data_dir"] == str((tmp_path / "data").resolve())

    with pytest.raises(SystemExit):
        main(["--config", str(cfg_path), "--profile", "nonexistent", "config", "show"])


def test_core_modules_have_no_stdout_prints_or_sys_exit() -> None:
    core_dir = Path(__file__).resolve().parents[1] / "src" / "memoar" / "core"
    py_files = sorted(core_dir.glob("*.py"))
    assert py_files

    for path in py_files:
        content = path.read_text(encoding="utf-8")
        assert "print(" not in content, f"Found print() in {path.name}"
        assert "sys.exit(" not in content, f"Found sys.exit() in {path.name}"
        assert "SystemExit" not in content, f"Found SystemExit in {path.name}"
