import json
from pathlib import Path

from src.__main__ import build_parser
from src.cli import format_search_results
from src.design.data_models import MinimalSearchResults, MinimalSource
from src.repl import RAGRepl


def test_argparse_subcommands() -> None:
    parser = build_parser()

    default_args = parser.parse_args([])
    assert default_args.command is None

    search_args = parser.parse_args(["search", "how does cache work?",
                                     "--k", "3", "--json"])
    assert search_args.command == "search"
    assert search_args.question == "how does cache work?"
    assert search_args.k == 3
    assert search_args.as_json is True

    ds_args = parser.parse_args(["search_dataset", "--k", "7"])
    assert ds_args.command == "search_dataset"
    assert ds_args.k == 7


def test_format_search_results_text_and_json(tmp_path: Path) -> None:
    src_file = tmp_path / "demo.py"
    src_file.write_text("def hello_world():\n    return 'hi'\n")

    result = MinimalSearchResults(
        question_id="q-1",
        question_str="hello",
        retrieved_sources=[
            MinimalSource(
                file_path=str(src_file),
                first_character_index=0,
                last_character_index=34,
            )
        ],
    )

    text_out = format_search_results(result, k=1, as_json=False)
    assert str(src_file) in text_out
    assert "def hello_world()" in text_out

    json_out = format_search_results(result, k=1, as_json=True)
    parsed = json.loads(json_out)
    assert parsed["question_id"] == "q-1"
    assert parsed["k"] == 1
    assert len(parsed["retrieved_sources"]) == 1


def test_repl_commands() -> None:
    repl = RAGRepl(k=5, model_name="test-model")
    assert repl._handle_command("/k 10") is True
    assert repl.k == 10

    assert repl._handle_command("/k invalid") is True
    assert repl.k == 10

    assert repl._handle_command("/model other-model") is True
    assert repl.model_name == "other-model"

    assert repl._handle_command("/quit") is False
