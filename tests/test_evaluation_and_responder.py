import json
from pathlib import Path
import pytest

from src.responses.evaluation import check_iou, find_recall_metric
from src.responses.responder import (
    add_sources,
    build_messages,
    build_prompt,
    format_for_model,
)


def test_check_iou() -> None:
    assert check_iou(0, 10, 0, 10) == pytest.approx(1.0)
    assert check_iou(0, 10, 5, 15) == pytest.approx(5 / 15)
    assert check_iou(0, 5, 10, 15) == 0.0


def test_find_recall_metric(tmp_path: Path) -> None:
    ref = {
        "rag_questions": [
            {
                "question_id": "q1",
                "sources": [
                    {
                        "file_path": "a.py",
                        "first_character_index": 0,
                        "last_character_index": 100,
                    },
                    {
                        "file_path": "b.py",
                        "first_character_index": 0,
                        "last_character_index": 100,
                    },
                ],
            }
        ]
    }
    student = {
        "search_results": [
            {
                "question_id": "q1",
                "retrieved_sources": [
                    {
                        "file_path": "a.py",
                        "first_character_index": 10,
                        "last_character_index": 90,
                    },
                    {
                        "file_path": "other.py",
                        "first_character_index": 0,
                        "last_character_index": 50,
                    },
                ],
            }
        ]
    }

    ref_path = tmp_path / "ref.json"
    out_path = tmp_path / "out.json"
    ref_path.write_text(json.dumps(ref))
    out_path.write_text(json.dumps(student))

    assert find_recall_metric(str(out_path), str(ref_path), k=2) == (
        pytest.approx(0.5)
    )
    with pytest.raises(ValueError):
        find_recall_metric(str(out_path), str(ref_path), k=5)


def test_build_prompt_and_add_sources() -> None:
    chunks = [
        ("src/foo.py", "def foo(): pass"),
        ("src/bar.py", "def bar(): pass"),
        ("src/foo.py", "def baz(): pass"),
    ]
    prompt = build_prompt(chunks, "What does foo do?")
    assert "[Source: src/foo.py]" in prompt
    assert "What does foo do?" in prompt

    messages = build_messages(chunks, "What does foo do?")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "What does foo do?" in messages[1]["content"]

    assert add_sources("It passes.", chunks) == (
        "It passes.\n\nSources:\n- src/foo.py\n- src/bar.py"
    )
    assert add_sources("It passes.", []) == "It passes."


def test_format_for_model_uses_chat_template_or_fallback() -> None:
    chunks = [("src/foo.py", "def foo(): pass")]

    class PlainTokenizer:
        chat_template = None

    class ChatTokenizer:
        chat_template = "dummy"

        def apply_chat_template(
            self,
            messages: list[dict[str, str]],
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            assert tokenize is False
            assert add_generation_prompt is True
            assert enable_thinking is False
            return f"CHAT:{messages[1]['content']}"

    plain_out = format_for_model(chunks, "Q?", PlainTokenizer())
    assert plain_out.rstrip().endswith("Answer:")

    chat_out = format_for_model(chunks, "Q?", ChatTokenizer())
    assert chat_out.startswith("CHAT:")
