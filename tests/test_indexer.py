from pathlib import Path
from unittest.mock import patch

from src.design.data_models import MinimalSource
from src.indexing.indexer import (
    build_token_dict_from_tokens,
    get_source_name_words,
    split_identifier,
    tokenize_chunks,
)


def test_split_identifier_variants() -> None:
    assert split_identifier("camelCaseWord") == ["camel", "case", "word"]
    assert split_identifier("snake_case_name") == ["snake", "case", "name"]
    assert split_identifier("kebab-case-name") == ["kebab", "case", "name"]
    assert split_identifier("HTTPServer2") == ["http", "server", "2"]
    assert split_identifier("") == []


def test_get_source_name_words_boosts_filename() -> None:
    chunk = MinimalSource(
        file_path="src/cache_manager.py",
        first_character_index=0,
        last_character_index=10,
    )
    words = get_source_name_words(chunk)
    assert words.count("cache") == 6
    assert words.count("manager") == 6


def test_tokenize_chunks_reads_each_file_once(tmp_path: Path) -> None:
    sample = tmp_path / "engine.py"
    content = "def start_engine():\n    pass\n\ndef stop_engine():\n    pass\n"
    sample.write_text(content)

    split_at = content.index("\n\n")
    chunks = [
        MinimalSource(
            file_path=str(sample),
            first_character_index=0,
            last_character_index=split_at,
        ),
        MinimalSource(
            file_path=str(sample),
            first_character_index=split_at + 2,
            last_character_index=len(content),
        ),
    ]

    real_open = open
    open_count = 0

    def counting_open(*args: object, **kwargs: object) -> object:
        nonlocal open_count
        open_count += 1
        return real_open(*args, **kwargs)  # type: ignore[call-overload]

    with patch("builtins.open", side_effect=counting_open):
        tokenized = tokenize_chunks(chunks)

    assert open_count == 1
    assert "start" in tokenized[0]
    assert "stop" in tokenized[1]


def test_build_token_dict_from_tokens() -> None:
    token_dict = build_token_dict_from_tokens([["a", "b", "a"], ["b", "c"]])
    assert token_dict == {"a": 0, "b": 1, "c": 2}
