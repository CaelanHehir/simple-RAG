from pathlib import Path

import src.design.config as config
from src.chunking.markdown_chunker import md_chunker
from src.chunking.python_chunker import py_chunker


def test_py_chunker_extracts_valid_slices(tmp_path: Path) -> None:
    py_file = tmp_path / "sample.py"
    content = (
        "def alpha():\n"
        "    return 1\n\n"
        "class Beta:\n"
        "    def run(self):\n"
        "        return 2\n"
    )
    py_file.write_text(content)

    chunks = py_chunker(str(tmp_path))
    assert len(chunks) == 2

    slices = [
        content[c.first_character_index:c.last_character_index]
        for c in chunks
    ]
    assert any("def alpha" in s for s in slices)
    assert any("class Beta" in s for s in slices)
    assert all(
        c.last_character_index - c.first_character_index
        <= config.MAX_CHUNK_SIZE
        for c in chunks
    )


def test_md_chunker_splits_by_top_heading(tmp_path: Path) -> None:
    md_file = tmp_path / "guide.md"
    content = (
        "# Setup\n"
        "Install dependencies with uv.\n\n"
        "# Usage\n"
        "Run make run to start.\n"
    )
    md_file.write_text(content)

    chunks = md_chunker(str(tmp_path))
    assert len(chunks) == 2

    first = content[chunks[0].first_character_index:
                    chunks[0].last_character_index]
    second = content[chunks[1].first_character_index:
                     chunks[1].last_character_index]
    assert "# Setup" in first
    assert "# Usage" in second
