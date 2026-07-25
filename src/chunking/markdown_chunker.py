from typing import List
from pathlib import Path
from src.design.data_models import MinimalSource
from src.chunking.chunking_tools import verify_chunks
from src.chunking.chunking_tools import get_start_indices


def md_chunker(path_dir: str) -> List[MinimalSource]:
    """ Creates a list of chunks from every markdown file contained in a
        given directory.

    Args:
        path_dir: Path to the directory containing markdown files.
    Returns:
        List of MinimalSource chunks from all markdown files found.
    """
    path = Path(path_dir)
    files = path.rglob('*.md')

    chunks = []
    for file in files:
        chunk = create_md_chunk(str(file))
        v_chunk = verify_chunks(chunk)
        chunks += v_chunk
    return chunks


def set_chunk(path: str, start: int, end: int) -> MinimalSource:
    """ Creates a MinimalSource chunk with the specified bounds.

    Args:
        path: File path for the chunk.
        start: First character index of the chunk.
        end: Last character index of the chunk.
    Returns:
        MinimalSource object with specified boundaries.
    """
    return MinimalSource(file_path=path,
                         first_character_index=start,
                         last_character_index=end)


def md_split(path: str, data: str, separator: str) -> List[MinimalSource]:
    """ Splits markdown file content by separator into chunks.

    Args:
        path: File path for the chunks.
        data: The markdown file content as a string.
        separator: The separator string to split on (e.g., "# " for h1).
    Returns:
        List of MinimalSource chunks split by the separator.
    """
    lines = data.splitlines(True)
    chunk_start = 0
    chunk_end = 0
    chunks = []
    start_indices = get_start_indices(data)

    for i, line in enumerate(lines):
        if line.startswith(separator) and i > 0:
            chunk_end = (start_indices[i] - 1)
            chunk = set_chunk(path, chunk_start, chunk_end)
            chunks.append(chunk)
            chunk_start = start_indices[i]

    chunk_end = start_indices[i + 1]
    chunk = set_chunk(path, chunk_start, chunk_end)
    chunks.append(chunk)
    return chunks


def get_separator(data: str) -> str:
    """ Extracts the top-level heading separator from markdown content.

    Args:
        data: The markdown file content as a string.
    Returns:
        The separator string (e.g., "# " for the first heading level).
    """
    i = data.find('#')
    separator = ""
    while data[i] == "#":
        separator += "#"
        i += 1
    separator += " "
    return separator


def create_md_chunk(path: str) -> List[MinimalSource]:
    """ Parses and chunks a markdown file.

    Args:
        path: Path to the markdown file.
    Returns:
        List of MinimalSource chunks from the markdown file.
    """
    with open(path, "r") as file:
        data = file.read()
    separator = get_separator(data)
    chunks = md_split(path, data, separator)
    return chunks
