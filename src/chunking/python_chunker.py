import ast
from typing import List
from pathlib import Path
from src.design.data_models import MinimalSource
from src.chunking.chunking_tools import verify_chunks
from src.chunking.chunking_tools import get_start_indices


def py_chunker(path_dir: str) -> List[MinimalSource]:
    """ Creates a list of chunks from every python file contained in a
        given directory.

    Args:
        path_dir: The directory to look through.
    Returns:
        The resulting chunks.
        """
    path = Path(path_dir)
    files = path.rglob('*.py')

    chunks = []
    for file in files:
        chunk = create_py_chunk(str(file))
        v_chunk = verify_chunks(chunk)
        chunks += v_chunk
    return chunks


def create_py_chunk(path: str) -> List[MinimalSource]:
    """ Parses one python file and splits it into chunks.

    Args:
        path: The path to the python file.
    Returns:
        The list of resulting chunks. """
    with open(path, "r") as file:
        data = file.read()

    tree = ast.parse(data)
    start_indices = get_start_indices(data)

    chunks = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            chunk_start = start_indices[node.lineno - 1]
            chunk_end = start_indices[node.end_lineno if node.end_lineno
                                      else 0] - 1
            chunk = MinimalSource(file_path=path,
                                  first_character_index=chunk_start,
                                  last_character_index=chunk_end)
            chunks.append(chunk)

    return chunks
