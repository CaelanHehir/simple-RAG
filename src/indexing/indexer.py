import re
import json
from typing import List, Dict
from src.design.data_models import MinimalSource


def split_identifier(token: str) -> List[str]:
    """ Splits identifiers by underscores, hyphens, and camelCase.

    Args:
        token: The identifier token to split.
    Returns:
        List of lowercase token parts.
    """
    parts = re.split(r"[_\-]+", token)
    expanded: list[str] = []

    for part in parts:
        if not part:
            continue

        camel_parts = re.findall(
            r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+", part)
        if camel_parts:
            expanded.extend(piece.lower() for piece in camel_parts)
        else:
            expanded.append(part.lower())

    return expanded


def get_source_name_words(chunk: MinimalSource) -> List[str]:
    """ Extracts and boosts words from the source file name.

    Args:
        chunk: The MinimalSource chunk.
    Returns:
        List of words from the filename, boosted 6x for importance.
    """
    source_name = re.sub(r"\.[^.]+$", "", chunk.file_path.split("/")[-1])
    words = split_identifier(source_name)

    boosted_words: List[str] = []
    for word in words:
        boosted_words.extend([word] * 6)

    return boosted_words


def get_chunk_words(chunk: MinimalSource,
                    file_cache: Dict[str, str] | None = None) -> List[str]:
    """ Extracts and expands words from a chunk.

    Args:
        chunk: The MinimalSource chunk.
        file_cache: Optional cache mapping file paths to file contents.
    Returns:
        List of expanded words from the chunk with source name boosting.
    """
    file = chunk.file_path
    if file_cache is not None:
        if file not in file_cache:
            with open(file, 'r') as fd:
                file_cache[file] = fd.read()
        file_data = file_cache[file]
    else:
        with open(file, 'r') as fd:
            file_data = fd.read()

    start = chunk.first_character_index
    end = chunk.last_character_index

    file_section = file_data[start:end]
    words = re.findall(r"[A-Za-z0-9_]+", file_section)

    expanded_words: List[str] = []
    expanded_words.extend(get_source_name_words(chunk))

    for t in words:
        expanded_words.extend(split_identifier(t))

    return expanded_words


def tokenize_chunks(chunks: List[MinimalSource]) -> List[List[str]]:
    """Tokenizes all chunks while reading each source file from disk once.

    Args:
        chunks: List of MinimalSource chunks to tokenize.
    Returns:
        List of token lists, aligned with the input chunks.
    """
    file_cache: Dict[str, str] = {}
    return [get_chunk_words(chunk, file_cache) for chunk in chunks]


def build_token_dict_from_tokens(tokenized_chunks: List[List[str]]
                                 ) -> Dict[str, int]:
    """Builds a token-to-ID dictionary from pre-tokenized chunks.

    Args:
        tokenized_chunks: List of word lists, one per chunk.
    Returns:
        Dictionary mapping each unique token to a sequential integer ID.
    """
    dictionary: Dict[str, int] = {}
    for chunk_words in tokenized_chunks:
        for word in chunk_words:
            if word not in dictionary:
                dictionary[word] = len(dictionary)
    return dictionary


def build_dictionary(chunks: List[MinimalSource]) -> Dict[str, int]:
    """ Builds a dictionary of unique words from all chunks.

    Args:
        chunks: List of MinimalSource chunks to extract words from.
    Returns:
        Dictionary mapping words to 0 (for later tokenization).
    """
    file_cache: Dict[str, str] = {}
    dictionary: Dict[str, int] = {}
    for chunk in chunks:
        for word in get_chunk_words(chunk, file_cache):
            if word not in dictionary:
                dictionary[word] = 0

    return dictionary


def merge_dictionaries(dict1: Dict[str, int], dict2: Dict[str, int]
                       ) -> Dict[str, int]:
    """ Merges two dictionaries using union operator.

    Args:
        dict1: First dictionary.
        dict2: Second dictionary.
    Returns:
        Merged dictionary containing all keys from both inputs.
    """
    return dict1 | dict2


def tokenize_words(dictionary: Dict[str, int]) -> Dict[str, int]:
    """ Assigns unique token IDs to each word in the dictionary.

    Args:
        dictionary: Dictionary with words as keys.
    Returns:
        Dictionary with words mapped to unique integer token IDs.
    """
    i = 0
    for word in dictionary:
        dictionary[word] = i
        i += 1

    return dictionary


def generate_token_dict(py_file: str, md_file: str) -> Dict[str, int]:
    """ Creates a dictionary of all tokens from both python and markdown files
        in the codebase.

    Args:
        py_file: File containing the python file chunks.
        md_file: FIle containing the markdown file chunks.
    Returns:
        The token dictionary.
        """
    with open(py_file, 'r') as f:
        python_chunks = [MinimalSource.model_validate(c) for c in json.load(f)]
    with open(md_file, 'r') as f:
        markdown_chunks = [
            MinimalSource.model_validate(c) for c in json.load(f)
        ]

    py_dict = build_dictionary(python_chunks)
    md_dict = build_dictionary(markdown_chunks)

    dictionary = merge_dictionaries(py_dict, md_dict)
    tokenize_words(dictionary)

    return dictionary
