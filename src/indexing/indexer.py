import re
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
