import numpy
from typing import List, Dict
from collections import Counter
from scipy.sparse import csc_matrix
from src.design.data_models import MinimalSource
from src.indexing.indexer import get_chunk_words, tokenize_chunks


def calculate_term_frequency(chunk: MinimalSource, words: Dict[str, int],
                             size: int, index: int,
                             tf_matrix: numpy.ndarray,
                             chunk_words: List[str] | None = None) -> None:
    """ Calculates term frequencies for a chunk and updates the TF matrix.

    Args:
        chunk: The MinimalSource chunk to process.
        words: Dictionary mapping words to token IDs.
        size: Total number of unique tokens.
        index: Row index in the TF matrix for this chunk.
        tf_matrix: The TF matrix to update in-place.
        chunk_words: Optional pre-tokenized words for this chunk.
    """
    tokens = chunk_words if chunk_words is not None else get_chunk_words(chunk)
    word_ids = [words[word] for word in tokens]

    if word_ids:
        tf_matrix[index] = numpy.bincount(word_ids, minlength=size)


def generate_tf_matrix(chunks: List[MinimalSource],
                       word_dict: Dict[str, int],
                       tokenized_chunks: List[List[str]] | None = None
                       ) -> csc_matrix:
    """ Generates the term frequency matrix for all chunks.

    Args:
        chunks: List of MinimalSource chunks.
        word_dict: Dictionary mapping words to token IDs.
        tokenized_chunks: Optional pre-tokenized words for each chunk.
    Returns:
        2D numpy array where tf_matrix[i][j] is the frequency of term j
        in chunk i.
    """
    tokens_list = (tokenized_chunks if tokenized_chunks is not None
                   else tokenize_chunks(chunks))
    rows: list[int] = []
    cols: list[int] = []
    data: list[int] = []
    for i, tokens in enumerate(tokens_list):
        counts = Counter(word_dict[word] for word in tokens)
        for token, count in counts.items():
            rows.append(i)
            cols.append(token)
            data.append(count)

    nb_chunks = len(chunks)
    nb_tokens = len(word_dict)
    tf_matrix = csc_matrix((data, (rows, cols)), shape=(nb_chunks, nb_tokens),
                           dtype=numpy.int32)

    return tf_matrix


def generate_idf_vector(tf_matrix: csc_matrix) -> numpy.ndarray:
    """ Generates the Inverse Document Frequency (IDF) vector.

    Args:
        tf_matrix: The term frequency matrix.
    Returns:
        1D numpy array of IDF scores for each term.
    """
    nb_chunks = tf_matrix.shape[0]
    occurrences = tf_matrix.getnnz(axis=0)

    idf_result: numpy.ndarray = numpy.log((nb_chunks - occurrences + 0.05) /
                                          (occurrences + 0.05))
    return idf_result
