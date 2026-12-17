import numpy
from typing import List, Dict
from collections import Counter
from scipy.sparse import csc_matrix, load_npz, save_npz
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
                       ) -> numpy.ndarray:
    """ Generates the term frequency matrix for all chunks.

    Args:
        chunks: List of MinimalSource chunks.
        word_dict: Dictionary mapping words to token IDs.
        tokenized_chunks: Optional pre-tokenized words for each chunk.
    Returns:
        2D numpy array where tf_matrix[i][j] is the frequency of term j
        in chunk i.
    """
    nb_chunks = len(chunks)
    nb_tokens = len(word_dict)
    tf_matrix = numpy.zeros((nb_chunks, nb_tokens), dtype=numpy.int32)
    tokens_list = (tokenized_chunks if tokenized_chunks is not None
                   else tokenize_chunks(chunks))

    for i in range(nb_chunks):
        calculate_term_frequency(chunks[i], word_dict, nb_tokens, i,
                                 tf_matrix, chunk_words=tokens_list[i])

    return tf_matrix


def generate_idf_vector(tf_matrix: numpy.ndarray) -> numpy.ndarray:
    """ Generates the Inverse Document Frequency (IDF) vector.

    Args:
        tf_matrix: The term frequency matrix.
    Returns:
        1D numpy array of IDF scores for each term.
    """
    nb_chunks = len(tf_matrix)
    occurrences = numpy.count_nonzero(tf_matrix, axis=0)

    idf_result: numpy.ndarray = numpy.log((nb_chunks - occurrences + 0.05) /
                                          (occurrences + 0.05))
    return idf_result
