import numpy
from typing import List, Dict
from collections import Counter
from scipy.sparse import csc_matrix
from src.design.data_models import MinimalSource
from src.indexing.indexer import tokenize_chunks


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
        Sparse CSC matrix where tf_matrix[i, j] is the frequency of term j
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
