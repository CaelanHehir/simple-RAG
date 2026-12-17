import json
import numpy
from typing import List
from pathlib import Path
from tqdm.auto import tqdm  # type: ignore[import-untyped]
from scipy.sparse import csc_matrix, load_npz, save_npz
from src.indexing.indexer import split_identifier as get_query_terms
from src.design.data_models import (MinimalSource, UnansweredQuestion,
                                    MinimalSearchResults, StudentSearchResults)
import src.design.config as config


class Best_Matcher:
    """ BM25 ranking system for information retrieval.

    Implements BM25 algorithm to score and rank document chunks based on
    query relevance.

    Attributes:
        tf_matrix: Term frequency matrix where tf_matrix[i][j] is the
                   frequency of term j in chunk i.
        idf_vector: Inverse document frequency scores for each term.
        avgdl: Average length of chunks.
        term_dict: Dictionary mapping terms to their token IDs.
        chunk_data: List of MinimalSource chunks indexed.
    """
    def __init__(self, tf_matrix: csc_matrix, idf_vector: numpy.ndarray,
                 avgdl: float, term_dict: dict[str, int],
                 chunk_data: List[MinimalSource],
                 chunk_lengths: numpy.ndarray | None = None) -> None:
        self.tf_matrix = tf_matrix
        self.idf_vector = idf_vector
        self.avgdl = avgdl
        self.term_dict = term_dict
        self.chunk_data = chunk_data
        if chunk_lengths is None:
            self.chunk_lengths: numpy.ndarray = numpy.asarray(
                tf_matrix.sum(axis=1)).reshape(-1, 1)
        else:
            self.chunk_lengths = chunk_lengths.reshape(-1, 1)

    @classmethod
    def init_bm25(cls, database: str) -> "Best_Matcher":
        """ Initializes BM25 index, loading existing or creating new.

        Args:
            database: Path to the database directory.
        Returns:
            Best_Matcher instance with loaded or newly created index.
        """
        if index_exists():
            return load_bm25_index()
        else:
            return create_bm25_index(database)

    def get_score_list(self, query: str) -> numpy.ndarray:
        """ Calculates BM25 scores for all chunks relative to a query.

        Args:
            query: The query string.
        Returns:
            Numpy array of BM25 scores, one per chunk.
        """
        terms = get_query_terms(query)
        term_ids: list[int] = []

        for term in terms:
            if term in self.term_dict:
                term_ids.append(self.term_dict[term])

        if not term_ids:
            return numpy.zeros(self.tf_matrix.shape[0])

        tf = self.tf_matrix[:, term_ids].toarray().astype(numpy.float32)
        idf = self.idf_vector[term_ids]

        norm = config.TF_K1 * (
            1 - config.LN_B +
            (self.chunk_lengths / self.avgdl) * config.LN_B) + tf
        normalized_tf = (tf * (config.TF_K1 + 1)) / norm

        scores: numpy.ndarray = (normalized_tf * idf).sum(axis=1)

        for i, chunk in enumerate(self.chunk_data):
            if not chunk.file_path.endswith('.md'):
                continue

            file_path = chunk.file_path.lower()
            filename = file_path.split('/')[-1].rsplit('.', 1)[0]
            filename_terms = get_query_terms(filename)

            matches = sum(1 for term in terms if term in filename_terms)
            if matches > 0:
                boost_factor = 1.0 + (matches * 0.10)
                scores[i] *= boost_factor

        return scores

    def get_top_k_chunks(self, q: UnansweredQuestion) -> MinimalSearchResults:
        """ Retrieves top-k chunks most relevant to a question.

        Args:
            q: The UnansweredQuestion to search for.
        Returns:
            MinimalSearchResults containing the top-k retrieved chunks.
        """
        question = q.question
        scores = self.get_score_list(question)
        top_indices = numpy.argsort(scores)[::-1][:config.K_VALUE]
        top_chunks = [self.chunk_data[i] for i in top_indices]
        result = MinimalSearchResults(question_id=q.question_id,
                                      question_str=q.question,
                                      retrieved_sources=top_chunks)
        return result

    def get_search_results(self, questions: List[UnansweredQuestion]
                           ) -> StudentSearchResults:
        """ Processes multiple questions and returns search results for each.

        Args:
            questions: List of UnansweredQuestion objects.
        Returns:
            StudentSearchResults containing search results for all questions.
        """
        search_results: List[MinimalSearchResults] = []
        for q in tqdm(questions, desc="Searching dataset", unit="question"):
            result = self.get_top_k_chunks(q)
            search_results.append(result)
        output = StudentSearchResults(search_results=search_results,
                                      k=config.K_VALUE)
        return output


def calculate_avg_len(tf_matrix: numpy.ndarray) -> float:
    """ Calculates the average chunk length from the TF matrix.

    Args:
        tf_matrix: The term frequency matrix.
    Returns:
        Average length of all chunks.
    """
    chunk_lengths = numpy.asarray(tf_matrix.sum(axis=1))
    average = numpy.mean(chunk_lengths)
    return float(average)


def index_exists() -> bool:
    """ Checks if a BM25 index already exists on disk.

    Returns:
        True if all index files exist, False otherwise.
    """
    return (Path(f"{config.BM25_INDEX_PATH}/tf_matrix.npz").exists() and
            Path(f"{config.BM25_INDEX_PATH}/idf_vector.npy").exists() and
            Path(f"{config.BM25_INDEX_PATH}/avgdl.npy").exists() and
            Path(f"{config.BM25_INDEX_PATH}/term_dict.json").exists() and
            Path(config.PY_CHUNK_DATA).exists() and
            Path(config.MD_CHUNK_DATA).exists())


def load_bm25_index() -> "Best_Matcher":
    """ Loads a previously saved BM25 index from disk.

    Returns:
        Best_Matcher instance with loaded index data.
    """
    with tqdm(total=6, desc="Loading bm25 index", unit="step") as progress:
        progress.set_postfix_str("loading tf matrix")
        tf_matrix = csc_matrix(
            load_npz(f"{config.BM25_INDEX_PATH}/tf_matrix.npz"))
        progress.update(1)

        progress.set_postfix_str("loading idf vector")
        idf_vector = numpy.load(f"{config.BM25_INDEX_PATH}/idf_vector.npy")
        progress.update(1)

        progress.set_postfix_str("loading average length")
        avgdl = float(numpy.load(f"{config.BM25_INDEX_PATH}/avgdl.npy"))
        progress.update(1)

        progress.set_postfix_str("loading term dictionary")
        with open(f"{config.BM25_INDEX_PATH}/term_dict.json") as f:
            term_dict = json.load(f)
        progress.update(1)

        progress.set_postfix_str("loading python chunks")
        with open(config.PY_CHUNK_DATA) as fd:
            py_chunks = [MinimalSource(**c) for c in json.load(fd)]
        progress.update(1)

        progress.set_postfix_str("loading markdown chunks")
        with open(config.MD_CHUNK_DATA) as fd:
            md_chunks = [MinimalSource(**c) for c in json.load(fd)]
        progress.update(1)

    chunk_lengths_path = Path(f"{config.BM25_INDEX_PATH}/chunk_lengths.npy")
    chunk_lengths = (numpy.load(chunk_lengths_path)
                     if chunk_lengths_path.exists() else None)

    chunk_data = py_chunks + md_chunks
    return Best_Matcher(tf_matrix, idf_vector, avgdl, term_dict, chunk_data,
                        chunk_lengths=chunk_lengths)


def create_bm25_index(database: str) -> "Best_Matcher":
    """Creates a new BM25 index from a database directory.

    Chunks the codebase, builds the index, and saves it to disk.

    Args:
        database: Path to the database/repository directory.
    Returns:
        Best_Matcher instance with newly created index.
    """
    from src.chunking.python_chunker import py_chunker
    from src.chunking.markdown_chunker import md_chunker
    from src.indexing.indexer import (build_token_dict_from_tokens,
                                      tokenize_chunks)
    from src.indexing.tf_calculator import (generate_tf_matrix,
                                            generate_idf_vector)

    Path(config.CHUNKS_PATH).mkdir(parents=True, exist_ok=True)
    Path(config.BM25_INDEX_PATH).mkdir(parents=True, exist_ok=True)

    with tqdm(total=7, desc="Building bm25 index", unit="step") as progress:
        progress.set_postfix_str("chunking codebase files")
        py_chunks = py_chunker(database)
        md_chunks = md_chunker(database)
        chunk_data = py_chunks + md_chunks
        progress.update(1)

        progress.set_postfix_str("saving chunks to disk")
        with open(config.PY_CHUNK_DATA, "w") as fd:
            json.dump([c.model_dump() for c in py_chunks], fd, indent=4)
        with open(config.MD_CHUNK_DATA, "w") as fd:
            json.dump([c.model_dump() for c in md_chunks], fd, indent=4)
        progress.update(1)

        progress.set_postfix_str("creating word dictionary")
        tokenized_chunks = tokenize_chunks(chunk_data)
        term_dict = build_token_dict_from_tokens(tokenized_chunks)
        progress.update(1)

        progress.set_postfix_str("generating term-frequency matrix")
        tf_matrix = generate_tf_matrix(chunk_data, term_dict,
                                       tokenized_chunks=tokenized_chunks)
        progress.update(1)

        progress.set_postfix_str("generating inverse term-frequency vector")
        idf_vector = generate_idf_vector(tf_matrix)
        progress.update(1)

        progress.set_postfix_str("calculating average chunk length")
        chunk_lengths = numpy.asarray(tf_matrix.sum(axis=1))
        avgdl = float(numpy.mean(chunk_lengths))
        progress.update(1)

        progress.set_postfix_str("saving index to disk")
        save_npz(f"{config.BM25_INDEX_PATH}/tf_matrix.npz", tf_matrix)
        numpy.save(f"{config.BM25_INDEX_PATH}/idf_vector.npy", idf_vector)
        numpy.save(f"{config.BM25_INDEX_PATH}/avgdl.npy", numpy.array(avgdl))
        numpy.save(f"{config.BM25_INDEX_PATH}/chunk_lengths.npy",
                   chunk_lengths)
        with open(f"{config.BM25_INDEX_PATH}/term_dict.json", "w") as fd:
            json.dump(term_dict, fd, indent=4)
        progress.update(1)

    return Best_Matcher(tf_matrix, idf_vector, avgdl, term_dict, chunk_data,
                        chunk_lengths=chunk_lengths)
