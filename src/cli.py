import json
from typing import Any
from pathlib import Path
from tqdm.auto import tqdm  # type: ignore[import-untyped]

import src.design.config as config
from src.design.data_models import (MinimalAnswer, MinimalSearchResults,
                                    StudentSearchResults,
                                    StudentSearchResultsAndAnswer,
                                    UnansweredQuestion)
from src.indexing.bm25 import Best_Matcher, create_bm25_index
from src.responses.evaluation import find_recall_metric
from src.responses.question_parser import get_questions


def read_source_text(file_path: str, start: int, end: int) -> str:
    """ Reads a file and outputs a section of it.

    Args:
        file_path: The file to read.
        start: The index of the first character in the chunk.
        end: The index of the last character in the chunk.
    Returns:
        The chunk text from start to end.
    """
    with open(file_path, "r") as fd:
        data = fd.read()
    return data[start:end]


def save_json(data: dict[str, Any], output_path: Path) -> None:
    """ Saves data to the specified output file.

    Args:
        data: Dictionary containing search results or answers.
        output_path: File to write to.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as fd:
        json.dump(data, fd, indent=4)


def format_search_results(search_result: MinimalSearchResults, k: int,
                          as_json: bool = False) -> str:
    """Formats search results as human-readable text or JSON.

    Args:
        search_result: Retrieved chunks for a single question.
        k: The number of retrieved chunks requested.
        as_json: If True, return a JSON string instead of readable text.
    Returns:
        Formatted search results string.
    """
    if as_json:
        data = {
            "question_id": search_result.question_id,
            "question_str": search_result.question_str,
            "retrieved_sources": [
                source.model_dump()
                for source in search_result.retrieved_sources
            ],
            "k": k,
        }
        return json.dumps(data, indent=4)

    lines = [f"\nTop {len(search_result.retrieved_sources)} results for: "
             f"{search_result.question_str}\n"]
    for idx, src in enumerate(search_result.retrieved_sources, start=1):
        span = f"[{src.first_character_index}:{src.last_character_index}]"
        lines.append(f"{idx}. {src.file_path} {span}")
        try:
            snippet = read_source_text(src.file_path,
                                       src.first_character_index,
                                       src.last_character_index)
            preview = " ".join(snippet.split())
            if len(preview) > 160:
                preview = preview[:157] + "..."
            lines.append(f"   {preview}")
        except OSError:
            lines.append("   <source file unavailable>")
    return "\n".join(lines)


class CLI:
    """Command-line interface for the RAG system.

    Provides methods to index documents, search queries, answer questions,
    and evaluate retrieval performance.
    """
    def index(self, max_chunk_size: int = config.MAX_CHUNK_SIZE,
              force_rebuild: bool = False) -> None:
        """ Creates the bm25 index for the RAG system.

        Args:
            max_chunk_size: Maximum allowed size for chunks.
            force_rebuild: If set to true, the index will be rebuilt even if
                           it already exists.
        """
        config.MAX_CHUNK_SIZE = int(max_chunk_size)

        with tqdm(total=1, desc="Preparing index", unit="step") as progress:
            if force_rebuild:
                create_bm25_index(config.DATABASE_PATH)
            else:
                Best_Matcher.init_bm25(config.DATABASE_PATH)
            progress.update(1)

        tqdm.write(f"Indices saved under {config.BM25_OUTPUT_PATH}")

    def search(self, question: str, k: int = config.K_VALUE,
               as_json: bool = False) -> None:
        """Searches the bm25 index and displays the top k chunks most relevant
        to the given question.

        Args:
            question: A string containing a question about the codebase.
            k: The number of relevant chunks to find.
            as_json: If True, output results as raw JSON.
        """
        config.K_VALUE = int(k)
        with tqdm(total=2, desc="Searching question", unit="step") as progress:
            bm = Best_Matcher.init_bm25(config.DATABASE_PATH)
            progress.update(1)

            query = UnansweredQuestion(question=question)
            search_result = bm.get_top_k_chunks(query)
            progress.update(1)

        formatted = format_search_results(search_result, int(k),
                                          as_json=as_json)
        tqdm.write(formatted)

    def search_dataset(self, dataset_path: str = config.DOCS_Q_PATH,
                       k: int = config.K_VALUE,
                       save_directory: str = config.RESULTS_PATH) -> None:
        """ Searches the bm25 index and saves the top k chunks for every
            question in the dataset to the specified directory.

        Args:
            dataset_path: File containing the questions.
            k: The number of relevant chunks the find for each question.
            save_directory: The location to save the results to.
        """
        config.K_VALUE = int(k)
        bm = Best_Matcher.init_bm25(config.DATABASE_PATH)

        dataset = get_questions(dataset_path)
        results = bm.get_search_results(dataset.rag_questions)

        output_path = Path(save_directory) / Path(dataset_path).name
        save_json(results.model_dump(), output_path)

        tqdm.write(f"Saved student_search_results to {output_path}")

    def answer(self, question: str, k: int = config.K_VALUE,
               model_name: str = config.MODEL_NAME) -> str:
        """Generates an answer to the given question.

        Args:
            question: A string containing a question about the codebase.
            k: The number of relevant chunks to retrieve as context.
            model_name: The LLM model to use for generation.
        """
        from src.responses.responder import generate_answer, load_llm

        config.K_VALUE = int(k)
        with tqdm(total=4, desc="Answering question", unit="step") as progress:
            bm = Best_Matcher.init_bm25(config.DATABASE_PATH)
            progress.update(1)

            query = UnansweredQuestion(question=question)
            search_result = bm.get_top_k_chunks(query)

            contexts = [
                (source.file_path,
                 read_source_text(source.file_path,
                                  source.first_character_index,
                                  source.last_character_index))
                for source in search_result.retrieved_sources]
            progress.update(1)

            model, tokenizer = load_llm(model_name)
            progress.update(1)

            answer_text = generate_answer(contexts, question, model,
                                          tokenizer)
            progress.update(1)

        return answer_text

    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str = config.ANSWER_PATH,
                       model_name: str = config.MODEL_NAME) -> None:
        """ Generates answers for all questions in search results.

        Args:
            student_search_results_path: Path to the search results JSON file.
            save_directory: Directory to save the answers.
            model_name: The LLM model to use for generation.
        """
        from src.responses.responder import generate_answer, load_llm

        with open(student_search_results_path, "r") as fd:
            raw = json.load(fd)
        search_data = StudentSearchResults.model_validate(raw)

        tqdm.write(
            f"Loaded {len(search_data.search_results)} questions from "
            f"{student_search_results_path}")

        model, tokenizer = load_llm(model_name)

        answers = []
        total = len(search_data.search_results)

        for result in tqdm(search_data.search_results, total=total,
                           desc="Answering dataset", unit="question"):
            contexts = [
                (source.file_path,
                 read_source_text(source.file_path,
                                  source.first_character_index,
                                  source.last_character_index))
                for source in result.retrieved_sources]

            try:
                answer_text = generate_answer(contexts, result.question_str,
                                              model, tokenizer)
            except Exception as e:
                import traceback
                tqdm.write(f"Error: {e}")
                traceback.print_exc()
                answer_text = "None"

            answers.append(MinimalAnswer(
                question_id=result.question_id,
                question_str=result.question_str,
                retrieved_sources=result.retrieved_sources,
                answer=answer_text))

        output = StudentSearchResultsAndAnswer(search_results=answers,
                                               k=search_data.k)

        input_filename = Path(student_search_results_path).name
        output_path = Path(save_directory) / input_filename
        save_json(output.model_dump(), output_path)

        tqdm.write(f"Saved student_search_results_and_answer to {output_path}")

    def evaluate(self, student_answer_path: str, dataset_path: str,
                 k: int = config.K_VALUE) -> None:
        """ Evaluates retrieval results against ground truth using recall@k.

        Args:
            student_answer_path: Path to the student's search results file.
            dataset_path: Path to the reference answers file.
            k: The k value for recall@k metric.
        """
        metric = find_recall_metric(student_answer_path, dataset_path, int(k))

        tqdm.write(f"Recall@{int(k)}: {metric:.4f}")
