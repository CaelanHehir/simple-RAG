import json
from typing import List


def check_iou(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    """ Calculates Intersection over Union (IoU) for two character ranges.

    Args:
        a_start: Start index of first range.
        a_end: End index of first range.
        b_start: Start index of second range.
        b_end: End index of second range.
    Returns:
        IoU score between 0 and 1.
    """
    intersection = max(0, min(a_end, b_end) - max(a_start, b_start))

    if intersection == 0:
        return 0.0

    union = max(a_end, b_end) - min(a_start, b_start)

    return intersection / union


def find_recall_metric(output_path: str, ref_path: str, k: int) -> float:
    """ Calculates recall@k metric for retrieval evaluation.

    Args:
        output_path: Path to the search results file to evaluate.
        ref_path: Path to the reference answers file.
        k: The k value for recall@k calculation.
    Returns:
        Average recall@k score across all questions.
    """
    with open(output_path, "r") as f:
        output = json.load(f)
    with open(ref_path, "r") as f:
        answers = json.load(f)

    recall_lst: List[float] = []
    for a_question in answers["rag_questions"]:
        for d_question in output["search_results"]:
            if a_question["question_id"] == d_question["question_id"]:
                nb_sources = 0
                for a_source in a_question["sources"]:
                    found = False
                    if k > len(d_question["retrieved_sources"]):
                        raise ValueError("ERROR: invalid k value")
                    for b_source in d_question["retrieved_sources"][:k]:
                        if (
                            a_source["file_path"] == b_source["file_path"]
                            and (
                                check_iou(a_source["first_character_index"],
                                          a_source["last_character_index"],
                                          b_source["first_character_index"],
                                          b_source["last_character_index"])
                            ) >= 0.05
                        ):
                            found = True
                            break
                    if found:
                        nb_sources += 1
                recall_lst.append(nb_sources / len(a_question["sources"]))

    return sum(recall_lst) / len(recall_lst)
