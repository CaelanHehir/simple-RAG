from src.design.data_models import UnansweredQuestion, RagDataset
import json
from typing import List


def get_questions(path: str) -> RagDataset:
    """ Loads questions from a JSON dataset file.

    Args:
        path: Path to the dataset JSON file.
    Returns:
        RagDataset containing the loaded questions.
    """
    with open(path, 'r') as f:
        data = json.load(f)
    raw_questions = data["rag_questions"]

    questions: List[UnansweredQuestion] = []
    for q in raw_questions:
        questions.append(UnansweredQuestion(question_id=q["question_id"],
                                            question=q["question"]))

    output = RagDataset(rag_questions=questions)
    return output
