import src.design.config as config
from src.indexing.bm25 import Best_Matcher
from src.design.data_models import (RagDataset, MinimalAnswer,
                                    StudentSearchResultsAndAnswer)
from typing import List, Any
import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          StoppingCriteria, StoppingCriteriaList)


class SentenceStoppingCriteria(StoppingCriteria):
    """ Stops generation when END appears in the generated text. """

    def __init__(self, tokenizer: AutoTokenizer) -> None:
        self.tokenizer = tokenizer
        self.prompt_length = 0

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor,
                 **kwargs: object) -> bool:
        if self.prompt_length == 0:
            self.prompt_length = input_ids.shape[-1]
            return False

        generated_text = self.tokenizer.decode(  # type: ignore[attr-defined]
            input_ids[0, self.prompt_length:],
            skip_special_tokens=True)
        return ' END' in generated_text or generated_text.endswith('END')


def build_prompt(context_chunks: list[tuple[str, str]], question: str) -> str:
    """Builds a prompt for the LLM with context and question.

    Args:
        context_chunks: List of tuples (file_path, content) for context.
        question: The question to answer.
    Returns:
        Formatted prompt string for the LLM.
    """
    context_parts = []
    for file_path, content in context_chunks:
        context_parts.append(f"[Source: {file_path}]\n{content}")
    context = "\n\n".join(context_parts)
    return ("You are a question answering agent. Use ONLY the provided "
            "context to answer the user's question. Provide a detailed and "
            "complete answer with specific class names, method names, "
            "and implementation details. "
            "When finished, end your response with END.\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer:")


def add_sources(answer: str, context_chunks: list[tuple[str, str]]) -> str:
    """Adds the primary source to the answer.

    Args:
        answer: The generated answer without sources.
        context_chunks: List of tuples (file_path, content) for context.
    Returns:
        Answer with primary source appended in format:
            *Answer* (from *source_path*)
    """
    if not context_chunks:
        return answer

    # Use only the first (most relevant) source
    primary_source = context_chunks[0][0]
    answer_with_source = f"{answer} (from {primary_source})"

    return answer_with_source


def generate_answer(context_chunks: list[tuple[str, str]], question: str,
                    model: Any, tokenizer: Any) -> str:
    """Generates an answer using the LLM with provided context.

    Args:
        context_chunks: List of tuples (file_path, content) for context.
        question: The question to answer.
        model: The LLM model to use for generation.
        tokenizer: The tokenizer for the model.
    Returns:
        Generated answer as a string with sources appended.
    """
    model.eval()

    prompt = build_prompt(context_chunks, question)
    inputs = tokenizer(prompt, return_tensors="pt")

    # Use stopping criteria to stop at complete sentences
    stopping_criteria = StoppingCriteriaList(
        [SentenceStoppingCriteria(tokenizer)])

    with torch.inference_mode():
        output_tokens = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.2,
            top_p=0.8,
            pad_token_id=tokenizer.eos_token_id,
            stopping_criteria=stopping_criteria)

    generated = output_tokens[0][inputs["input_ids"].shape[-1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()

    # Remove END marker
    answer = answer.replace(' END', '').replace('END', '').strip()

    # Add sources in the correct format
    answer_with_sources = add_sources(answer, context_chunks)

    return answer_with_sources


def answer_questions(bm: Best_Matcher, q_dataset: RagDataset
                     ) -> StudentSearchResultsAndAnswer:
    """ Answers all questions using BM25 retrieval and LLM generation.

    Args:
        bm: Best_Matcher instance with indexed knowledge base.
        q_dataset: RagDataset containing questions to answer.
    Returns:
        StudentSearchResultsAndAnswer with answers and sources for all
        questions.
    """
    answers: List[MinimalAnswer] = []
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        torch_dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    for q in q_dataset.rag_questions:
        chunks = bm.get_top_k_chunks(q).retrieved_sources
        chunks_str = []
        for chunk in chunks:
            file = chunk.file_path
            with open(file, 'r') as fd:
                file_data = fd.read()
            start = chunk.first_character_index
            end = chunk.last_character_index
            # Include file path with content
            chunks_str.append((file, file_data[start:end]))

        gen_answer = generate_answer(chunks_str, q.question, model,
                                     tokenizer)
        answer = MinimalAnswer(question_id=q.question_id,
                               question_str=q.question,
                               retrieved_sources=chunks,
                               answer=gen_answer)
        answers.append(answer)

    answered_questions_data = StudentSearchResultsAndAnswer(
        search_results=answers,
        k=config.K_VALUE)

    return answered_questions_data
