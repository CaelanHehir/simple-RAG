from typing import Any, List, Dict, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are a question answering agent. Use ONLY the provided context to "
    "answer the user's question. Provide a detailed and complete answer with "
    "specific class names, method names, and implementation details."
)


def load_llm(model_name: str) -> Tuple[Any, Any]:
    """Loads a causal LM and tokenizer with automatic device placement.

    Args:
        model_name: Hugging Face model identifier or local path.
    Returns:
        Tuple of (model, tokenizer).
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer


def build_prompt(context_chunks: List[Tuple[str, str]], question: str) -> str:
    """Builds a plain-text prompt for models without a chat template.

    Args:
        context_chunks: List of tuples (file_path, content) for context.
        question: The question to answer.
    Returns:
        Formatted prompt string for the LLM.
    """
    context_parts = [
        f"[Source: {file_path}]\n{content}"
        for file_path, content in context_chunks
    ]
    context = "\n\n".join(context_parts)
    return (f"{SYSTEM_PROMPT}\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer: ")


def build_messages(context_chunks: List[Tuple[str, str]], question: str
                   ) -> List[Dict[str, str]]:
    """Builds chat messages for instruction-tuned models.

    Args:
        context_chunks: List of tuples (file_path, content) for context.
        question: The question to answer.
    Returns:
        List of role/content message dicts for apply_chat_template.
    """
    context_parts = [f"[Source: {file_path}]\n{content}"
                     for file_path, content in context_chunks]
    context = "\n\n".join(context_parts)
    return [{"role": "system",
             "content": SYSTEM_PROMPT},
            {"role": "user",
             "content": f"Context:\n{context}\n\nQuestion: {question}",
            }]


def format_for_model(context_chunks: List[Tuple[str, str]],
                     question: str, tokenizer: Any) -> str:
    """Formats the prompt using the tokenizer's chat template if available."""
    if getattr(tokenizer, "chat_template", None):
        messages = build_messages(context_chunks, question)
        try:
            rendered: str = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return rendered
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            return rendered
    return build_prompt(context_chunks, question)


def add_sources(answer: str, context_chunks: List[Tuple[str, str]]) -> str:
    """Appends unique retrieved source file paths to the answer.

    Args:
        answer: The generated answer without sources.
        context_chunks: List of tuples (file_path, content) for context.
    Returns:
        Answer with deduplicated sources appended.
    """
    if not context_chunks:
        return answer

    unique_sources = list(dict.fromkeys(path for path, _ in context_chunks))
    sources_block = "\n".join(f"- {path}" for path in unique_sources)
    return f"{answer}\n\nSources:\n{sources_block}"


def generate_answer(context_chunks: List[Tuple[str, str]],
                    question: str,
                    model: Any,
                    tokenizer: Any,
                    max_new_tokens: int = 256
                    ) -> str:
    """Generates an answer using the LLM with provided context.

    Args:
        context_chunks: List of tuples (file_path, content) for context.
        question: The question to answer.
        model: The LLM model to use for generation.
        tokenizer: The tokenizer for the model.
        max_new_tokens: Maximum number of tokens to generate.
    Returns:
        Generated answer as a string with sources appended.
    """
    model.eval()

    prompt = format_for_model(context_chunks, question, tokenizer)
    max_ctx = int(getattr(model.config, "max_position_embeddings", 4096))
    max_input_tokens = max(256, max_ctx - max_new_tokens)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )
    inputs = inputs.to(model.device)

    with torch.inference_mode():
        output_tokens = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.2,
            top_p=0.8,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output_tokens[0][inputs["input_ids"].shape[-1]:]
    answer: str = tokenizer.decode(generated, skip_special_tokens=True).strip()

    return add_sources(answer, context_chunks)
