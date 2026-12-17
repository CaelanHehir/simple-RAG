from typing import Any

import src.design.config as config
from src.cli import format_search_results, read_source_text
from src.design.data_models import UnansweredQuestion
from src.indexing.bm25 import Best_Matcher, create_bm25_index


HELP_TEXT = """Commands:
  <question>          Retrieve context and generate an answer
  /search <query>     Search the index without running the LLM
  /k [num]            Show or set the number of retrieved chunks
  /model [name]       Show or set the LLM model name
  /reindex            Rebuild the BM25 index from scratch
  /help               Show this help message
  /quit, /exit        Exit the interactive session"""


class RAGRepl:
    """Interactive REPL session for querying the RAG system.

    Keeps the BM25 index loaded across queries and lazily loads the LLM
    only when an answer is requested.
    """

    def __init__(self, k: int = config.K_VALUE,
                 model_name: str = config.MODEL_NAME) -> None:
        self.k = int(k)
        self.model_name = model_name
        self.bm: Best_Matcher | None = None
        self.model: Any = None
        self.tokenizer: Any = None

    def _ensure_index(self) -> Best_Matcher:
        if self.bm is None:
            self.bm = Best_Matcher.init_bm25(config.DATABASE_PATH)
        return self.bm

    def _ensure_model(self) -> tuple[Any, Any]:
        if self.model is None or self.tokenizer is None:
            from src.responses.responder import load_llm

            print(f"Loading model '{self.model_name}'...")
            self.model, self.tokenizer = load_llm(self.model_name)
        return self.model, self.tokenizer

    def _handle_search(self, query_text: str) -> None:
        if not query_text:
            print("Usage: /search <query>")
            return
        config.K_VALUE = self.k
        bm = self._ensure_index()
        result = bm.get_top_k_chunks(UnansweredQuestion(question=query_text))
        print(format_search_results(result, self.k, as_json=False))

    def _handle_answer(self, question: str) -> None:
        from src.responses.responder import generate_answer

        config.K_VALUE = self.k
        bm = self._ensure_index()
        result = bm.get_top_k_chunks(UnansweredQuestion(question=question))
        contexts = [
            (source.file_path,
             read_source_text(source.file_path,
                              source.first_character_index,
                              source.last_character_index))
            for source in result.retrieved_sources
        ]
        model, tokenizer = self._ensure_model()
        answer_text = generate_answer(contexts, question, model, tokenizer)
        print(f"\n{answer_text}\n")

    def _handle_command(self, line: str) -> bool:
        parts = line.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/quit", "/exit"):
            return False
        if cmd == "/help":
            print(HELP_TEXT)
        elif cmd == "/search":
            self._handle_search(arg)
        elif cmd == "/k":
            if not arg:
                print(f"Current k = {self.k}")
            else:
                try:
                    new_k = int(arg)
                    if new_k < 1:
                        raise ValueError
                    self.k = new_k
                    print(f"Set k = {self.k}")
                except ValueError:
                    print("Invalid k value. Provide a positive integer.")
        elif cmd == "/model":
            if not arg:
                print(f"Current model = {self.model_name}")
            else:
                self.model_name = arg
                self.model = None
                self.tokenizer = None
                print(f"Set model = {self.model_name}")
        elif cmd == "/reindex":
            self.bm = create_bm25_index(config.DATABASE_PATH)
            print(f"Index rebuilt under {config.BM25_OUTPUT_PATH}")
        else:
            print(f"Unknown command: {cmd}. Type /help for options.")
        return True

    def run(self) -> None:
        """Starts the interactive prompt loop."""
        print("Simple-RAG interactive mode. Type /help for commands, "
              "/quit to exit.")
        self._ensure_index()

        while True:
            try:
                line = input("rag> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not line:
                continue

            try:
                if line.startswith("/"):
                    if not self._handle_command(line):
                        break
                else:
                    self._handle_answer(line)
            except Exception as e:
                print(f"Error: {e}")
