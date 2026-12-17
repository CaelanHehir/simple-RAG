import argparse
import sys

import src.design.config as config
from src.cli import CLI
from src.repl import RAGRepl


def build_parser() -> argparse.ArgumentParser:
    """Builds the argument parser for the RAG CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description=(
            "Simple-RAG CLI. Run with no subcommand to start interactive mode."
        ),
    )
    parser.add_argument(
        "--k",
        type=int,
        default=config.K_VALUE,
        help="Default number of chunks to retrieve in interactive mode.",
    )
    parser.add_argument(
        "--model-name",
        default=config.MODEL_NAME,
        help="Default LLM model name in interactive mode.",
    )

    subparsers = parser.add_subparsers(dest="command")

    repl_parser = subparsers.add_parser(
        "repl", help="Start an interactive Q&A session."
    )
    repl_parser.add_argument("--k", type=int, default=config.K_VALUE)
    repl_parser.add_argument("--model-name", default=config.MODEL_NAME)

    index_parser = subparsers.add_parser(
        "index", help="Build or load the BM25 index."
    )
    index_parser.add_argument(
        "--max-chunk-size",
        type=int,
        default=config.MAX_CHUNK_SIZE,
        help="Maximum allowed size for chunks.",
    )
    index_parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Rebuild the index even if it already exists.",
    )

    search_parser = subparsers.add_parser(
        "search", help="Search the BM25 index for relevant chunks."
    )
    search_parser.add_argument("question", help="Question about the codebase.")
    search_parser.add_argument("--k", type=int, default=config.K_VALUE)
    search_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Output results as raw JSON.",
    )

    search_ds_parser = subparsers.add_parser(
        "search-dataset",
        aliases=["search_dataset"],
        help="Run search over a dataset of questions.",
    )
    search_ds_parser.add_argument(
        "--dataset-path",
        default=config.DOCS_Q_PATH,
        help="Path to the questions JSON file.",
    )
    search_ds_parser.add_argument("--k", type=int, default=config.K_VALUE)
    search_ds_parser.add_argument(
        "--save-directory",
        default=config.RESULTS_PATH,
        help="Directory to save search results.",
    )

    answer_parser = subparsers.add_parser(
        "answer", help="Generate an answer to a single question."
    )
    answer_parser.add_argument("question", help="Question about the codebase.")
    answer_parser.add_argument("--k", type=int, default=config.K_VALUE)
    answer_parser.add_argument("--model-name", default=config.MODEL_NAME)

    answer_ds_parser = subparsers.add_parser(
        "answer-dataset",
        aliases=["answer_dataset"],
        help="Generate answers for all questions in a search results file.",
    )
    answer_ds_parser.add_argument(
        "student_search_results_path",
        help="Path to the search results JSON file.",
    )
    answer_ds_parser.add_argument(
        "--save-directory",
        default=config.ANSWER_PATH,
        help="Directory to save answers.",
    )
    answer_ds_parser.add_argument("--model-name", default=config.MODEL_NAME)

    eval_parser = subparsers.add_parser(
        "evaluate", help="Evaluate retrieval results using recall@k."
    )
    eval_parser.add_argument(
        "student_answer_path",
        help="Path to the student's search results file.",
    )
    eval_parser.add_argument(
        "dataset_path",
        help="Path to the reference answers file.",
    )
    eval_parser.add_argument("--k", type=int, default=config.K_VALUE)

    return parser


def main() -> None:
    """Entry point for the RAG system CLI application."""
    parser = build_parser()
    args = parser.parse_args()
    cli = CLI()

    try:
        if args.command in (None, "repl"):
            RAGRepl(k=args.k, model_name=args.model_name).run()
        elif args.command == "index":
            cli.index(
                max_chunk_size=args.max_chunk_size,
                force_rebuild=args.force_rebuild,
            )
        elif args.command == "search":
            cli.search(question=args.question, k=args.k, as_json=args.as_json)
        elif args.command in ("search-dataset", "search_dataset"):
            cli.search_dataset(
                dataset_path=args.dataset_path,
                k=args.k,
                save_directory=args.save_directory,
            )
        elif args.command == "answer":
            answer_text = cli.answer(
                question=args.question,
                k=args.k,
                model_name=args.model_name,
            )
            print(answer_text)
        elif args.command in ("answer-dataset", "answer_dataset"):
            cli.answer_dataset(
                student_search_results_path=args.student_search_results_path,
                save_directory=args.save_directory,
                model_name=args.model_name,
            )
        elif args.command == "evaluate":
            cli.evaluate(
                student_answer_path=args.student_answer_path,
                dataset_path=args.dataset_path,
                k=args.k,
            )
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        print(f"An unexpected error has occurred: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
