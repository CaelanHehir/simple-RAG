import fire  # type: ignore[import-untyped]
from src.cli import CLI


def main() -> None:
    """ Entry point for the RAG system CLI application.

    Initializes Fire CLI with the CLI class to enable command-line interface.
    """
    try:
        fire.Fire(CLI)
    except Exception as e:
        print(f"An unexpected error has occurred: {e}")


if __name__ == "__main__":
    main()
