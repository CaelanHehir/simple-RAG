MAX_CHUNK_SIZE = 2000
OVERLAP = 400

MODEL_NAME = "Qwen/Qwen3-0.6B"

OUTPUT_PATH = "data/output"
RESULTS_PATH = OUTPUT_PATH + "/search_results"
ANSWER_PATH = OUTPUT_PATH + "/search_results_and_answer"

K_VALUE = 5

TF_K1 = 2.8
LN_B = 0.60

DATABASE_PATH = "data/raw/vllm-0.10.1"

BM25_OUTPUT_PATH = "data/processed/"

BM25_INDEX_PATH = BM25_OUTPUT_PATH + "/bm25_index"

CHUNKS_PATH = BM25_OUTPUT_PATH + "/chunks"

PY_CHUNK_DATA = CHUNKS_PATH + "/py_chunks.json"
MD_CHUNK_DATA = CHUNKS_PATH + "/md_chunks.json"

CODE_Q_PATH = "data/datasets/UnansweredQuestions/dataset_code_public.json"
DOCS_Q_PATH = "data/datasets/UnansweredQuestions/dataset_docs_public.json"
