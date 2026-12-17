# Simple RAG

A RAG pipeline over the vLLM codebase using a custom NumPy/SciPy sparse BM25 indexer, AST-aware Python chunking, and local `Qwen/Qwen3-0.6B` inference for answer generation. Achieves **0.80 Recall@5** on docs and **0.69 Recall@5** on code.

## Quickstart

**Prerequisites:** Python 3.12 and `uv`.

```bash
make install
make download-data
uv run python -m src index
make run
```

`make run` launches an interactive prompt where the index and model stay loaded across questions. You can also run one-off commands like `uv run python -m src answer "What is prefix caching in vLLM?"`.

Run `make clean` to remove the downloaded vLLM archive/directory, generated indices, caches, and virtual environment.

---

## Introduction
Picture this: you are a Large Language Model whose task is to serve as a McDonald's customer support agent, and one day a client asks you what allergens are in a Double Cheese Bacon Deluxe. Your training data mentioned nothing about this though, so you try looking through the McDonald's database. You burn through the daily token budget, parsing hundreds of thousands of lines of employee manuals, legal documents, and other irrelevant garbage until eventually, you stumble across an outdated menu from 2013 that mentions the ingredients for the Double Cheeseburger Deluxe, which is not sold anymore. Close enough. After 10 minutes of loading, you tell the client that the allergens are wheat, milk, eggs, and sesame... Alas, the Double Cheese Bacon Deluxe also contains soy, and the client in question happened to have a severe soy allergy. An ambulance is called, but they couldn't make it in time. The client unfortunately passes away, but worse than that, McDonald's now has to shell out $1,000,000 of settlement money to their family to avoid being sued, all because of your mistake.

If only this tragedy could have been avoided... If only there were some way to make sure the AI generates fast and accurate answers to customer queries, but without having to spend time and money training it on the company's database.

... Ladies and gentlemen, allow me to introduce you to RAG.



## Description
RAG, or Retrieval Augmented Generation, does exactly what the name implies: it improves a Language Model's ability to generate coherent answers to questions about a given database by searching through its content and finding the documents most relevant to the question at hand. This way, the model only has to look through five to ten documents, as opposed to thousands.

Sounds simple enough, but there are two important caveats: the algorithm must be able to find the relevant documents quickly, while also maintaining a certain level of accuracy. In order to make sure both of these conditions are met, we need to use something called a Retrieval Algorithm, (which is where the 'R' in RAG comes from).

Once we have our sources, we get the model to generate its response based uniquely on their content. Not only does this drastically improve the accuracy of the model's responses, but it also speeds up the generation process.

This project implements a complete RAG pipeline over the [vLLM](https://github.com/vllm-project/vllm) codebase, using BM25 retrieval and the `Qwen/Qwen3-0.6B` language model for answer generation.



## Project Overview
To make sure the model can answer questions about both the code and the documentation for vLLM, we'll be dealing with both python files and markdown files in this RAG implementation. In this section, we'll go over the specifics of each step in the RAG pipeline.

### System Architecture
The pipeline is composed of four main stages that run in sequence:
1. **Ingestion & chunking:** Splits files into chunks and stores them on disk.
2. **Indexing:** Builds a BM25 index over all chunks and saves it to the specified file.
3. **Retrieval:** Given a query, scores all chunks by relevance using BM25 and returns the top-k highest scorers.
4. **Answer Generation:** Injects retrieved chunks into a language model and generates a structured answer.

The entry point to the program is a CLI implemented using `argparse`. Running it with no subcommand starts an interactive REPL (`repl`), and it also supports the following subcommands: `index`, `search`, `search-dataset`, `answer`, `answer-dataset`, and `evaluate`. Pydantic models are used to enforce type safety and JSON schema consistency throughout the pipeline.


### Chunking Strategy
The ingestion step applies different chunking strategies depending on the file type, since Python source code and Markdown documentation have very different structure.
 
**Python files** are chunked at logical boundaries: function and class definitions are kept intact wherever possible, using the AST library to detect `def` and `class` nodes.
 
**Markdown and text files** are split based on the highest level header in the given file.

If any chunk exceeds the `--max-chunk-size` limit (default: 2000 characters), Markdown chunks are first recursively split on lower-level subheadings (`##`, `###`, etc.) when present; oversized Python chunks (and Markdown sections with no further subheadings) are split using a fixed sliding window of `--max-chunk-size` characters with a 400-character overlap (`OVERLAP = 400`).
 
Chunks store their `file_path`, `first_character_index`, and `last_character_index` so that any retrieved chunk can be traced back to an exact location in the source file.


### Retrieval Method
Retrieval is implemented using **BM25**, the 25th iteration of the Okapi Best Matching algorithm. BM25 works similarly to the TF-IDF (Term Frequency - Inverse Document Frequency) algorithm. Essentially, a query term is ranked highly when it appears often in a specific document, but rarely across the entire corpus. When a query is given, the algorithm scores each term based on importance, then finds the most relevant documents to said query by looking for the important words.

TF-IDF stops here, but BM25 adds two additional factors: document length, and term frequency saturation. Put simply, a term appearing 5 times in a short document is more notable than a term appearing the same number of times in a very long document, and a term appearing 100 times in a document is not proportionally 100 times more relevant than appearing once (diminishing returns). These improvements are controlled by two tunable parameters: `b` for document length normalization and `k1` for term saturation.

The index is built using a custom bm25 implementation instead of the `bm25s` library, and is saved to disk under `data/processed/bm25_index/` after the initial build so subsequent runs load it directly without re-indexing. At query time, the question is tokenized using the same pipeline as during indexing (lowercasing, punctuation removal), and BM25 scores are computed for all chunks. The top-k chunks by score are returned as `MinimalSource` objects.

The BM25 formula applied to each document at query time is:

$$\text{BM25}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{(k1 + 1) \cdot \text{TF}(q_i, D)}{k1 \cdot (1 - b + b \cdot \frac{|D|}{\text{avgdl}}) + \text{TF}(q_i, D)}$$

Where:
- $q_i$ is the i-th term in the query
- $\text{IDF}(q_i)$ is the inverse document frequency of query term $q_i$
- $\text{TF}(q_i, D)$ is the term frequency of $q_i$ in document $D$
- $|D|$ is the length of document $D$
- $\text{avgdl}$ is the average document length in the corpus
- $k1$ is set to 2.8 (controls term frequency saturation)
- $b$ is set to 0.60 (controls document length normalization)


### Performance Analysis

#### Output accuracy
The system was evaluated using **recall@k**, which uses predetermined answers to check whether or not the chunks retrieved by the program are actually correct. A source is considered "found" if the retrieved chunk overlaps by at least 5% with the correct source location.
 
| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---------|----------|----------|----------|-----------|
| Docs    |  0.54    |  0.74    |  0.80    |  0.85     |
| Code    |  0.39    |  0.59    |  0.69    |  0.74     |
 
The system meets the minimum required thresholds (80% recall@5 on docs, 50% on code) and exceeds them on the code dataset.

**Performance benchmarks:**
- Indexing time: ~8.6 seconds for the full vLLM repository
- Warm retrieval throughput: ~109 queries/sec (<1 second for 100 queries)

#### Storage Efficiency
Initially, the term-frequency matrix was built as a dense matrix using numpy, which resulted in a `906MB` file. This is caused by the fact that most chunks only contain a handful of tokens from the dictionary, but still counts occurrences for every single token. Essentially, 99% of the matrix was filled with useless information.

After coming back to this project later, I decided to rework the indexer and use a sparse matrix instead using the `csc_matrix` from `scipy.sparse`. The resulting index was only `2.01MB`, which is 450x smaller than the original, without compromising on performance.


### Design Decisions
Before starting the project, I was convinced by a friend to implement the BM25 algorithm from scratch, instead of using the existing library that does all the complicated stuff automatically. This turned out to be a very interesting learning experience, and the final result is more than satisfactory, achieving solid recall@k metrics despite having a faster load time than the existing `bm25s` library.

My plan of action had 4 steps that I implemented in order: Chunking, BM25, answer generation, and the CLI. By separating the work this way, the project became much more manageable than it initially seemed.

A config file with a few global variables is used to set default values for the BM25 constants and different file paths


### Challenges Faced
Out of all the different problems I faced during this project, coding the BM25 algorithm from scratch stands out as the most difficult. If you read the formula from the [Retrieval Method](#retrieval-method) section, you can probably understand why. It was quite difficult to understand the formula, which required many different independent calculations to be done before finally putting them all together into a few abominable lines of code.

Another difficulty was actually putting the whole thing together at the end with the CLI. A few things had to be changed, which involved going through all the work I had done since the beginning.

Finally, implementing the language model using `torch` and `transformers` and figuring out how to use the libraries and implement things like stopping criteria was quite a challenge.


### Example Usage

#### First, build the BM25 index over the vLLM codebase

```bash
$ uv run python -m src index
```

Output:
```
Building bm25 index: 100%|███████| 7/7 [00:08<00:00,  1.22s/step, saving index to disk]
Preparing index: 100%|█████████████████████████████████| 1/1 [00:08<00:00,  8.57s/step]
Indices saved under data/processed/
```


#### Retrieve the top k most relevant chunks for a query

```bash
$ uv run python -m src search "What activation formats does the fused batched MoE layer return in vLLM?" --k 1 --json
```

Output:
```
Loading bm25 index: 100%|██████| 6/6 [00:00<00:00, 103.60step/s, loading markdown chunks]
Searching question: 100%|████████████████████████████████| 2/2 [00:00<00:00,  8.18step/s]
{
    "question_id": "d4f54146-c72b-44c4-a17e-ed76b5dd8f46",
    "question_str": "What activation formats does the fused batched MoE layer return in vLLM?",
    "retrieved_sources": [
        {
            "file_path": "data/raw/vllm-0.10.1/docs/design/fused_moe_modular_kernel.md",
            "first_character_index": 10666,
            "last_character_index": 11633
        }
    ],
    "k": 1
}
```
*(Omit `--json` for human-readable output with snippet previews.)*


#### Ask a question and get an LLM-generated answer with sources

```bash
$ uv run python -m src answer "What activation formats does the fused batched MoE layer return in vLLM?"
```

Output:
```
Loading bm25 index: 100%|███████| 6/6 [00:00<00:00, 38.97step/s, loading markdown chunks]
Loading weights: 100%|████████████████████████████████| 311/311 [00:01<00:00, 180.07it/s]
Answering question: 100%|████████████████████████████████| 4/4 [00:48<00:00, 12.01s/step]
The activation formats returned by the fused batched MoE layer in vLLM are **BatchedExperts** and **Standard**. This is determined by the implementation and the use of the `use_batched_format` parameter.

Sources:
- data/raw/vllm-0.10.1/docs/design/fused_moe_modular_kernel.md
```

#### Batch Processing a Dataset

Process all questions from a dataset and save results:
```bash
$ uv run python -m src search-dataset --dataset-path data/datasets/UnansweredQuestions/dataset_docs_public.json --save-directory data/output/search_results
```

Output:
```
Loading bm25 index: 100%|█████| 6/6 [00:00<00:00, 35.87step/s, loading markdown chunks]
Searching dataset: 100%|██████████████████████| 100/100 [00:00<00:00, 109.24question/s]
Saved student_search_results to data/output/search_results/dataset_docs_public.json
```

Then generate answers for all questions:
```bash
$ uv run python -m src answer-dataset data/output/search_results/dataset_docs_public.json --save-directory data/output/search_results_and_answer/
```

Output:
```
Loaded 100 questions from data/output/search_results/dataset_docs_public.json
Answering dataset: 100%|█████████████████████████| 100/100 [52:54<00:00,  31.79s/question]
Saved student_search_results_and_answer to data/output/search_results_and_answer/dataset_docs_public.json
```



## Instructions

### Setup & Dataset

Install dependencies and download the vLLM `v0.10.1` codebase into `data/raw/vllm-0.10.1`:
```bash
make install
make download-data
```

To remove the downloaded vLLM source, generated indices, caches, and virtual environment:
```bash
make clean
```

### Running the Project

Start an interactive Q&A session (supports `/search`, `/k`, `/model`, `/reindex`, `/help`, `/quit`):
```bash
make run
```

Build or rebuild the index:
```bash
uv run python -m src index --max-chunk-size 2000
```

To force a rebuild of the index:
```bash
uv run python -m src index --max-chunk-size 2000 --force-rebuild
```

Answer a single question:
```bash
uv run python -m src answer "How to configure OpenAI server?" --k 5
```

Search a dataset:
```bash
uv run python -m src search-dataset --dataset-path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 5 --save-directory data/output/search_results
```

Answer a dataset from saved search results:
```bash
uv run python -m src answer-dataset data/output/search_results/dataset_docs_public.json --save-directory data/output/answer_results
```

Run tests and linting (`pytest`, `flake8`, `mypy --strict`):
```bash
make test
make lint
```

## Resources

[BM25 Wiki page](https://en.wikipedia.org/wiki/Okapi_BM25)

[Medium article on the BM25 Algorithm](https://medium.com/@vineetdorikar06/deep-dive-into-bm25-a-traditional-search-algorithm-d64e8d914b7b)

[SciPy Sparse Matrices documentation](https://docs.scipy.org/doc/scipy/reference/sparse.html)

### AI
Throughout this project, AI was used to get personalized explanations to questions about the subject, proper chunking strategies, the bm25 algorithm, and sparse matrices. It also played a large role in the language model implementation for answer generation, as well as for writing unit tests and improving the CLI.
