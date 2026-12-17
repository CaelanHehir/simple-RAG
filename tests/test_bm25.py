from pathlib import Path
import numpy
import pytest

import src.design.config as config
from src.design.data_models import UnansweredQuestion
from src.indexing.bm25 import (
    Best_Matcher,
    create_bm25_index,
    index_exists,
    load_bm25_index,
)


@pytest.fixture()
def sample_corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()

    (corpus_dir / "scheduler.py").write_text(
        "class TokenScheduler:\n"
        "    def schedule_batch(self, requests):\n"
        "        return requests[:8]\n"
    )
    (corpus_dir / "cache.py").write_text(
        "def allocate_kv_cache(num_blocks):\n"
        "    return [0] * num_blocks\n"
    )
    (corpus_dir / "quantization.md").write_text(
        "# Quantization Guide\n"
        "Use FP8 or AWQ quantization to reduce GPU memory usage.\n"
    )

    processed = tmp_path / "processed"
    bm25_dir = processed / "bm25_index"
    chunks_dir = processed / "chunks"

    monkeypatch.setattr(config, "BM25_OUTPUT_PATH", str(processed))
    monkeypatch.setattr(config, "BM25_INDEX_PATH", str(bm25_dir))
    monkeypatch.setattr(config, "CHUNKS_PATH", str(chunks_dir))
    monkeypatch.setattr(config, "PY_CHUNK_DATA",
                        str(chunks_dir / "py_chunks.json"))
    monkeypatch.setattr(config, "MD_CHUNK_DATA",
                        str(chunks_dir / "md_chunks.json"))
    monkeypatch.setattr(config, "K_VALUE", 2)

    return corpus_dir


def test_bm25_ranking_and_round_trip(sample_corpus: Path) -> None:
    bm = create_bm25_index(str(sample_corpus))
    assert index_exists()
    assert Path(f"{config.BM25_INDEX_PATH}/chunk_lengths.npy").exists()

    expected_lengths = numpy.sum(bm.tf_matrix, axis=1, keepdims=True)
    assert numpy.array_equal(bm.chunk_lengths, expected_lengths)

    q = UnansweredQuestion(question="how does allocate_kv_cache work?")
    res = bm.get_top_k_chunks(q)
    assert res.retrieved_sources[0].file_path.endswith("cache.py")

    reloaded = load_bm25_index()
    assert numpy.allclose(
        bm.get_score_list("quantization memory"),
        reloaded.get_score_list("quantization memory"),
    )


def test_bm25_unknown_query_and_large_k(
    sample_corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bm: Best_Matcher = create_bm25_index(str(sample_corpus))
    scores = bm.get_score_list("totallyunknownxyztoken")
    assert numpy.all(scores == 0)

    monkeypatch.setattr(config, "K_VALUE", 50)
    res = bm.get_top_k_chunks(UnansweredQuestion(question="schedule batch"))
    assert len(res.retrieved_sources) == len(bm.chunk_data)
