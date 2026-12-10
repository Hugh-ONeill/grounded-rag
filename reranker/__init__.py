"""A cross-encoder tuned on this corpus: write questions, mine negatives, fit.

Three steps, each a command (see the README's "Tuned reranker" section):

    python -m reranker.gen_questions     # the narrator model writes a question per passage
    python -m reranker.mine_negatives    # hard negatives from the live retrieval pool
    python -m reranker.fit               # fine-tune MiniLM; needs datasets and accelerate

Everything is written under ~/.cache/grounded-rag/reranker/. Nothing here runs at
question time; the result is switched on with RERANK_ORDER_MODEL.
"""
from pathlib import Path

HOME = Path("~/.cache/grounded-rag/reranker").expanduser()
QUESTIONS = HOME / "questions.jsonl"
TRIPLES = HOME / "triples.jsonl"
