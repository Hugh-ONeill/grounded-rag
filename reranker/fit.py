"""Step 3: fine-tune the MiniLM cross-encoder on the mined triples.

Binary cross-entropy over (question, passage) pairs: the question's own passage is 1,
its mined negatives 0, with the positives weighted up by the number of negatives each
has. One question in twenty is held out and scored as a reranking task before and after
(2026-12-09: MRR 0.922 to 0.980 over 285 held-out questions, 16 minutes on one GPU).

Needs `datasets` and `accelerate`, which the API does not (pip install -e './api[rerank]').
On a machine with more than one GPU visible to torch, run it with one
(CUDA_VISIBLE_DEVICES=0): the trainer otherwise wraps the model for all of them and the
loss cannot find its device.

To use the result: RERANK_ORDER_MODEL=<out>/model and RERANK_ORDER_DTYPE=float16 in
.env. It then orders the final passages; the stock model keeps scoring the refusal gate
(api/retrieve.py). Re-run eval.gate_fit after switching, since the gate reads the stock
score of whatever the ordering model puts first.

Run:  python -m reranker.fit [--triples FILE] [--out DIR] [--epochs N]
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
from datasets import Dataset  # pyright: ignore[reportMissingImports]  (the rerank extra)
from sentence_transformers.cross_encoder import (CrossEncoder, CrossEncoderTrainer,
                                                 CrossEncoderTrainingArguments)
from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reranker import HOME, TRIPLES  # noqa: E402

BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune the cross-encoder on mined triples.")
    ap.add_argument("--triples", type=Path, default=TRIPLES)
    ap.add_argument("--out", type=Path, default=HOME / "minilm-poke")
    ap.add_argument("--epochs", type=float, default=2)
    args = ap.parse_args()

    rows = [json.loads(line) for line in args.triples.read_text().splitlines()]
    rows = [r for r in rows if r["negatives"]]
    random.Random(0).shuffle(rows)
    held = max(50, len(rows) // 20)
    dev, fit = rows[:held], rows[held:]
    pairs: dict[str, list] = {"query": [], "passage": [], "label": []}
    for r in fit:
        for text, label in [(r["positive"], 1.0), *((n, 0.0) for n in r["negatives"])]:
            pairs["query"].append(r["question"])
            pairs["passage"].append(text)
            pairs["label"].append(label)
    per_positive = (len(pairs["label"]) - len(fit)) / len(fit)
    print(f"{len(fit)} questions, {len(pairs['label'])} pairs "
          f"({per_positive:.1f} negatives each), {len(dev)} held out")

    model = CrossEncoder(BASE, num_labels=1)
    evaluator = CrossEncoderRerankingEvaluator(
        samples=[{"query": r["question"], "positive": [r["positive"]],
                  "documents": [r["positive"], *r["negatives"]]} for r in dev],
        at_k=10, name="held-out", always_rerank_positives=True)
    print("before:", {k: round(v, 4) for k, v in evaluator(model).items()})
    CrossEncoderTrainer(
        model=model,
        args=CrossEncoderTrainingArguments(
            output_dir=str(args.out / "checkpoints"), num_train_epochs=args.epochs,
            per_device_train_batch_size=64, learning_rate=2e-5, warmup_steps=0.1,
            logging_steps=100, save_strategy="no", eval_strategy="epoch", report_to="none",
            seed=0),
        train_dataset=Dataset.from_dict(pairs),
        loss=BinaryCrossEntropyLoss(model, pos_weight=torch.tensor(per_positive)),
        evaluator=evaluator,
    ).train()
    print("after:", {k: round(v, 4) for k, v in evaluator(model).items()})
    model.save_pretrained(str(args.out / "model"))
    print("saved", args.out / "model")


if __name__ == "__main__":
    main()
