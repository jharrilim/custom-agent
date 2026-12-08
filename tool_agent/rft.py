"""Rejection-sampling fine-tuning: the simplest form of RL from outcomes.

1. The SFT agent attempts new hard problems several times each, with sampling on.
2. A checker keeps only attempts whose final answer is correct (the "reward").
3. The agent is fine-tuned on its own successful attempts.

No human labels are involved. The model improves on problem types it had never seen,
using only its own correct attempts as training data.

    uv run tool_agent/rft.py
"""

import argparse
import json
import random
import subprocess
import sys

import torch

from agent import run_agent
from common import DATA_DIR, OUT_DIR, ROOT, extract_final_number, load_model, make_hard_problem

TRAIN_SEED = 777  # not the eval seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=int, default=100)
    ap.add_argument("--samples", type=int, default=4, help="attempts per problem")
    ap.add_argument("--temperature", type=float, default=0.8)
    args = ap.parse_args()

    tok, model = load_model(OUT_DIR / "sft")
    rng = random.Random(TRAIN_SEED)
    kept, solved = [], 0
    for i in range(args.problems):
        p = make_hard_problem(rng)
        wins = []
        for _ in range(args.samples):
            r = run_agent(model, tok, p["question"], temperature=args.temperature)
            if r["answer"] is not None and extract_final_number(r["answer"]) == p["answer"]:
                wins.append(r["turns"])
        solved += bool(wins)
        # Keep up to two distinct successful trajectories per problem.
        unique = {json.dumps(t): t for t in wins}
        kept += list(unique.values())[:2]
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{args.problems} problems, solved {solved}, kept {len(kept)} trajectories", flush=True)

    del model
    torch.cuda.empty_cache()

    path = DATA_DIR / "rft.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for turns in kept:
            f.write(json.dumps({"turns": turns}) + "\n")
    print(f"solved {solved}/{args.problems} at least once; wrote {len(kept)} trajectories to {path}")

    # Continue training the SFT adapter on the model's own successes, at a lower learning rate.
    subprocess.run(
        [sys.executable, str(ROOT / "sft.py"), "--data", "data/rft.jsonl", "--init", "out/sft", "--out", "out/rft",
         "--lr", "5e-5", "--epochs", "2", "--batch-size", "4"],
        check=True,
    )


if __name__ == "__main__":
    main()
