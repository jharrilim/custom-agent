"""Compare: base model (plain prompt) vs base model in the harness vs trained agents.

Two problem sets, both generated with a seed the training data never uses:
  standard  same kinds of problems as the SFT data
  hard      multi-step word problems in unseen phrasings (see make_hard_problem)

    uv run tool_agent/eval.py                                   # every setup that's available
    uv run tool_agent/eval.py --setups base_agent sft_agent --n 50 --hard-n 50
"""

import argparse
import random
import time

import torch

from agent import run_agent
from common import OUT_DIR, extract_final_number, generate, load_model, make_hard_problem, make_problem

EVAL_SEED = 12345  # training uses other seeds

ADAPTERS = {"base_plain": None, "base_agent": None, "sft_agent": OUT_DIR / "sft", "rft_agent": OUT_DIR / "rft"}


def plain_prompt(question: str) -> str:
    # A document format a base model knows: Q/A pairs, with two worked examples.
    return (
        "Question: What is 12 * 11?\nAnswer: 132\n\n"
        "Question: What is 250 + 375?\nAnswer: 625\n\n"
        f"Question: {question}\nAnswer:"
    )


def score(setup: str, model, tok, problems: list[dict], show: int = 2) -> dict:
    correct = called = 0
    start = time.time()
    for i, p in enumerate(problems):
        if setup == "base_plain":
            out = generate(model, tok, plain_prompt(p["question"]), max_new_tokens=16).split("\n")[0]
            used_tool = False
        else:
            r = run_agent(model, tok, p["question"])
            out, used_tool = r["answer"] or "", r["tool_calls"] > 0
        ok = extract_final_number(out) == p["answer"]
        correct += ok
        called += used_tool
        if i < show:
            print(f"  Q: {p['question']}\n     expected {p['answer']} | got {out.strip()[:90]!r} {'OK' if ok else 'X'}")
    return {"accuracy": correct / len(problems), "tool_use": called / len(problems), "secs": time.time() - start}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="standard problems")
    ap.add_argument("--hard-n", type=int, default=50, help="hard problems")
    ap.add_argument("--setups", nargs="+", default=list(ADAPTERS))
    args = ap.parse_args()

    rng = random.Random(EVAL_SEED)
    sets = {
        "standard": [make_problem(rng) for _ in range(args.n)],
        "hard": [make_hard_problem(rng) for _ in range(args.hard_n)],
    }

    results = {}
    for setup in args.setups:
        adapter = ADAPTERS[setup]
        if adapter is not None and not adapter.exists():
            print(f"\nskipping {setup}: {adapter} not found (train it first)")
            continue
        tok, model = load_model(adapter)
        for set_name, problems in sets.items():
            if not problems:
                continue
            print(f"\n== {setup} / {set_name} ==")
            results[(setup, set_name)] = r = score(setup, model, tok, problems)
            print(f"  accuracy {r['accuracy']:.0%}, used tool {r['tool_use']:.0%}, {r['secs']:.0f}s")
        del model
        torch.cuda.empty_cache()

    print(f"\n{'setup':<12} {'set':<9} {'accuracy':>9} {'tool use':>9}")
    for (setup, set_name), r in results.items():
        print(f"{setup:<12} {set_name:<9} {r['accuracy']:>9.0%} {r['tool_use']:>9.0%}")


if __name__ == "__main__":
    main()
