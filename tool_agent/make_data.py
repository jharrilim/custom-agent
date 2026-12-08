"""Generate synthetic tool-use conversations for supervised fine-tuning.

Each example is a list of (role, content) turns. Most problems need the calculator;
~15% are easy enough to answer directly, so the model learns *when* to call it.

    uv run tool_agent/make_data.py
"""

import argparse
import json
import random

from common import DATA_DIR, SYSTEM_PROMPT, make_problem, tool_call_text, tool_response_text


def conversation(p: dict, uses_tool: bool, rng: random.Random) -> list[list[str]]:
    turns = [["system", SYSTEM_PROMPT], ["user", p["question"]]]
    final = rng.choice(["{e} = {a}.", "The answer is {a}.", "{e} = {a}, so the answer is {a}."])
    final = final.format(e=p["expression"], a=p["answer"])
    if uses_tool:
        turns += [
            ["assistant", tool_call_text(p["expression"])],
            ["user", tool_response_text(str(p["answer"]))],
        ]
    turns.append(["assistant", final])
    return turns


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    DATA_DIR.mkdir(exist_ok=True)
    path = DATA_DIR / "sft.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for _ in range(args.n):
            easy = rng.random() < 0.15
            p = make_problem(rng, easy=easy)
            f.write(json.dumps({"turns": conversation(p, uses_tool=not easy, rng=rng)}) + "\n")
    print(f"wrote {args.n} conversations to {path}")


if __name__ == "__main__":
    main()
