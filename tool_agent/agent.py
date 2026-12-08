"""The harness: a loop that lets the model call the calculator tool.

    uv run tool_agent/agent.py                         # chat with the fine-tuned agent
    uv run tool_agent/agent.py --adapter none          # same harness, untrained base model
    uv run tool_agent/agent.py "What is 4837 * 293?"   # one question
"""

import argparse

from common import (
    IM_START,
    OUT_DIR,
    SYSTEM_PROMPT,
    calculator,
    generate,
    load_model,
    parse_tool_call,
    tool_response_text,
    turn,
)


def run_agent(
    model, tok, question: str, max_steps: int = 4, temperature: float = 0.0, verbose: bool = False
) -> dict:
    """Run one question through the tool loop.

    Returns the final answer (None if it ran out of steps), the conversation as
    [role, content] turns, and how many tool calls were made.
    """
    turns = [["system", SYSTEM_PROMPT], ["user", question]]
    tool_calls = 0
    for _ in range(max_steps):
        prompt = "".join(turn(r, c) for r, c in turns) + f"{IM_START}assistant\n"
        reply = generate(model, tok, prompt, temperature=temperature).strip()
        turns.append(["assistant", reply])
        if verbose:
            print(f"\n[assistant]\n{reply}")

        expression = parse_tool_call(reply)
        if expression is None:  # no tool call: this is the final answer
            return {"answer": reply, "turns": turns, "tool_calls": tool_calls}

        tool_calls += 1
        result = calculator(expression)
        turns.append(["user", tool_response_text(result)])
        if verbose:
            print(f"\n[tool] calculator({expression!r}) -> {result}")

    return {"answer": None, "turns": turns, "tool_calls": tool_calls}  # ran out of steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--adapter", default=str(OUT_DIR / "sft"), help='LoRA adapter dir, or "none" for the base model')
    args = ap.parse_args()

    tok, model = load_model(None if args.adapter == "none" else args.adapter)

    questions = [args.question] if args.question else iter(lambda: input("\n>>> "), "")
    try:
        for q in questions:
            result = run_agent(model, tok, q, verbose=True)
            if result["answer"] is None:
                print("\n[gave up: too many steps]")
    except (KeyboardInterrupt, EOFError):
        print()


if __name__ == "__main__":
    main()
