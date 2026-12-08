# custom-agent

A small playground for learning how AI chat assistants and agents are made, starting
from a **base model**.

A base model is an AI language model before it has been taught to chat. It doesn't
answer questions; it just continues whatever text you give it, like a very
well-read autocomplete. Assistants like ChatGPT or Claude start out this way and
are then trained further.

This repo has two parts:

## 1. Talk to a base model: `complete.py`

Type some text and watch the model continue it. Uses
[Qwen3.5-4B-Base](https://huggingface.co/Qwen/Qwen3.5-4B-Base).

```powershell
uv run complete.py                          # interactive: type text, the model keeps writing
uv run complete.py "Once upon a time"       # continue one piece of text
```

In interactive mode everything you type is added to one growing document, and the
model continues it. Commands: `/clear` starts over, `/show` prints the text so far,
`/undo` removes the last turn, and an empty line asks the model to keep writing.

## 2. Turn a base model into an agent: `tool_agent/`

A step-by-step mini version of how companies turn a base model into an agent that
can use tools. Here the tool is a calculator:

1. **Make practice examples** of conversations where the assistant uses the calculator.
2. **Train** a small base model on those examples, so it learns when and how to call the tool.
3. **Run it in a loop** (the "harness"): when the model asks for the calculator,
   the program runs it and passes the answer back.
4. **Let it practice**: it attempts new problems, keeps the attempts it got right,
   and trains on those.
5. **Measure** how much each step helped.

The result: the untrained model got 35% of multi-digit math problems right, and the
trained agent gets 100%. See [tool_agent/README.md](tool_agent/README.md) for how to
run it and the full results.

## Setup

You need [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (built and tested on an
RTX 2070 Super with 8 GB of VRAM).

```powershell
uv sync
```

The models download automatically the first time you run a script (about 9 GB for
the 4B model and 2 GB for the 0.8B one).
