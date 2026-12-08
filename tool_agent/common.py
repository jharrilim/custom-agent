"""Shared pieces: chat format, the calculator tool, problem generator, model loading.

The conversation format follows Qwen's native chat/tool convention:

    <|im_start|>system
    ...tool description...<|im_end|>
    <|im_start|>user
    What is 4837 * 293?<|im_end|>
    <|im_start|>assistant
    <tool_call>
    {"name": "calculator", "arguments": {"expression": "4837 * 293"}}
    </tool_call><|im_end|>
    <|im_start|>user
    <tool_response>
    1417241
    </tool_response><|im_end|>
    <|im_start|>assistant
    4837 * 293 = 1417241.<|im_end|>
"""

import ast
import json
import operator
import os
import random
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")  # public model; skip stale tokens
os.environ.setdefault("USE_HUB_KERNELS", "NO")  # hub fla kernels need triton (not on Windows)

import torch
import transformers

transformers.logging.set_verbosity_error()

MODEL_ID = "Qwen/Qwen3.5-0.8B-Base"
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "out"

IM_START, IM_END = "<|im_start|>", "<|im_end|>"

SYSTEM_PROMPT = """You are a helpful assistant. You can use one tool:

calculator: evaluates an arithmetic expression using + - * and parentheses.

To call it, reply with only:
<tool_call>
{"name": "calculator", "arguments": {"expression": "<expression>"}}
</tool_call>
The result will be returned inside <tool_response></tool_response>. Use the tool for any arithmetic you can't do with certainty in your head, then give the final answer."""


# ---------------------------------------------------------------- chat format

def turn(role: str, content: str) -> str:
    return f"{IM_START}{role}\n{content}{IM_END}\n"


def tool_call_text(expression: str) -> str:
    payload = json.dumps({"name": "calculator", "arguments": {"expression": expression}})
    return f"<tool_call>\n{payload}\n</tool_call>"


def tool_response_text(result: str) -> str:
    return f"<tool_response>\n{result}\n</tool_response>"


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_tool_call(text: str) -> str | None:
    """Return the expression from a calculator tool call in `text`, or None."""
    m = TOOL_CALL_RE.search(text)
    if not m:
        return None
    try:
        call = json.loads(m.group(1))
        return str(call["arguments"]["expression"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


# ---------------------------------------------------------------- the tool

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def calculator(expression: str) -> str:
    """Safely evaluate + - * expressions on integers (no eval())."""

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        raise ValueError("unsupported expression")

    try:
        return str(ev(ast.parse(expression.replace(",", ""), mode="eval")))
    except Exception as e:  # report errors back to the model, like a real tool would
        return f"Error: {e}"


# ---------------------------------------------------------------- problems

def _n(rng: random.Random, lo_digits: int, hi_digits: int) -> int:
    d = rng.randint(lo_digits, hi_digits)
    return rng.randint(10 ** (d - 1), 10**d - 1)


def make_problem(rng: random.Random, easy: bool = False) -> dict:
    """Return {"question", "expression", "answer"}. Easy ones don't need the tool."""
    if easy:
        a, b = rng.randint(1, 9), rng.randint(1, 9)
        op = rng.choice(["+", "*"])
        expr = f"{a} {op} {b}"
        q = rng.choice(["What is {e}?", "Quick one: {e}?", "What's {e}?"]).format(e=expr)
        return {"question": q, "expression": expr, "answer": int(calculator(expr))}

    kind = rng.choice(["mul", "add", "sub", "mixed", "word_mul", "word_total"])
    if kind == "mul":
        a, b = _n(rng, 2, 4), _n(rng, 2, 4)
        expr = f"{a} * {b}"
        q = rng.choice(["What is {e}?", "Compute {e}.", "Calculate {e}", "what's {e}"]).format(e=expr)
    elif kind == "add":
        a, b = _n(rng, 4, 7), _n(rng, 4, 7)
        expr = f"{a} + {b}"
        q = rng.choice(["What is {e}?", "Add {a} and {b}.", "What's the sum of {a} and {b}?"]).format(e=expr, a=a, b=b)
    elif kind == "sub":
        a, b = _n(rng, 4, 7), _n(rng, 4, 7)
        expr = f"{a} - {b}"
        q = rng.choice(["What is {e}?", "Subtract {b} from {a}.", "What is {a} minus {b}?"]).format(e=expr, a=a, b=b)
    elif kind == "mixed":
        a, b, c = _n(rng, 2, 3), _n(rng, 2, 3), _n(rng, 2, 4)
        expr = f"{a} * {b} + {c}"
        q = f"What is {expr}?"
    elif kind == "word_mul":
        a, b = _n(rng, 2, 3), _n(rng, 2, 3)
        item, box = rng.choice([("apples", "crate"), ("pens", "box"), ("chairs", "row"), ("bolts", "bag")])
        expr = f"{a} * {b}"
        q = f"There are {a} {box}s with {b} {item} in each {box}. How many {item} are there in total?"
    else:  # word_total
        a, b, c = _n(rng, 2, 3), _n(rng, 2, 3), _n(rng, 3, 4)
        expr = f"{a} * {b} + {c}"
        q = f"A shop sells {a} tickets at ${b} each and also gets ${c} in donations. How much money does it take in?"
    return {"question": q, "expression": expr, "answer": int(calculator(expr))}


def make_hard_problem(rng: random.Random) -> dict:
    """Multi-step word problems in phrasings the SFT data never shows.

    The model has to work out the right expression itself, so it can't just copy
    numbers into the tool. Used to show what the rejection-sampling step adds.
    """
    a, b, c = _n(rng, 2, 2), _n(rng, 2, 3), _n(rng, 1, 2)
    kind = rng.choice(["seats", "boxes", "wages", "budget", "garden"])
    if kind == "seats":
        c = rng.randint(1, a * b - 1)
        expr = f"{a} * {b} - {c}"
        q = f"A train has {a} cars with {b} seats each. {c} seats are empty. How many seats are taken?"
    elif kind == "boxes":
        c = rng.randint(1, a - 1)
        expr = f"({a} - {c}) * {b}"
        q = f"Maria has {a} boxes of {b} marbles. She gives away {c} of the boxes. How many marbles does she have left?"
    elif kind == "wages":
        expr = f"{a} * {b} * {c}"
        q = f"Each of {a} workers earns ${b} per day. How much are they paid in total over {c} days?"
    elif kind == "budget":
        total = _n(rng, 5, 5)
        expr = f"{total} - {a} * {b}"
        q = f"A club has a budget of ${total}. It buys {a} jackets at ${b} each. How much budget is left?"
    else:  # garden
        expr = f"{a} * {b} + {a} * {c}"
        q = f"A garden has {a} rows. Each row has {b} tulips and {c} roses. How many flowers are there?"
    return {"question": q, "expression": expr, "answer": int(calculator(expr))}


NUM_RE = re.compile(r"-?\d[\d,]*")


def extract_final_number(text: str) -> int | None:
    nums = NUM_RE.findall(text)
    if not nums:
        return None
    try:
        return int(nums[-1].replace(",", ""))
    except ValueError:
        return None


# ---------------------------------------------------------------- model

def load_model(adapter: str | Path | None = None, train: bool = False):
    """Load the base model in fp16 (Turing GPUs lack bf16) plus an optional LoRA adapter.

    For training, the frozen base stays fp16 and peft keeps the small LoRA weights in fp32.
    (A full fp32 copy doesn't fit in 8 GB alongside activations, and Windows then silently
    spills into shared system memory, which made training ~10x slower.)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16, device_map="cuda")
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=train)
        if not train:
            model = model.merge_and_unload()
    if not train:
        model.eval()
    return tok, model


@torch.inference_mode()
def generate(model, tok, prompt: str, max_new_tokens: int = 128, temperature: float = 0.0) -> str:
    """Generate until <|im_end|> (end of the assistant turn) and return the new text."""
    ids = tok(prompt, return_tensors="pt").to(model.device)
    do_sample = temperature > 0
    out = model.generate(
        **ids,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=None,
        top_k=None,
        eos_token_id=[tok.convert_tokens_to_ids(IM_END), tok.eos_token_id],
        pad_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=False).replace(IM_END, "").replace(
        tok.eos_token, ""
    )
