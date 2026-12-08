"""Basic text completion with a base (non-instruct) model.

Usage:
    uv run complete.py                      # interactive session (see /help)
    uv run complete.py "The capital of France is"
    uv run complete.py --max-new-tokens 200 --temperature 0.8 "Once upon a time"
    uv run complete.py --quant none         # full fp16 (needs >8 GB VRAM; spills to CPU otherwise)

Interactive session:
    The session is one growing document. Whatever you type is appended to it,
    and the model continues the whole thing. Type "\\n" for a newline.
    Press Enter on an empty line to let the model keep going.
"""

import argparse
import os
import sys

# Public model: don't send a (possibly expired) stored HF token.
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
# The Hub's linear-attention (fla) kernels need triton, which isn't available on
# Windows by default; use transformers' pure-PyTorch fallback instead.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextStreamer,
)

MODEL_ID = "Qwen/Qwen3.5-4B-Base"

HELP = """\
Commands:
  /clear    start a new, empty session
  /show     print the whole session text so far
  /undo     remove the last turn (your input and the model's continuation)
  /help     show this help
  /quit     exit (or Ctrl+D / Ctrl+Z then Enter)
Anything else is appended to the session and continued by the model.
Enter on an empty line = continue generating. Ctrl+C while generating = stop early."""


class CapturingStreamer(TextStreamer):
    """Prints tokens as they arrive and also remembers the text it printed."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.text = ""

    def on_finalized_text(self, text: str, stream_end: bool = False):
        self.text += text
        super().on_finalized_text(text, stream_end=stream_end)


def load(model_id: str, quant: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # RTX 20-series (Turing) has no native bf16, so compute in fp16.
    dtype = torch.float16
    kwargs = dict(dtype=dtype, device_map="auto")
    if quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
        )
    elif quant == "8bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    # AutoModelForCausalLM loads only the text decoder (skips the vision tower).
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tokenizer, model


def complete(tokenizer, model, prompt: str, args, echo_prompt: bool = True) -> str:
    """Stream a continuation of `prompt` to stdout and return the new text.

    Ctrl+C stops generation early; whatever was produced so far is returned.
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    streamer = CapturingStreamer(tokenizer, skip_prompt=not echo_prompt, skip_special_tokens=True)
    do_sample = args.temperature > 0
    try:
        with torch.inference_mode():
            model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=do_sample,
                temperature=args.temperature if do_sample else None,
                top_p=args.top_p if do_sample else None,
                top_k=None,
                repetition_penalty=args.repetition_penalty,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                streamer=streamer,
            )
    except KeyboardInterrupt:
        print(" [stopped]", end="")
    print()
    text = streamer.text
    if echo_prompt and text.startswith(prompt):
        text = text[len(prompt):]
    return text


def interactive(tokenizer, model, args) -> None:
    session = ""         # the full document the model is continuing
    history: list[int] = []  # session length before each turn, for /undo
    print(HELP)
    while True:
        try:
            line = input("\n>>> ")
        except (KeyboardInterrupt, EOFError):
            print()
            return

        cmd = line.strip().lower()
        if cmd in ("/quit", "/exit"):
            return
        if cmd == "/help":
            print(HELP)
            continue
        if cmd == "/clear":
            session, history = "", []
            print("[session cleared]")
            continue
        if cmd == "/show":
            print(session if session else "[session is empty]")
            continue
        if cmd == "/undo":
            if history:
                session = session[: history.pop()]
                print("[last turn removed]")
            else:
                print("[nothing to undo]")
            continue
        if cmd.startswith("/"):
            print(f"[unknown command {line.strip()!r}; try /help]")
            continue

        text = line.replace("\\n", "\n")
        if not session and not text:
            print("[session is empty; type some text to start]")
            continue

        history.append(len(session))
        session += text
        # The user's text is already on screen; stream only the continuation.
        session += complete(tokenizer, model, session, args, echo_prompt=False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt", nargs="?", help="text to continue (omit for an interactive session)")
    p.add_argument("-i", "--interactive", action="store_true", help="interactive session (default when no prompt)")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--quant", choices=["4bit", "8bit", "none"], default="4bit")
    p.add_argument("--max-new-tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.7, help="0 = greedy")
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.05)
    p.add_argument("--seed", type=int)
    p.add_argument("-v", "--verbose", action="store_true", help="show transformers warnings")
    args = p.parse_args()

    # Model output can contain any Unicode; don't crash on consoles/pipes using cp1252.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not args.verbose:
        # Hides the repeated "falling back to reference PyTorch implementation" notes.
        transformers.logging.set_verbosity_error()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    tokenizer, model = load(args.model, args.quant)

    if args.interactive or args.prompt is None:
        interactive(tokenizer, model, args)
    else:
        complete(tokenizer, model, args.prompt, args)


if __name__ == "__main__":
    main()
