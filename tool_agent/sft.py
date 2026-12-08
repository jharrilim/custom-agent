"""Supervised fine-tuning with LoRA: teach the base model the tool-use conversation format.

Loss is computed only on the assistant's tokens. The model learns to *write* assistant
turns (tool calls and final answers), not to predict the system prompt, user messages
or tool outputs.

    uv run tool_agent/sft.py                                  # train on data/sft.jsonl
    uv run tool_agent/sft.py --data data/rft.jsonl --init out/sft --out out/rft   # (used by rft.py)
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from common import IM_END, IM_START, OUT_DIR, ROOT, load_model


def tokenize_conversation(tok, turns: list[list[str]]) -> tuple[list[int], list[int]]:
    """Return (input_ids, labels) with labels = -100 everywhere except assistant replies."""
    ids, labels = [], []
    for role, content in turns:
        header = tok(f"{IM_START}{role}\n", add_special_tokens=False)["input_ids"]
        body = tok(f"{content}{IM_END}\n", add_special_tokens=False)["input_ids"]
        ids += header + body
        labels += [-100] * len(header)
        # Train on the reply including <|im_end|> (so it learns to stop), not the trailing "\n".
        labels += body[:-1] + [-100] if role == "assistant" else [-100] * len(body)
    return ids, labels


def batches(examples, batch_size: int, pad_id: int, rng: random.Random):
    order = list(range(len(examples)))
    rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        chunk = [examples[j] for j in order[i : i + batch_size]]
        width = max(len(ids) for ids, _ in chunk)
        input_ids = torch.full((len(chunk), width), pad_id)
        labels = torch.full((len(chunk), width), -100)
        attention = torch.zeros((len(chunk), width), dtype=torch.long)
        for row, (ids, lab) in enumerate(chunk):
            input_ids[row, : len(ids)] = torch.tensor(ids)
            labels[row, : len(lab)] = torch.tensor(lab)
            attention[row, : len(ids)] = 1
        yield input_ids, labels, attention


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sft.jsonl")
    ap.add_argument("--out", default="out/sft")
    ap.add_argument("--init", default=None, help="continue training an existing adapter")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    if args.init:
        tok, model = load_model(ROOT / args.init, train=True)
    else:
        from peft import LoraConfig, get_peft_model

        tok, model = load_model(train=True)
        # LoRA: freeze the 0.8B base weights and train small low-rank adapters on every linear layer.
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear"))
    model.print_trainable_parameters()

    rows = [json.loads(line) for line in (ROOT / args.data).read_text(encoding="utf-8").splitlines()]
    examples = [tokenize_conversation(tok, r["turns"]) for r in rows]
    total_steps = args.epochs * math.ceil(len(examples) / args.batch_size)
    print(f"{len(examples)} examples, {total_steps} steps")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    warmup = max(1, total_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))
    )

    # The fp16 forward pass can produce gradients too small for fp16; the scaler multiplies
    # the loss up before backward and divides the gradients back down before the update.
    scaler = torch.amp.GradScaler("cuda")

    model.train()
    step, start, running = 0, time.time(), None
    for _ in range(args.epochs):
        for input_ids, labels, attention in batches(examples, args.batch_size, tok.pad_token_id, rng):
            loss = model(
                input_ids=input_ids.cuda(), attention_mask=attention.cuda(), labels=labels.cuda()
            ).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            running = loss.item() if running is None else 0.9 * running + 0.1 * loss.item()
            if step % 10 == 0 or step == total_steps:
                print(f"step {step}/{total_steps}  loss {running:.4f}  {time.time() - start:.0f}s", flush=True)

    out = ROOT / args.out
    model.save_pretrained(out)
    print(f"saved adapter to {out}")


if __name__ == "__main__":
    main()
