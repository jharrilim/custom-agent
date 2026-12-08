# tool_agent: base model → tool-using agent, end to end

The smallest complete version of how a base model becomes an agent: teach
`Qwen/Qwen3.5-0.8B-Base` to use a calculator tool, run it in a harness loop, and
measure each stage. Everything runs on an 8 GB GPU.

| File | Stage | What it does |
|---|---|---|
| `common.py` | — | Chat format, the calculator tool (safe, no `eval`), problem generators, model loading |
| `make_data.py` | data | Writes synthetic tool-use conversations to `data/sft.jsonl` |
| `sft.py` | supervised fine-tuning | LoRA training, with loss on the assistant's turns only |
| `agent.py` | harness | The loop: generate → parse `<tool_call>` → run tool → feed back `<tool_response>` → repeat |
| `rft.py` | RL-lite | Rejection sampling: try hard problems, keep correct attempts, fine-tune on them |
| `eval.py` | evaluation | Scores every stage on held-out problems |

## Run it

```powershell
uv run tool_agent/make_data.py        # 1000 conversations, a few seconds
uv run tool_agent/sft.py              # ~20 min on an RTX 2070 Super
uv run tool_agent/eval.py --setups base_plain base_agent sft_agent
uv run tool_agent/rft.py              # ~30-40 min: sample, filter, fine-tune
uv run tool_agent/eval.py --setups sft_agent rft_agent
uv run tool_agent/agent.py            # chat with the agent and watch it call the tool
```

`agent.py --adapter none` runs the untrained base model in the same harness, and
`--adapter tool_agent/out/rft` runs the rejection-sampled agent.

## Results (RTX 2070 Super, 100 standard + 50 hard held-out problems)

| setup | standard | hard | used tool (std / hard) |
|---|---|---|---|
| base_plain | 35% | 0% | — |
| base_agent | 93% | 54% | 58% / 36% |
| sft_agent | 100% | 70% | 100% / 100% |
| rft_agent | 100% | 76% | 99% / 100% |

The rft gain on the hard set (+3 problems out of 50) is within noise at this sample size.
Rejection sampling solved 60/100 new hard problems at least once, giving 114 training
trajectories. More problems and more rounds (sample → filter → train → repeat) would
be the next thing to try.

## What each stage shows

- **base_plain**: the base model asked arithmetic questions as a plain Q/A document.
  It guesses at multi-digit arithmetic.
- **base_agent**: the same base model in the harness, with the tool described in the
  system prompt. This works surprisingly well, because Qwen3.5's "base" model already
  saw tool-calling data in mid-training. It's inconsistent, though: it often skips
  the tool and does the arithmetic in its head.
- **sft_agent**: after ~20 minutes of LoRA fine-tuning on 1000 synthetic conversations,
  it always uses the tool and answers in a fixed format.
- **rft_agent**: after training on its own correct attempts at harder, unseen word
  problems. No human labels, only an answer checker.

The `hard` eval set uses multi-step word problems in phrasings the SFT data never
contains, so it tests whether the model can work out *which* expression to compute,
not just copy numbers into the tool.

## Notes

- Training uses an fp16 frozen base plus fp32 LoRA weights and a gradient scaler.
  A full fp32 model doesn't fit in 8 GB with activations, and Windows then silently
  spills into shared system memory, which made training about 3x slower.
- Qwen3.5's linear-attention layers run on transformers' pure-PyTorch fallback here
  (the fast kernels need triton), which is the main reason training and generation are slow.
