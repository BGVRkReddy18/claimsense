"""LoRA fine-tuning with loss on the assistant answer only (prompt tokens are masked out)."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from claims_intel.config import ARTIFACTS_DIR, DATA_DIR

IGNORE = -100


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def encode(tok, messages: list[dict], max_len: int) -> dict | None:
    prompt = tok.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False)
    full = tok.apply_chat_template(messages, tokenize=False)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    full_ids = tok(full, add_special_tokens=False)["input_ids"]
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("chat template does not extend the prompt; cannot mask prompt tokens")
    if len(full_ids) > max_len:
        return None
    labels = [IGNORE] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: list[dict]) -> dict:
        n = max(len(b["input_ids"]) for b in batch)
        pad = lambda seq, v: seq + [v] * (n - len(seq))  # noqa: E731
        return {
            "input_ids": torch.tensor([pad(b["input_ids"], self.pad_id) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], IGNORE) for b in batch]),
            "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch]),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", type=Path, default=DATA_DIR / "finetune")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-steps", type=int, default=-1, help="for smoke tests")
    args = ap.parse_args()
    out = args.out or ARTIFACTS_DIR / f"lora-{args.base.split('/')[-1].lower()}"

    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train = [e for e in (encode(tok, r["messages"], args.max_len) for r in read_jsonl(args.data / "train.jsonl")) if e]
    val = [e for e in (encode(tok, r["messages"], args.max_len) for r in read_jsonl(args.data / "val.jsonl")) if e]
    print(f"train {len(train)} | val {len(val)} examples")

    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16 if cuda else torch.float32,
                                                 device_map="auto" if cuda else None)
    model = get_peft_model(model, LoraConfig(
        r=args.r, lora_alpha=args.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    if cuda:
        model.enable_input_require_grads()  # needed for gradient checkpointing with frozen embeddings
    model.print_trainable_parameters()

    steps_per_epoch = math.ceil(len(train) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out / "checkpoints"),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=max(1, int(0.05 * total_steps)),
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="no",
            fp16=cuda,
            gradient_checkpointing=cuda,
            report_to="none",
            remove_unused_columns=False,
        ),
        train_dataset=train,
        eval_dataset=val,
        data_collator=Collator(tok.pad_token_id),
    )
    trainer.train()
    final_eval = trainer.evaluate()
    model.save_pretrained(out)
    tok.save_pretrained(out)
    history = [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h]
    (out / "train_metrics.json").write_text(json.dumps({
        "base": args.base, "lora_r": args.r, "lora_alpha": args.alpha, "epochs": args.epochs, "lr": args.lr,
        "n_train": len(train), "n_val": len(val), "final_eval_loss": final_eval["eval_loss"], "history": history,
    }, indent=2))
    print(f"saved adapter to {out} | val loss {final_eval['eval_loss']:.4f}")


if __name__ == "__main__":
    main()
