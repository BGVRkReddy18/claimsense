"""Batched chat generation with Hugging Face models, on GPU (optionally 4-bit) or CPU."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(model_name: str, adapter: str | None = None, load_4bit: bool = False):
    tok = AutoTokenizer.from_pretrained(adapter or model_name)
    tok.padding_side = "left"  # decoder-only models generate after the prompt, so pad on the left
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs: dict = {}
    if torch.cuda.is_available():
        kwargs.update(device_map="auto", dtype=torch.float16)
        if load_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    else:
        kwargs["dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


def generate(tok, model, conversations: list[list[dict]], max_new_tokens: int = 300,
             batch_size: int = 8) -> list[str]:
    outputs: list[str] = []
    for i in range(0, len(conversations), batch_size):
        prompts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                   for m in conversations[i:i + batch_size]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        outputs += [tok.decode(row, skip_special_tokens=True).strip()
                    for row in out[:, enc["input_ids"].shape[1]:]]
        print(f"  generated {len(outputs)}/{len(conversations)}", flush=True)
    return outputs
