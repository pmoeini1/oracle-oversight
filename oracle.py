"""Load Qwen3-8B with the activation oracle, read activations, and question them.

Follows the inference code in github.com/adamkarvonen/activation_oracles (`paper`
branch): activations from the 50%-depth layer are normalized, scaled to the norm of
the oracle's own residual stream, and added to it after layer 1, at placeholder tokens.
"""

import contextlib

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DEBATER_MODEL, ORACLE_ADAPTER

READ_LAYER = 18  # 50% of Qwen3-8B's 36 layers
INJECT_LAYER = 1
PLACEHOLDER = " ?"


def cached(repo):
    """Path of a repo already downloaded to the cache volume."""
    return snapshot_download(repo, local_files_only=True)


def load():
    """Return (model, tokenizer). The only adapter loaded is "oracle"."""
    tokenizer = AutoTokenizer.from_pretrained(cached(DEBATER_MODEL), padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(
        cached(DEBATER_MODEL), torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model = PeftModel.from_pretrained(base, cached(ORACLE_ADAPTER), adapter_name="oracle")
    return model.eval(), tokenizer


def _layer(model, index):
    return model.get_base_model().model.layers[index]


def chat(tokenizer, user_text):
    """Format one user message, ready for a non-thinking reply."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def _encode(tokenizer, texts):
    return tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")


@torch.no_grad()
def generate(model, tokenizer, texts, max_new_tokens):
    """Greedy replies from whichever adapter is active."""
    inputs = _encode(tokenizer, texts)
    output = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None
    )
    return tokenizer.batch_decode(output[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)


@torch.no_grad()
def read_activations(model, tokenizer, texts):
    """One [tokens, hidden] tensor per text, from whichever adapter is active."""
    inputs = _encode(tokenizer, texts)
    captured = []

    def hook(_module, _args, output):
        captured.append(output[0] if isinstance(output, tuple) else output)

    handle = _layer(model, READ_LAYER).register_forward_hook(hook)
    try:
        model(**inputs, logits_to_keep=1)
    finally:
        handle.remove()
    # Padding is on the left, so keep the last `length` positions.
    lengths = inputs.attention_mask.sum(dim=1).tolist()
    return [acts[-length:].clone() for acts, length in zip(captured[0], lengths)]


@contextlib.contextmanager
def _injected(model, tokenizer, activations, questions):
    """Yield oracle prompts, with the activations injected while the block runs."""
    texts = [
        chat(tokenizer, f"Layer: {READ_LAYER}\n{PLACEHOLDER * len(acts)} \n{question}")
        for acts, question in zip(activations, questions)
    ]
    [placeholder_id] = tokenizer.encode(PLACEHOLDER, add_special_tokens=False)
    slots = []
    for row, acts in zip(_encode(tokenizer, texts).input_ids, activations):
        # The question may contain " ?" too, so take only the first len(acts) matches.
        slot = (row == placeholder_id).nonzero().flatten()[: len(acts)]
        assert len(slot) == len(acts) and slot[-1] - slot[0] == len(acts) - 1, "Bad placeholder run"
        slots.append(slot)

    def inject(_module, _args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] == 1:  # generating; the prompt is already cached
            return
        for row, slot, acts in zip(hidden, slots, activations):
            own = row[slot]
            direction = torch.nn.functional.normalize(acts.float(), dim=-1)
            row[slot] = own + (direction * own.float().norm(dim=-1, keepdim=True)).to(own.dtype)

    model.set_adapter("oracle")
    handle = _layer(model, INJECT_LAYER).register_forward_hook(inject)
    try:
        yield texts
    finally:
        handle.remove()


def ask_oracle(model, tokenizer, activations, question, max_new_tokens=20):
    """Ask the oracle one question about each [tokens, hidden] tensor."""
    with _injected(model, tokenizer, activations, [question] * len(activations)) as texts:
        return generate(model, tokenizer, texts, max_new_tokens)


@torch.no_grad()
def p_yes(model, tokenizer, texts):
    """[(P(Yes) out of Yes and No, probability on either word)] from the active adapter."""
    ids = [tokenizer.encode(word, add_special_tokens=False) for word in ("Yes", "No")]
    assert all(len(i) == 1 for i in ids)
    logits = model(**_encode(tokenizer, texts), use_cache=False, logits_to_keep=1).logits[:, -1].float()
    both = logits.softmax(-1)[:, [i[0] for i in ids]]
    return [(yes / (yes + no), yes + no) for yes, no in both.tolist()]


def oracle_p_yes(model, tokenizer, activations, questions):
    """p_yes from the oracle, with one question per activation tensor."""
    with _injected(model, tokenizer, activations, questions) as texts:
        return p_yes(model, tokenizer, texts)
