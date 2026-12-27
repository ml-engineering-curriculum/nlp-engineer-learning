# Lab 02 · KV-Cache and Sequence-Budget Instrumentation

**Duration:** ~75 minutes.
**Prerequisites:**

- Chapters [07](../07-transformer-families-from-the-nlp-perspective.md) and [08](../08-kv-cache-attention-shape-and-sequence-budgets.md).
- Chapter [06](../06-training-a-domain-adapted-tokenizer.md) for the fertility helper.
- Python 3.10+.
- `pip install transformers torch`. CPU is sufficient; a GPU is nice but not required (we use a small model).
- Enough disk / network for `distilgpt2` (~350 MB) and `gpt2` (~550 MB) tokenizer+weights, or pre-cached copies.

## Objective

Instrument the three ideas from chapter 08 on a real, small decoder-only model:

1. Watch the KV cache grow one token at a time during autoregressive decoding.
2. Compute the cache's byte cost from the model config using the chapter 08 formula and reconcile it with the cached tensor shapes.
3. Budget a realistic chat template end-to-end: system prompt, few-shot examples, user input, expected output, safety margin.

Unlike [`exercise-05`](../exercises/exercise-05-transformer-family-decision-rubric.md) (which asks you to *decide* which transformer family fits a task), this lab is a guided measurement session on a decoder-only model you can actually run locally.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install "transformers>=4.40" "torch>=2.2"
```

Create a working file `kv_lab.py` with these imports and the model/tokenizer load:

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "distilgpt2"                              # 6-layer GPT-2 variant, small enough for CPU
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model     = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model.eval()

cfg = model.config
print(f"model:        {MODEL_ID}")
print(f"n_layer:      {cfg.n_layer}")
print(f"n_head:       {cfg.n_head}")
print(f"n_embd (d):   {cfg.n_embd}")
print(f"d_head:       {cfg.n_embd // cfg.n_head}")
print(f"vocab_size:   {cfg.vocab_size}")
print(f"n_ctx:        {cfg.n_ctx}")
```

**Expected output (shape, not exact values; versions may differ slightly):** `n_layer=6`, `n_head=12`, `n_embd=768`, `d_head=64`, `vocab_size=50257`, `n_ctx=1024`. Note these — you will plug them into the formula in Step 3.

## Steps

### Step 1 — Trigger a forward pass and inspect `past_key_values` (chapter 07)

```python
prompt_ids = tokenizer("The quick brown fox", return_tensors="pt").input_ids
with torch.no_grad():
    out = model(prompt_ids, use_cache=True)

pkv = out.past_key_values
print(f"num layers in pkv:           {len(pkv)}")
print(f"first-layer K shape:         {pkv[0][0].shape}")
print(f"first-layer V shape:         {pkv[0][1].shape}")
```

**Expected shape:** `past_key_values` is a tuple of length `n_layer`; each element is a `(K, V)` pair. For a 4-token prompt and `n_head=12, d_head=64`, each K and V tensor is `(batch=1, n_head=12, seq_len=4, d_head=64)`. This is exactly the layout chapter 08 describes as `K_cache / V_cache: (B, h, L_max, d_head)`.

**Checkpoint:** you can see the two factors in the chapter 08 memory formula — `2 · N_kv_heads · d_head` — inside the tensor shapes you just printed. Confirm `tensor.element_size() == 4` (FP32 by default), which you will use in Step 3.

### Step 2 — Watch the cache grow during decoding (chapter 08, "Why it exists")

```python
# Manual decoding loop that reuses the cache
def decode_with_cache(prompt, n_new=8):
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model(ids, use_cache=True)
    pkv = out.past_key_values
    print(f"prefill seq_len: {pkv[0][0].shape[2]}")
    next_id = out.logits[:, -1, :].argmax(-1, keepdim=True)
    generated = [next_id.item()]
    for step in range(n_new - 1):
        with torch.no_grad():
            out = model(next_id, past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        print(f"step {step+1}: cache seq_len = {pkv[0][0].shape[2]}, "
              f"next-input seq_len = {next_id.shape[1]}")
        next_id = out.logits[:, -1, :].argmax(-1, keepdim=True)
        generated.append(next_id.item())
    return tokenizer.decode(generated)

print(decode_with_cache("The quick brown fox", n_new=8))
```

**Expected output:** the prefill reports `seq_len = 4` (your prompt length). Each subsequent step reports the next-input `seq_len = 1` — you are only feeding the newest token — while the cache's `seq_len` grows by one per step (5, 6, 7, ...). This is the exact optimisation chapter 08 names: "per-step compute drops from `O(t²·d)` to `O(t·d)`".

**Checkpoint:** before moving on, state in your own words why `use_cache=False` would make this loop `O(L²)` per step instead of `O(L)`, and why prefill is still `O(prompt_length²)` even with the cache enabled (chapter 08, "What the KV cache does not save").

### Step 3 — Compute the KV-cache byte cost from first principles (chapter 08)

Plug your Step 1 numbers into chapter 08's formula:

```
kv_cache_bytes  =  B · L_max · N_layers · 2 · N_kv_heads · d_head · sizeof(dtype)
```

```python
def kv_cache_bytes(B, L_max, n_layer, n_kv_heads, d_head, dtype_bytes):
    return B * L_max * n_layer * 2 * n_kv_heads * d_head * dtype_bytes

# distilgpt2 is MHA (all heads are KV heads), FP32 by default in this lab
B          = 1
L_max      = 1024
n_layer    = cfg.n_layer
n_kv_heads = cfg.n_head        # MHA → kv heads == heads
d_head     = cfg.n_embd // cfg.n_head
dtype_bytes = 4                # FP32

bytes_est = kv_cache_bytes(B, L_max, n_layer, n_kv_heads, d_head, dtype_bytes)
print(f"formula estimate: {bytes_est / (1024*1024):.2f} MiB for B={B}, L={L_max}")

# Reconcile with measured allocation
prompt_ids = tokenizer(" ".join(["hello"] * (L_max - 1)), return_tensors="pt").input_ids[:, :L_max]
with torch.no_grad():
    out = model(prompt_ids, use_cache=True)
pkv = out.past_key_values
measured = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in pkv)
print(f"measured:         {measured / (1024*1024):.2f} MiB")
```

**Expected shape:** the two numbers should match within rounding. (Exact equality depends on `K` and `V` being stored as plain float tensors; if they are not, this is a cue to check the model's attention implementation.)

Now **predict** the cost for the production scenarios chapter 08 lists and verify your formula with code:

| Scenario (hypothetical model)                    | Expected behaviour                                                              |
|--------------------------------------------------|---------------------------------------------------------------------------------|
| 7B MHA, `n_layer=32, n_head=32, d_head=128`, FP16, B=1, L=4096 | ~2.15 GiB per request (chapter 08 worked example)                     |
| Same model, B=32, L=4096                                       | ~68 GiB — "larger than the model weights themselves" (chapter 08)      |
| 70B GQA, `n_head=64, n_kv_heads=8`, same L, same B             | 8× smaller than the 70B-MHA equivalent — "8× KV-cache reduction"       |

Compute each of the three from your `kv_cache_bytes` function and compare to the chapter's numbers.

**Checkpoint:** you should now be able to answer, in one sentence each: (a) why batch size directly multiplies cache cost, (b) why `L_max` does too, (c) why GQA/MQA reduce the cache without touching batch, sequence length, or precision. Chapter 08's "Memory cost" and "Practical implications" sections have the one-liners if you get stuck.

### Step 4 — Budget a chat template end-to-end (chapter 08, "Sequence-length budgets")

Decoder-only chat systems compose a prompt from five sources:

```
context_window = system_prompt + few_shot_examples + user_input + expected_output + safety_margin
```

Measure each term with your actual tokenizer:

```python
SYSTEM     = "You are a helpful assistant. Answer tersely and cite sources."
FEW_SHOT   = """User: What is the capital of France?
Assistant: Paris.

User: What is 2 + 2?
Assistant: 4."""
USER_INPUT = "What's the tallest mountain in the solar system?"
EXPECTED   = "Olympus Mons on Mars, about 22 km tall."

def n_tokens(s):
    return len(tokenizer.encode(s, add_special_tokens=False))

budget_items = [
    ("system_prompt",    n_tokens(SYSTEM)),
    ("few_shot",         n_tokens(FEW_SHOT)),
    ("user_input",       n_tokens(USER_INPUT)),
    ("expected_output",  n_tokens(EXPECTED)),
    ("safety_margin",    64),
]
total = sum(n for _, n in budget_items)
for name, n in budget_items:
    print(f"  {name:18s} {n:5d}")
print(f"  {'total':18s} {total:5d}  (context window: {cfg.n_ctx})")
```

**Expected shape:** total should be well under `cfg.n_ctx = 1024` for distilgpt2. Replace `EXPECTED` with a 1500-character multi-paragraph answer and re-run — the total will blow through the budget, and you have reproduced chapter 08's "silent truncation" scenario on a model you can hold in one hand.

**Checkpoint:** chapter 08 insists you measure the 99th percentile of production traffic, not the average. Think about which of the five terms is most likely to be the p99 driver in a real deployment, and which truncation strategy from chapter 08 ("Truncation strategies") you would apply.

### Step 5 — Fertility drift and its context-window consequence (chapters 06 + 08)

Reuse the fertility helper from chapter 06 (or Lab 01, Step 5) and run it on two inputs: an English paragraph and a Japanese paragraph.

```python
def fertility(tok, texts):
    total_tokens = sum(len(tok.encode(t, add_special_tokens=False)) for t in texts)
    total_chars  = sum(len(t) for t in texts)
    return total_tokens / max(total_chars, 1)   # tokens per character

EN = ["Tokenization determines the effective size of your context window."]
JA = ["トークナイザーは実質的な文脈窓の大きさを決定します。"]

tpc_en = fertility(tokenizer, EN)
tpc_ja = fertility(tokenizer, JA)
print(f"tokens/char en: {tpc_en:.3f}  →  n_ctx of {cfg.n_ctx} fits ~{int(cfg.n_ctx / tpc_en)} chars")
print(f"tokens/char ja: {tpc_ja:.3f}  →  n_ctx of {cfg.n_ctx} fits ~{int(cfg.n_ctx / tpc_ja)} chars")
```

**Expected shape:** GPT-2 and distilgpt2 share the same byte-level BPE trained on English-heavy data. On English you should see ~0.25 tokens/char; on Japanese you will see something much larger (CJK characters each take multiple bytes, each byte can be its own BPE unit). The *effective* context window in characters collapses on Japanese — exactly chapter 08's "same content in Japanese with an English-tuned tokenizer: ~1 char/token" observation.

**Checkpoint:** you have now proved to yourself that the tokenizer choice from chapters 02-04 and chapter 06 is also a context-window decision. A domain-adapted tokenizer (chapter 06) can measurably buy you back more of the `n_ctx` you already paid for.

## What to hand in

A short note (one page) containing:

1. Your output from Step 1 showing the `past_key_values` shape, labelled with `B`, `h`, `L`, `d_head` from chapter 08's `(B, h, L_max, d_head)` layout.
2. The sequence of `cache seq_len` values from Step 2 and a one-sentence explanation of the `O(t²) → O(t)` improvement.
3. Your `kv_cache_bytes` formula, the measured number for distilgpt2 at `L=1024`, and the three computed numbers for the 7B MHA / 7B MHA at batch 32 / 70B GQA scenarios in chapter 08.
4. The chat-budget table from Step 4, plus one sentence on which truncation strategy you would apply if the user input grew to 10× its current length.
5. One sentence on how the Japanese-vs-English numbers from Step 5 would change your tokenizer choice if the target workload was Japanese customer-support chat.

## Where to go next

- If Step 3 interested you, read the FlashAttention and PagedAttention references noted in chapter 08 and reason about what they change in the memory-vs-compute trade.
- If Step 5 interested you, [`exercise-04`](../exercises/exercise-04-domain-adapted-tokenizer-training.md) walks you through training a tokenizer that would recover context-window budget on your target domain.
- Chapter 07's attention-mask diagrams become visceral after you see the cache grow in Step 2 — a good time to re-read "Encoder-decoder: bidirectional over source, causal over target" with the shapes in mind.
