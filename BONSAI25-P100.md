# Ternary Bonsai 2.5 27B on one Tesla P100: faster long-context decode

This branch is [PrismML's llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) at commit `b3ebc47`
plus one CUDA change for the Tesla P100 (Pascal, sm_60). It goes with the Junk GPU Lab video on
Ternary Bonsai 2.5 27B on a single P100.

## The two fixes

1. **f16 KV cache instead of q8_0** (a setting, no code). The P100 has no `dp4a` instruction, so reading
   a q8_0 K/V cache in the attention kernel falls back to slow emulated byte math. With `-ctk f16 -ctv f16`
   the cache is read with fp16 math, which the P100 runs at full speed. Perplexity was unchanged in our test
   (3.6116 vs 3.6143, 4 chunks of 8,192 tokens).
2. **GQA-6 decode attention** (this branch's commit, switch `GGML_CUDA_FATTN_GQA6=1`). Bonsai 2.5 27B has
   24 query heads sharing 4 KV heads. On Pascal the tile flash-attention kernel only packed 2 of the 6 query
   heads per block, so every token read the whole KV cache 3 times per attention layer. With the switch on,
   one block covers all 6 heads (192 threads, f16 K/V, 1 or 2 query tokens, i.e. plain decode and MTP-1
   verify) and the cache is read once. Everything else is unchanged; unset the variable for the old path.
   `test-backend-ops -o FLASH_ATTN_EXT`: 4,347/4,347 pass on this branch with the switch on (new GQA-6, head-dim-256 cases added).

## Run

```
GGML_CUDA_FATTN_GQA6=1 CUDA_VISIBLE_DEVICES=0 \
llama-server -m Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf -ngl 99 -fa on -c 98304 \
  -ctk f16 -ctv f16 -np 1 --jinja -b 2048 -ub 2048 \
  --spec-type draft-mtp --spec-draft-n-max 1 --spec-draft-p-min 0
```

Model: [prism-ml/Ternary-Bonsai-2.5-27B-GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF), `PQ2_0-mtp`.

## What we measured (one Tesla P100 16 GB, 175 W cap, 2026-12-01)

| prompt in context | before: q8_0 cache | after: f16 cache + GQA-6 |
|---|---|---|
| ~97,500 tokens (full 96K) | 14.9 tok/s | **29.1 tok/s** |
| short reply | 40.0 tok/s | 40.4 tok/s |

Decode of 200 tokens at temperature 0, MTP with 1 draft token, prompt processing ~110 tok/s either way.
**Read this before comparing:** our build also contains other P100 kernels that are not in this branch
(for the PQ2_0 weights and MTP verify). The numbers above are from that build. The change in this branch
was not speed-measured on its own on top of stock PrismML; expect the same attention saving, but a lower
overall tok/s than ours.

## Limits

- **96K context is the ceiling** on a 16 GB card with an f16 cache (98,304 tokens uses ~16.05 GB).
  128K needs `-ctk q8_0 -ctv q8_0`, which is the slow path on a P100.
- More MTP draft tokens were slower on the P100 (1 draft: 31.9, 2: 27.5, 3: 24.1 tok/s at 53K context).
- Tested only on the Tesla P100 (sm_60). Newer cards take other attention kernels and are not affected.

Licence: MIT, like llama.cpp and PrismML's fork.
