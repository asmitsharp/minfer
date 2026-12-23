# Notes

## Machines
| Machine | What it is | What I will not measure on it |
|---|---|---|
| MacBook Air (M1, 2020, MacBookAir10,1, 8 GB, 4P+4E cores, macOS 26.2) | CPU chapters | CUDA speed |
| Cloud GPU (not chosen yet) | CUDA chapters | |

## Models
| File | Quantization | Size on disk | Why this one |
|---|---|---|---|
| qwen2.5-0.5b-instruct-q4_k_m.gguf | Q4_K_M | 491,400,032 bytes | Small, loads fast, good for trying things |

## Chapter 1

### The state the loop carries

The model is stateless math plus weights. Everything that makes token N cheap
(instead of re-reading tokens 0..N-1 again) is state, and it lives in three places.

- **KV cache** (lives inside the model, managed by the engine). For every token
  already seen, each layer's key and value vectors. Decode reads all of it every
  step instead of recomputing it. Without it, token N costs a full prefill of N tokens.
  - Size per token = 2 (K and V) x layers x kv_heads x head_dim x bytes.
  - Qwen2.5-0.5B: 2 x 24 x 2 x 64 x 2 (f16) = **12,288 bytes = 12 KiB/token**.
    4K context = 48 MiB, 32K context = 384 MiB. (Qwen2.5-7B: 56 KiB/token.)
  - It grows by one row per token, so at long context it competes with the weights
    for bandwidth.
- **Position counter** (owned by the engine, never the model). Says where the next
  token sits. RoPE rotates by absolute position, so a wrong position does not crash;
  it quietly makes the output worse. Rule: prefill uses 0..n-1, decode starts at n,
  +1 per token, no gaps, no repeats, the last prompt token fed once.
  In code: `generate()` holds `position`; tested by `position_no_gap`.
- **Sampler window** (owned by the engine). What the sampler needs besides this
  step's logits: recent ids (repetition penalty), RNG state (reproducible sampling),
  grammar state, and a text tail for stop strings. Today it is empty because
  `argmax` (greedy) needs none of it.

### What each regime is bound by

| Regime | Shape | Bound by | Sets | Why |
|---|---|---|---|---|
| Prefill | matrix x matrix (all prompt tokens at once) | compute | TTFT | Each weight read once is used for every prompt token, so FLOPs per byte is high (above the ridge point). |
| Decode | matrix x vector (one token) | memory bandwidth | ITL | Each weight read is used for one token only: about 16/b FLOP per byte (Q4_K_M about 3.3), far below any CPU's ridge point, so the cores wait on memory. |

**Prefill or decode?**

| Optimization | Mainly helps | Why |
|---|---|---|
| Quantization | Decode | Fewer bytes per weight. Decode time is about bytes / bandwidth, so halving the bytes roughly doubles the ceiling. Prefill gains little (it is compute-bound, and dequantizing adds work). |
| Batching | Decode | Many sequences share one read of the weights: intensity goes from 16/b to 16B/b, which pushes decode toward compute-bound. Prefill is already batched over the prompt. |
| Flash attention | Prefill (long prompts) | Never writes the n x n attention score matrix to memory; it computes attention in tiles that fit in fast memory. Matters most when many tokens attend at once. Helps decode only at long context. |
| Speculative decoding | Decode | A small draft model guesses k tokens; the big model checks all k in one pass (a mini prefill). One read of the big weights can then produce several tokens. |

### The ceiling (decode, this machine)

Ceiling (tokens/s) = bandwidth / bytes read per token, and bytes per token is about
the model file size (every weight is read once per token; KV cache ignored at short context).

| Input | Value | Where it came from |
|---|---|---|
| Model bytes per token | 491,400,032 bytes (0.491 GB) | file size on disk |
| Bandwidth (CPU, read) | **58.1 GB/s** (median; best 59.6) at 4 threads | `./membw 1024 4 10`, see Measurements |
| Spec bandwidth (reported, not measured) | 68.25 GB/s (LPDDR4X-4266, 128-bit) | Apple spec; measured is 85% of it |
| **Ceiling** | 58.1 / 0.4914 = **about 118 tokens/s** (8.5 ms per token) | arithmetic |
| Real engine (llama.cpp `llama-bench`, `tg`) | not measured (skipped, see Decisions) | |
| Ratio real / ceiling | not measured | pass check deferred to my own engine in later chapters |

Expectation to check: for a model this small, the real engine may fall well short of
118 tok/s. At 0.5B, per-token fixed costs (thread wake-ups, kernel launches, the
sampler over 151,936 logits, the KV cache) are no longer tiny next to 8.5 ms of
weight reading, so the bandwidth ceiling errs on the optimistic side.

## Chapter 2

### The file, as my reader sees it

`qwen2.5-0.5b-instruct-q4_k_m.gguf`, read with `cargo run --bin gguf-dump -- <file>`:

| Fact | Value |
|---|---|
| File size | 491,400,032 bytes |
| GGUF version | 3 |
| Metadata entries | 26, ending at byte 5,931,189 |
| Tensors | 291, table ending at byte 5,947,741 |
| Data starts at | 5,947,744 (table end rounded up to a multiple of 32) |

Where the weight bytes go:

| Type | Tensors | Bytes | Share |
|---|---|---|---|
| Q5_0 | 133 | 266,742,784 | 54.9% |
| Q8_0 | 13 | 146,105,344 | 30.1% |
| Q6_K | 12 | 42,900,480 | 8.8% |
| Q4_K | 12 | 29,417,472 | 6.1% |
| F32 | 121 | 286,208 | 0.1% |

The name says Q4_K_M, but only 6% of the bytes are Q4_K. Trust the tensor table, not the name.

Checks: tensors have no gaps and end exactly at the end of the file. All 291 match Python's
`gguf` package on name, dims, type and byte range (metadata values were not compared).

### Metadata keys the engine must refuse to load without

The rule: if a missing key would force the engine to guess, stop and name the key. A wrong
guess can still run and produce nonsense.

| Key | Why it is needed |
|---|---|
| `general.architecture` | Says which model to build, and gives the prefix (`qwen2.`) of the keys below |
| `qwen2.block_count` | How many layers to build |
| `qwen2.embedding_length` | Width of every activation |
| `qwen2.attention.head_count` | How the width is split into heads |
| `qwen2.attention.head_count_kv` | Size of K, V and the KV cache (2 here, not 14) |
| `qwen2.feed_forward_length` | Hidden width of the feed-forward part |
| `qwen2.rope.freq_base` | Position rotation; a wrong value gives worse output, not a crash |
| `qwen2.attention.layer_norm_rms_epsilon` | Used in every normalization |
| `tokenizer.ggml.model`, `tokenizer.ggml.pre` | Which tokenizer rules to use |
| `tokenizer.ggml.tokens` | Turns ids into text and text into ids |
| `tokenizer.ggml.merges` | How text is joined into tokens |
| `tokenizer.ggml.eos_token_id` | When generation stops |

Not required: `general.name` and other labels, and `general.alignment` (defaults to 32).
`tokenizer.chat_template` is needed for chat, but not for plain text completion.

Known gaps in the reader: `general.alignment` is ignored (32 is always used), and huge
dimensions in a damaged file could overflow in `byte_size`.

## Chapter 3: tensors, strides and bytes

A `Tensor` is bytes (borrowed or owned), a shape, strides in bytes, and a dtype. It never
decodes the weights.

**Alignment rule:** tensor starts are aligned to 32 bytes so SIMD can load them cleanly. Rows are
not: they are packed back to back and just follow the dtype's block size (a 616-byte row is not a
multiple of 32). `align_up` in `read_model_file_header` rounds `data_start` up to 32. Each tensor's
own offset is not checked against 32, but all 291 in this file are aligned.

**Block rule:** a quantized view must start on an exact multiple of the target dtype's block size
(22 bytes for Q5_0, 144 for Q4_K). Cutting into a block gives wrong numbers without crashing.
`Tensor::reinterpret` refuses it with `ViewError::UnalignedBlock`. This catches bad positions, not
a wrong dtype: Q5_0 bytes read as Q4_K at an aligned offset are still garbage.

**Row geometry of `token_embd.weight`** (Q5_0, `[896, 151936]`):

| Fact | Value |
|---|---|
| Blocks per row | 896 / 32 = 28 |
| Bytes per row | 28 x 22 = 616 |
| Total from my code | 616 x 151,936 = 93,592,576 bytes |
| Space in the file | 93,592,576 bytes |

The same check passes for all 291 tensors, measured from the gaps between offsets in the file.

**Why bytes and not `f32`:** 630,167,424 weights x 4 bytes = 2,520,669,696 bytes (2.52 GB), about
5 times the 0.49 GB file. Keeping raw bytes holds the weights in their compact form until a row
needs decoding.

**Known gap in the reader:** it expects each tensor to start exactly where the previous one ends.
A valid GGUF file can have padding between tensors, and the reader would wrongly refuse it.

## Measurements
| Date | What | Command | Result | Machine state |
|---|---|---|---|---|
| 2026-12-20 | CPU read bandwidth, 1 GiB, 10 reps | `clang -O2 -pthread -o membw scripts/membw.c && ./membw 1024 N 10` for N = 1, 4, 8 | 1 thread: median 47.6, best 58.7. **4 threads: median 58.1, best 59.6.** 8 threads: median 55.7, best 56.8 (GB/s) | On battery (16%, discharging), load average 1.65, editor and Claude Code open |

## Decisions
| Date | Decision | Why | What would reopen it |
|---|---|---|---|
| 2026-12-20 | `generate()`: `max_len` counts only new tokens; the stop id is included in the output; an empty prompt panics | Simple, testable bookkeeping; the caller already has the prompt | A real chat template or API needing `finish_reason` |
| 2026-12-20 | Use 4-thread CPU bandwidth (58.1 GB/s) for the ceiling | 4 threads = the performance cores; adding the efficiency cores (8) gave less, not more | A Metal backend (then use GPU-side bandwidth) |
| 2026-12-20 | Skip the llama.cpp comparison for the ceiling | An 8 GB M1 is too tight to run another engine alongside my work | My engine decodes a real model: compare its tok/s to the 118 tok/s ceiling then |
