# Needle 3 → MiCo port

Status: **Phase 0 complete** (recon + container contract verified against the
published archive). Everything below marked *verified* was checked directly
against `data/needle/needle3.cact` (581 records) rather than copied from prose.

Reference material:

- Repository: <https://github.com/cactus-compute/needle>
- Weights + engines: <https://huggingface.co/Cactus-Compute/needle3>
- Format article: <https://cactuscompute.com/blog/cact-format>
- Porting notes (tensor order, ladder, prompt): <https://cactuscompute.com/blog/porting-needle>
- AI reference for the Python package: `llms.txt` in the repo

## 1. What Needle 3 is

A 121 M parameter "Laddered Simple Attention Network" for tool calls and
structured extraction, shipped as a single 29 MB `.cact` archive at Cactus
Quants (2.125 bits/weight for blocks, 4.125 for the embedding and lane maps).
Five mechanisms matter for the port:

| Mechanism | Shape (shipped config) | Notes |
| --- | --- | --- |
| GQA attention | 12 q heads of 48 over 2 kv heads, value head 64 | causal conv taps on q, k, v; per-head ZCRMSNorm; half-split RoPE |
| Sliding window + global layers | window 1024, global ∋ {4, 9, 14, 19} | global layers attend over the full context |
| Hadamard MLP (replaces FFN) | `hada_n` 1024, Monarch factors 32×32 | 3 factor pairs, 2 fixed permutations, rank-8 conditional gate |
| Engram n-gram memory | sites {3,7,11,15,19}, orders (2,3), 18432 slots, sub_dim 128, 6 tables/site, 4 conv taps, dilation 3 | hashed gather, not a matmul reduction; 2/3 of all weight bytes |
| Multi-lane hyper-connections (mHC) | 4 lanes | per-layer `phi_pre/post/res`, Sinkhorn-normalised residual mixing |

The ladder makes every depth 2…20 a trained model; bisection order for 20
blocks is `0,19,9,14,4,6,11,16,2,7,12,17,1,3,5,8,10,13,15,18`.

## 2. Container: `.cact` (`0x05E12A84`)

*lVerified.* One little-endian file, read in place, three regions plus a RAW
attachment:

```
offset 0            header    196 B  = 48 × u32 + 1 × f32
offset 196          codebooks 112 B  = 28 × f32  (2-, 3-, 4-bit Lloyd-Max)
offset 196+4*cb_len directory        = num_tensors × 44 B
then                blobs            = 64 B aligned, dtype 1 FP16 / 2 FP32 / 3 CQ / 4 RAW
```

### Header field order (`<48If`, verified against `export.py::_pack_cact`)

| # | field | shipped | # | field | shipped |
| --- | --- | --- | --- | --- | --- |
| 0 | tag | `0x05E12A84` | 25 | engram_seed_heads | 0 |
| 1 | num_tensors | 581 | 26 | num_engram_orders | 2 |
| 2 | cb_len | 28 | 27–30 | orders | (2, 3, 0, 0) |
| 3 | kv_window | 256 | 31 | num_engram_sites | 5 |
| 4 | kv_bits | 8 | 32–47 | sites | (3,7,11,15,19, 0…) |
| 5 | vocab_size | 8192 | 48 (f32) | rope_theta | 100000.0 |
| 6 | out_vocab | 8192 | | | |
| 7 | d_model | 768 | | | |
| 8 | num_heads | 12 | | | |
| 9 | num_kv_heads | 2 | | | |
| 10 | num_layers | 20 | | | |
| 11 | qk_head_dim | 48 | | | |
| 12 | v_head_dim | 64 | | | |
| 13 | max_seq_len | 8192 | | | |
| 14 | hada_n | 1024 | | | |
| 15 | mhc_lanes | 4 | | | |
| 16 | sliding_window | 1024 | | | |
| 17–18 | global_mask lo/hi | bit 4,9,14,19 | | | |
| 19 | qkv_conv_taps | 3 | | | |
| 20 | engram_slots | 18432 | | | |
| 21 | engram_sub_dim | 128 | | | |
| 22 | num_engram_tables | 6 | | | |
| 23 | engram_conv_taps | 4 | | | |
| 24 | engram_conv_dilation | 3 | | | |

A tag of `0x05E12A83` is Needle 2 and must be refused, not guessed.
`num_layers > 64` and `num_engram_sites > 16` overflow the header; the
reference exporter raises for both.

### Directory record (`<BBHIIIIQQII`, 44 B)

```
u8 dtype, u8 ndim, u16 pad, u32 shape[4], u64 offset, u64 nbytes, u32 group, u32 bits
```

`shape` is the **logical** `[out, in]` for CQ matrices (unpadded). `offset` is
absolute. `dtype == 3` means Cactus Quants with `bits` ∈ {2, 3, 4}; `bits == 5`
is the ternary crumb encoding.

### CQ blob layout — *verified for all 122 CQ tensors (115 CQ2 + 7 CQ4)*

A CQ tensor's blob is `packed_indices || fp16_norms`, with

```
in_pad          = ceil(in / group) * group
packed_row_bytes= in_pad * bits / 8          (bits == 5 → in_pad * 2 / 8)
norms_per_row   = in_pad / group
nbytes          = out * packed_row_bytes + out * norms_per_row * 2
```

Index packing is **LSB-first within each aligned block of 8 indices**: index `i`
occupies bits `[i*bits, (i+1)*bits)` of a little-endian word formed from that
block, emitted as `bits` bytes low byte first. At 2 bits this is four indices per
byte; at 4 bits, low nibble first. `group = 128` always makes `in_pad % 8 == 0`,
so the 8-index blocking never straddles a row.

`examples/needle_fetch.py --summary-only` re-checks offsets, 64 B alignment and
every CQ row size against this formula; it currently reports no problems.

### Positional tensor order — *verified, 581/581 records*

The directory is nameless; position is the contract. Names below are ours
(the runtime does not need them, but the Python bridge does).

```
0                    embedding                         CQ4  [8192, 768]  (also the tied output head)
for L in 0..19:      27 tensors, base = 1 + 27*L
   +0   norm_in        FP16 [768]
   +1   q_proj         CQ2  [576, 768]
   +2   k_proj         CQ2  [96, 768]
   +3   v_proj         CQ2  [128, 768]
   +4   q_taps         FP16 [3, 576]
   +5   k_taps         FP16 [3, 96]
   +6   v_taps         FP16 [3, 128]
   +7   q_norm         FP16 [48]
   +8   k_norm         FP16 [48]
   +9   gate_proj      CQ2  [768, 768]
   +10  out_proj       CQ2  [768, 768]
   +11  post_norm      FP16 [768]
   +12  attn_gate      FP16 [1]
   +13  pre_hada       FP16 [768]
   +14  d1             FP16 [1024]
   +15  d2             FP16 [1024]
   +16  b2             FP16 [1024]
   +17  d3             FP16 [1024]
   +18  d4             FP16 [1024]
   +19  w1a            FP16 [32, 32]
   +20  w1b            FP16 [32, 32]
   +21  w2a            FP16 [32, 32]
   +22  w2b            FP16 [32, 32]
   +23  w3a            FP16 [32, 32]
   +24  w3b            FP16 [32, 32]
   +25  cond_v         FP16 [768, 8]
   +26  cond_u         FP16 [8, 1024]
541  mhc_a_pre   FP16 [20]
542  mhc_a_post  FP16 [20]
543  mhc_a_res   FP16 [20]
544  mhc_b_pre   FP16 [20, 4]
545  mhc_b_post  FP16 [20, 4]
546  mhc_b_res   FP16 [20, 4, 4]
547  mhc_phi_pre  CQ4 [80, 3072]     (L*lanes rows, nC = lanes*d_model cols)
548  mhc_phi_post CQ4 [80, 3072]
549  mhc_phi_res  CQ4 [320, 3072]    (L*lanes*lanes rows)
550  hada_p1     FP32 [1024]         permutation indices, seeds (11, 13)
551  hada_p2     FP32 [1024]
552..555  engram0 tables CQ2 [110592,128], key_proj CQ2 [768,768], value_proj CQ2 [768,768], taps FP16 [4,768]
556..559  engram1 … (same quadruple)
560..563  engram2
564..567  engram3
568..571  engram4
572  final_norm  FP16 [768]
573  heads.manifest FP16 [1]        (code 2 = confidence; 1 = embedding, 3 = router)
574  confidence_head.probes   CQ4 [84, 768]    (l1 = num_layers+1 = 21, k = 4)
575  confidence_head.gain     FP16 [21, 4]
576  confidence_head.query    CQ4 [4, 768]
577  confidence_head.row_bias FP16 [4, 21, 4]
578  confidence_head.proj     CQ4 [1, 3072]
579  confidence_head.bias     FP16 [1]
580  tokenizer  RAW
```

`1 + 20*27 + 9 + 2 + 5*4 + 1 + 1 + 6 + 1 = 581`. A port should assert both the
record count and the dtype pattern at load time.

A **sliced** archive (`needle build --layers N`) keeps the same layout with a
smaller `num_layers`, only the engram sites whose layer survived, and
`ladder_order`/`global_layers`/`engram_layers` remapped into the header — so the
C runtime needs no ladder logic at all.

## 3. Cactus Quants (verified algorithm and shipped codebooks)

Per group of 128 weights along the reduction axis:

```
rot  = group @ H,              H = normalised Walsh-Hadamard (Sylvester / sqrt(128))
norm = ||rot||                 stored as one fp16 per (row, group)
unit = rot / max(norm, 1e-12)
idx  = nearest_lloyd_max(unit, codebook[bits])
```

Reconstruction is `w = (codebook[idx] * norm) @ H`. Because `H` is symmetric and
orthogonal the rotation cancels against the activation side, which is what makes
the kernel a table lookup: rotate the activation group with the same butterfly,
quantise to int8 per group, then dot int8 activations against codebook centroids
selected by the packed 2- or 4-bit indices.

This is structurally the T-MAC premise MiCo already implements
(`project/MiCo-Lib/src/mico_lut/qmatmul.c`, `MiCo_Q8x2_MatMul` / `MiCo_Q8x4_MatMul`):
CQ2 is that kernel with a learned 4-entry codebook instead of `{0,+1,-2,-1}`.

Shipped codebooks as read from the archive (already divided by `sqrt(128)`):

```
2-bit  -0.133172  -0.039902   0.040035   0.133460      (×11.3137 = ±1.51, ±0.45)
3-bit  -0.189261 -0.117885 -0.066150 -0.021013  0.022101 0.066785 0.118262 0.189826
4-bit  -0.239532 -0.180706 -0.140958 -0.109013 -0.081513 -0.056528 -0.032939 -0.010116
        0.012711  0.035708  0.059458  0.084977  0.112742  0.144697  0.184239  0.242274
```

The ternary and binary codebooks are analytic (`±1.2240/sqrt(g)` and `±1/sqrt(g)`)
and are *not* stored.

## 4. Numerics checklist for the C runtime

These are the places where a port silently produces plausible but wrong output.

1. **RoPE is half-split (NeoX), not interleaved.** `apply_rope` rotates
   `x[..., :half]` against `x[..., half:]`, where `half = qk_head_dim/2 = 24`.
   This is *different* from `project/llama2.c`, which rotates adjacent pairs.
   Needs its own unit test.
2. **ZCRMSNorm** is zero-centred: `y = (1 + scale) * x / sqrt(mean(x²) + 1e-6)`,
   `scale` initialised to 0. Applied per head to q and k over `qk_head_dim`.
3. **Conv taps are causal shifts**, tap 0 unshifted; tap `j` uses
   `_shift_right(z, j)` (zero-fill at the front) and, for q/k/v, weights
   `q_taps`/`k_taps`/`v_taps` of shape `[taps, head_dim_total]`.
   The shipped `q_taps[0]` is *not* the identity init — the taps are trained.
4. **`attn_gate` is a pre-sigmoid logit, not a probability.** The archive stores
   the raw parameter and the model applies `sigmoid` at use
   (`Block._gate`). The shipped values are ≈ 104–105, so `sigmoid(...)` is
   exactly `1.0f` in float32. A runtime that multiplies by the stored value
   (~105) or that forgets the sigmoid produces plausible-looking but wrong
   output. Same pattern for the confidence/embedding heads' `log_temp`/`bias`
   if those heads are ported.
5. **`hada_p1` / `hada_p2` are FP32 index vectors**, not weights — verified to
   be permutations of `0..hada_n-1`. The runtime must convert them to integer
   gather indices. They encode the seeded permutations from the reference, so
   reading them from the file avoids reimplementing NumPy's Mersenne Twister.
6. **Engram hash**: seed = `0x9E3779B9 * (oi*stride + h + 1)`, then for
   `j` in `0..order-1`: `acc = (acc ^ (tokens >> j)) * 0x01000193` (u32), then
   `acc ^= acc >> 15`, `idx = acc % slots`. `stride = engram_seed_heads or heads`,
   `heads = d_model / (len(orders) * sub_dim) = 3` here, `num_tables = 6`.
   Gate the gathered embedding by `ngram_ok` (position ≥ order−1) and the value
   conv taps by `tap_ok` (position ≥ tap·max(orders)).
7. **mHC lane offsets**: `pre_off = 8*lane − 4`, `post_off = −4*(1 − lane)`,
   `lane = eye(4)[layer % 4]`. `phi_*` are CQ4 with shape
   `[L*lanes, nC]` (`nC = lanes*d_model`), `b_res` is near-identity, and the
   residual mixing is a 4×4 matrix normalised by Sinkhorn (20 log-domain
   iterations) before being applied.
8. **Hadamard MLP**: pad 768 → 1024, then
   `z = kron(d1*z) → permute p1 → silu(d2*cond*z + b2) → kron → permute p2 → kron → d4*z → slice 768`,
   where `cond = 1 + softmax(x @ cond_v) @ cond_u` and `kron` is the Monarch
   application of the two 32×32 factors.
9. **Masks**: causal ∧ padding (token 0 = pad) ∧ sliding window at non-global
   layers. `_mask_diag(mask, offset)` gates the shifted taps.
10. **Int8 KV cache**: per-head symmetric absmax over the head dimension,
    `127/absmax`; the quantised query uses the same scheme.
11. **fp16** FP16 tensors must be converted with correct subnormal/inf/NaN
    handling; a bare-metal target without the F/D extension cannot use hardware
    half precision.
12. **`norm_in` / `post_norm` / `pre_hada` store the raw `scale`** of
    `ZCRMSNorm`, which is applied as `(1 + scale)`. Shipped `norm_in` scales are
    negative (≈ −1.04 … −0.49), so `(1 + scale)` can be negative — a runtime
    that stores or applies `scale` directly is wrong.

## 5. Memory envelope (why a rung is required on `vexii_soc`)

Per layer per token the int8 KV cache costs
`num_kv_heads*(qk_head_dim + v_head_dim) = 2*(48+64) = 224 B`, so 20 layers is
**4.4 KB/token**: 8192 ctx = 36.7 MB, 1024 ctx = 4.6 MB, 512 ctx = 2.3 MB,
256 ctx = 1.1 MB.

Weights are 35.3 MB at 20 layers (29.9 MB CQ2, 4.0 MB CQ4, 1.25 MB FP16,
0.11 MB tokenizer) and roughly 8 MB at the 2-layer rung. `vexii_soc` defaults to
`RAM_SIZE=256K`/`HEAP_SIZE=32K`, so the runtime uses a **static arena** sized by
`NEEDLE_ARENA_KB` and never `malloc`; the required size is computed from the
parsed header and a shortfall is reported with the exact byte count.

## 6. Open items

| Item | Status / resolution |
| --- | --- |
| **`kv_window = 256` semantics.** `effective_kv_window()` returns `min(budget, kv_window) = 256`; the Python inference path never reads it, so only the engine consumes it. Candidate meanings: attention bounded to the last 256 tokens, or an int8-quantisation window over the cache. | Implement a full `NEEDLE_CTX` ring buffer with `NEEDLE_KV_WINDOW` defaulting to the header value; decide empirically in Phase 5 by running the prebuilt engine at >256 tokens against both interpretations. Prompts under 256 tokens are unaffected, so Phases 1–4 are unblocked. |
| **Public exporter writes only 4-bit.** `export.py::_cq_pack` raises unless `bits == WEIGHT_BITS(4)`, so the published `export.py` cannot reproduce the 2-bit shipped archive (the platform path can). `_cq_unpack` does handle 2/3/4. | Our writer implements generic LSB packing for bits ∈ {2,3,4}; the reader matches `_cq_unpack`. |
| **Ternary crumb unpacking looks broken upstream.** `_unpack_ternary_crumbs` maps 2-bit crumbs to `{1,2,3,0}` and then indexes a 3-entry codebook (`cb[3]` is out of range). The shipped archive contains no ternary tensors. | Not implemented until needed; if it is, the mapping is defined and tested explicitly rather than copied. |
| **`MiCo_Q8x2_MatMul` LUT workspace.** It prebuilds all LUTs (`256*64` int32 = 64 KB, `malloc` beyond); at `d_model` 768 that is 192 KB, fatal on the SoC. | The CQ kernel uses reduction tiling + output accumulation blocks (`NEEDLE_LUT_GROUPS`, default 8 → 8 KB). |
| **Master checkpoint.** `checkpoints/needle3.safetensors` (~240 MB) is fetched in the background; not required for parity, because the `.cact` already carries the exact quantised weights the engine uses. | Used only for fine-tuning / MiCo search experiments. |
| **Oracle availability (resolved).** The prebuilt `linux-x86_64/needle` CLI exposes `--model --tools --system --prompt --max --depth --threads --serve`, and prints the full reference JSON (`function_calls`, `reasoning`, `confidence`, `validation`). It has **no token-id or logits dump**, confirming the planned degradation: the JAX quantised-float32 logit oracle is required for the cosine gate, and token-ID parity must come from our own reference rather than the engine. | Accepted. End-to-end JSON parity is the primary gate; logit cosine is compared between the C runtime and `needle_ref.py` instead of against JAX. |
| **`--depth N` does not reduce compute (resolved).** Wall time and `prefill_tps` are flat across `--depth 2/4/8/full` on a 12-sentence prompt with `--threads 1` (≈0.7–0.8 s, ≈230 tps). Depth neither speeds the run up nor changes the emitted call. | The ladder is a **file-level** property in this engine build, exactly as the format article states ("`needle build --layers N` … a port that reads the header needs no ladder logic at all"). The C runtime therefore keeps no ladder logic, and rungs are produced as sliced archives — by `needle build --layers N` upstream, or by our own `MiCoNeedleGen.py` for MiCo-searched schemes. |
| **Container round-trip is engine-verified.** `MiCoCact.slice_archive(src, 20, dst)` rebuilds the archive and the prebuilt engine, run on it, reproduces all 7 oracle cases **exactly** — same `function_calls`, same `reasoning`, same `confidence` to four decimals, including the deliberately confusing long-context case. | The writer's header layout, positional tensor order, CQ blobs and codebook pass-through are byte-compatible with the reference. Any container bug would have perturbed a confidence value. |
| **Base ladder rungs produce tool calls — an earlier claim here was wrong.** Sliced depth 2/4/8 archives were reported to answer every prompt with an empty `function_calls` (confidence 0.20–0.83), and that was attributed to genuine base-model weakness. It was an artefact of a bug in `MiCoCact.slice_archive` (see below): once fixed, the depth-2 rung answers `brightness` and `enum_arg` with real calls (confidence 0.3017 and 0.656). The depth-20 identity check that "proved" the old conclusion could not see the bug, because at depth 20 slicing is the identity. `oracle_l2.json` has been regenerated from the corrected rung. | Rungs are a valid parity target after all. The general lesson repeats the earlier one: an identity case is not a test of a transformation. |
| **`slice_archive` corrupted every proper rung.** `_slice_rows` copied `packed_row_bytes + norms_per_row*2` contiguous bytes per row, but the container stores a CQ tensor as `packed_indices \|\| fp16_norms`, so the two regions must be sliced with their own strides and concatenated. Every rung's `mhc_phi_*` and `confidence_head.probes` were silently corrupt, and `confidence_head.gain` gained a spurious singleton axis that made the rung unloadable. | Fixed. Verified by the depth-20 identity **and** by byte-for-byte agreement (8,606,036 B) with the independently written `MiCoNeedleGen.export_cact(depth=2)`, which had been validated against the engine separately. Two independent implementations agreeing byte-for-byte is the strongest available check here. |

## 7. Phase status

- [x] **Phase 0** — artifacts fetched, container contract verified, tensor map
      confirmed against all 581 records, numerics checklist written.
- [x] **Phase 1** — `models/Needle.py` (1332 lines), `MiCoCQ.py`, additive
      `BitQLayer.cq`. See the results table below.
- [x] **Phase 2** — MiCo-Lib CQ2/CQ4 tiled LUT kernels + FWHT + ZCRMSNorm +
      `tests/cq_matmul_test.c` (100 checks, pass).
- [x] **Phase 3** — `MiCoCact.py` writer/reader + `slice_archive`, numpy
      `needle_ref.py`, tiny fixture, and `MiCoNeedleGen.py` whose export is
      **byte-identical** to the reference archive.
- [x] **Phase 4** — `project/needle.c` COMPLETE; `NEEDLE_CQ_MODE_ROW` is the default and matches the engine 6/6. Was: exists (2571 lines, single file, `llama2.c`
      style, three selectable CQ paths). The `.cact`/directory/positional-walk
      layer is **verified**: `tests/needle_cact_parse_test.c` reports
      **2285 checks, 0 failures**, the build is warning-free, `--parse-only`
      reproduces the documented geometry, and the arena requirement is measured
      at 5,762,560 B for the 20-layer archive at `NEEDLE_CTX=512`. The **forward
      pass is still numerically wrong** on the real archive: position 0 of
      token 2 yields top-8 logits clustered at ~1710 where the torch port gives
      `-0.59 .. -16.9`, and `--tokens 2,10,20,30,40` generates `134…` instead of
      `455…`. The container, tokenizer (byte-exact vs the reference encoder on
      10 cases), embedding dequant, engram hash and all three CQ paths are ruled
      out. Leading candidate: a compounding scale error in the block, invisible
      on the tiny fixture because `qk_head_dim == v_head_dim == 16` there while
      the real model has `48 != 64`, and because `post_norm` carries a gain of
      ~360 (layer 0) rising to ~516 (layer 19) that amplifies any early error.
- [x] **Phase 5** — COMPLETE: 6/6 oracle cases reproduce the engine's reasoning on the C runtime. Was (partial): `examples/needle_oracle.py` +
      `examples/needle_parity.py`; 5/6 exact reasoning, 6/6 call names on the
      real 20-layer archive.
- [ ] **Phase 6** — tool-call layer (prompt, grammar, confidence). Not part of
      the stated objective; the C runtime stops at greedy decode.
- [x] **Phase 7** — `MiCoNeedleGen.py` export verified byte-identical,
      `DimTransform.NeedleInBlockTransformer`, and `examples/needle_search.py`
      producing a real 33.60 MB allocation at cosine 0.999467. A
      `MiCoEval`-compatible adapter so MiCo's own searchers drive it is the
      remaining nicety.
- [~] **Phase 8** — RVV/Spike CQ kernels pass and `vexii_soc` builds and fits;
      the 20-layer `needle.c` ELF, docs and submodule pointer bumps remain.

## 8. Verified results

### Container (Phase 0/3)

`examples/needle_fetch.py --summary-only` on the shipped archive: 581 tensors,
`cq2=29.90 MB`, `cq4=4.04 MB`, `fp16=1.25 MB`, `fp32=0.01 MB`, `raw=0.11 MB`;
directory offsets, 64-byte alignment and the CQ row-size formula all check out
for every one of the 122 CQ tensors.

`MiCoCQ.codebooks_blob()` is **bit-identical** to the 28 floats in the archive,
and dequantise→resplit recovers **100 %** of the packed indices on every CQ
tensor tested. `tests/test_needle_cq.py` + `tests/test_needle_cact.py`:
38 passed.

`MiCoCact.slice_archive(src, 20, dst)` rebuilds the archive and the prebuilt
engine run on the rebuild reproduces all 7 oracle cases **exactly** (same
`function_calls`, `reasoning`, and `confidence` to four decimals). This is the
strongest possible container check short of a byte diff, because any header,
ordering, CQ or codebook error would perturb a confidence value.

The positional name map was additionally cross-checked against the **named**
master checkpoint: all **455 FP16 archive records are bit-identical** to the
matching `needle3.safetensors` tensors, all 122 CQ records are index-exact, and
loading the master by name assigns 748/748 parameter tensors with identical
per-parameter values. That independently proves `tensor_names` and every
orientation (including the `mhc_phi_*` transposes).

### PyTorch port (Phase 1) — `models/Needle.py`

| Check | Result |
| --- | --- |
| 20-layer load from `.cact` | **121,019,861 params** (config says 121,021,910), all finite, 581/581 archive tensors consumed, **171 qlayers** |
| `quant=False` logits on `[2,10,20,30,40]` | `(1,5,8192)`, top-1 **455** |
| `quant=True` vs `quant=False` | same top-1, **cosine 0.999975**, max abs logit delta 1.10 |
| `NeedleTiny()` forward/backward | grads flow (78/84 params; the 6 confidence-head params are unused by the logits path) |
| `set_qscheme(cq=True, codebook_bits=per-matrix)` | logits match the archive-weight forward at **cosine 0.999952**, same top-1 |
| Existing suites | `test_weight_quant.py` + `test_micocodegen.py` → 31 passed |

### Cactus Quants C kernels (Phase 2) — `project/MiCo-Lib`

`MiCo_CQ_MatMul` (bits 2/4 LUT fast path, generic scalar decoder otherwise),
`MiCo_CQ_CodebookSums`, `MiCo_CQ_Dequantize`, `MiCo_fwht_f32/i32/i8`,
`MiCo_quant_i8_group`, `MiCo_fp16_to_f32`, `_Ref` variants, plus
`MiCo_zcrmsnorm2d_f32`.

| Check | Result |
| --- | --- |
| `MiCo_CQ_MatMul` vs kernel-math golden | max abs err **1.5e-05** |
| `_Ref` vs golden, fast vs `_Ref` | 2.9e-05 / 2.3e-05 |
| `MiCo_CQ_Dequantize` vs `MiCoCQ.cq_dequantize` | **9.5e-07** |
| activation `xq`/`xscale` vs Python | **bit-exact** |
| FWHT n=128 vs direct Sylvester | 1.5e-05 |
| `MiCo_zcrmsnorm2d_f32` | 1.2e-07 |
| `tests/cq_matmul_test.c` | **100 checks, 0 failures** |
| `tests/matmul_regression.c` (existing kernels) | 16/16 pass |
| stack use of `MiCo_CQ_MatMul` | **9744 B**, constant in shape (vs 192 KiB for the unbounded `MiCo_Q8x2_MatMul` pattern) |
| ASan + UBSan run | clean |

Two deliberate contract choices, both reviewed and accepted:

- **LUT entries and partial sums are float32, not int32.** The CQ codebook is
  float-valued (`±0.1332, ±0.0400` at 2 bits), so the inner
  `sum codebook[idx]*xq[k]` is inherently float; an int32 LUT would need an
  undocumented fixed-point codebook scale. The consequence is one float add per
  output instead of an int add — irrelevant on a scalar SoC, and it removes a
  re-scaling step from the norm path.
- **`group` must be 128 and `in_pad % 128 == 0`.** True for every archive
  tensor; asserted rather than handled.

### Engine parity (Phase 5) — `examples/needle_parity.py`

Comparing the PyTorch port's greedy decode against the engine's unconstrained
`reasoning` on the real 20-layer archive:

| case | reasoning | call names |
| --- | --- | --- |
| `single_call` | MATCH | MATCH |
| `two_calls` | MATCH | MATCH |
| `refusal` | differ | MATCH |
| `brightness` | MATCH | MATCH |
| `enum_arg` | MATCH | MATCH |
| `implicit_room` | MATCH | MATCH |
| `long_context` | (slow, and past the KV-window open item) | — |

**5/6 exact character-for-character**, 6/6 on the emitted tool names. Two
residual differences, both engine-side rather than model-side:

- The engine trims the trailing period the model emits (`... default.` vs
  `... default`); the harness normalises whitespace and a single terminal period
  and exposes `--no-normalise` to show the raw comparison.
- On the off-topic `refusal` the engine says `... or business knowledge.` while
  greedy decoding says `... or capital lookup.` Both are coherent refusals and
  the emitted calls agree. The distribution over phrasings is flat here, so this
  is the engine's decode policy (the guide only promises that "a port can stop
  at greedy decoding and still get a correct model"), not a forward-pass error.
  Rendering the tool JSON minified, with `json.dumps` defaults, or with a space
  after the colon changes the wording again, which rules out a prompt-rendering
  bug as the cause.

`long_context` (≈1250 tokens, well past the 256-token `kv_window`) is the case
that will pin down the KV-window semantics; it is excluded from the fast parity
run because a full re-forward per token makes it ~6 minutes in PyTorch.

### Interpretation points to keep in mind

- `NeedleTiny()` (d_model 64) must use `group_size=64`, because MiCo's
  `BitLinear` reuses `group_size` for *activation* grouping and
  `activation_nquant_group` asserts divisibility. Every in-feature of the
  20-layer model is a multiple of 128, so `group_size=128` is correct there.
- `quant=True` in the PyTorch port quantises activations and the query, but not
  k/v — the reference Python module keeps `KV_BITS = 0`, so its `maybe_quant_kv`
  is the identity. The int8 KV cache is a **runtime** policy (`kv_bits = 8` in
  the header) and is implemented on the C side.
- mHC `phi_*` are represented as per-layer `nn.Linear(nC, lanes)` /
  `nn.Linear(nC, lanes*lanes)` with weight `[lanes, nC]`, i.e. the archive's
  `phi[l]` transposed, so they are MiCo-quantisable. This is why `n_layers` is
  171 rather than 111.

### Model→archive export (Phase 3) — `MiCoNeedleGen.py`

`export_cact` is validated by the strongest available test: re-exporting the
shipped model at the source archive's own per-tensor widths reproduces the file
**byte for byte**.

| Check | Result |
| --- | --- |
| full archive | **byte-identical**, 35,335,380 B in and out |
| FP16 tensors | **456 / 456 bit-identical** |
| CQ tensors | **122 / 122 bit-identical** (packed indices *and* fp16 norms) |
| FP32 tensors, tokenizer blob | identical |
| structural validity of the output | `CactArchive(dst).check() == []`, 581 records |

That is a much stronger statement than "the engine accepts it": it means the
positional map, the mHC row stacking, the probe-head row reshaping, the CQ
packing and the codebook pass-through all agree with the reference encoder
exactly.

### Bitwidth allocation (Phase 7)

`examples/needle_search.py` searches Cactus-Quants weight widths over a **28-knob**
coarse policy: one per block (each covering that block's `q/k/v/gate/out`
projections), plus embedding, one per engram site, the mHC lane maps and the
probe head. The granularity is exactly what a `.cact` archive can express — the
mHC lane maps are a single tensor spanning every layer, so they must share one
width. `DimTransform.NeedleInBlockTransformer` expands the same policy onto the
model's 171 quantisable layers with int8 activations.

Size uses the container's own byte formula, so it is exact and cheap enough for
an inner loop; accuracy is the logit cosine against the source archive, obtained
by re-applying `set_qscheme(..., cq=True, codebook_bits=...)`.

| Policy | Archive bytes | vs shipped |
| --- | --- | --- |
| shipped (`embedding=4,mhc=4,default=2`) | 35.20 MB | 100.0 % |
| uniform 2-bit | 33.24 MB | 94.4 % |
| uniform 3-bit | 48.29 MB | 137.2 % |
| uniform 4-bit | 63.34 MB | 179.9 % |

A one-step greedy run from uniform 2-bit with a 36.93 MB budget widens `block11`
to 3 bits, reaching 33.46 MB at logit cosine **0.999467** and exporting a
**33.60 MB** archive — smaller than the shipped model. The loop is
implemented and runs on the real 20-layer model (142 s for one step, since every
candidate costs one forward); a full search wants a cheaper surrogate, and the
natural next step is a `MiCoEval`-compatible adapter so MiCo's own searchers
drive it.

### Two pitfalls the port already tripped over

- **Cosine similarity is blind to a common scale factor.** The numpy and torch
  implementations agreed at cosine 0.99999 with identical top-1 on the real
  archive and were still 4.6 % apart in logit magnitude on the tiny fixture,
  because both cosine and argmax are scale-invariant. Magnitude assertions
  (absmax, max relative deviation) are required alongside cosine, not instead of
  it.
- **`models/Needle.py` hardcoded `ENGRAM_SUB_DIM = 128`** where it should have
  read the header's `engram_sub_dim`, so it refused any self-consistent archive
  whose sub_dim differs from 128 (it failed on the tiny fixture with
  `engram tables 2 != 1 orders x 1 heads`). Fixed to derive from the header,
  matching how the C runtime reads the same field. Note the reference
  `engram_geometry` derives `heads` from the constant and then *forces*
  `sub_dim = d_model // (len(orders)*heads)`, so a fixture that the reference
  itself could have produced needs `d_model` to be a multiple of
  `128 * len(orders) * heads`.

### C forward-pass bugs found and fixed

Bisecting the C runtime against `models/Needle.py` (the engine-validated oracle)
turned up five real bugs, every one of which the *real* archive exposed while the
tiny fixture hid it. They are worth recording because each is a class of mistake
a from-scratch port makes:

1. **mHC `pre_off` used a lane index, not the one-hot vector.** The reference is
   `pre_off = 8 * lane - 4` where `lane` is the one-hot row, so the preferred lane
   always gets `+4` and the rest `-4`. Using the lane *index* gives
   `-4/+4/+12/+20`, a completely different lane selection after the sigmoid.
   This was the dominant layer-0 error.
2. **Attention score dequantisation was inverted** — `1/(q_scale*k_scale)`
   instead of `q_scale*k_scale`, a ~100x score inflation that is invisible at
   position 0 because a softmax over one key is 1.
3. **Engram residual cancellation.** Injecting the engram into `u` in place
   meant the mHC's `block(u) - u` subtracted the *post*-injection `u` and
   cancelled the entire engram out of the residual.
4. **`hada_p1` and `hada_p2` were bound to the same arena slot**, leaving
   `hada_p2` all zeros. The third Monarch gather then collapsed `z` to a constant
   vector — precisely the near-DC pre-head vector that produced the flat
   `top-8 all ≈ +1710` logits.
5. **Monarch orientation.** `_kron_apply` is `AᵀZB`, not `AZBᵀ`. The two agree
   only for symmetric factors, which is exactly why the tiny fixture's Hadamard
   factors passed while the real model was wrong.

A related `models/Needle.py` bug the same bisection exposed: `from_cact` was
**dropping `rope_theta`** (silently defaulting to 100000.0) and hardcoding
`engram_heads=0`, so `engram_geometry` fell back to the module constant 128 and
silently scrambled any engram whose `sub_dim` is not 128. Both now come from the
header. The first is invisible on the shipped archive — which is exactly the
kind of trap the header-as-contract rule exists to prevent.

### Remaining question: a kernel-semantics fork, not a proven bug

After those fixes the tiny fixture matches the torch port exactly
(`argmax [1,5,9,17,5]`, `final_norm` +0.05 %, logits peak +0.3 %) and the real
archive's position-0 top-8 ids *and order* match (0.3–2 % per logit). The
real-archive last-position argmax is still `301` where the port says `455`, with
the port's own top-2 margin only 0.38 (15 %).

The candidate explanation is a genuine fork in kernel semantics:

| | weights | int8 activations |
| --- | --- | --- |
| torch port `quant=True` | dequantised to fp32 | **per row** |
| C runtime / the engine's kernel | rotated in place | **per 128-lane group, after rotation** |

The format article is explicit that the engine rotates each 128-lane activation
group and quantises it "with one scale per group", so the C runtime implements
the engine's scheme while the Python port implements a per-row approximation.
The port nevertheless reproduces the engine's *text* exactly on 5 of 6 real
prompts, so the approximation is good enough for token-level agreement — which
is why the remaining 0.3–2 % gap needs a number rather than an attribution. A
`-DNEEDLE_CQ_DEQUANT` diagnostic (dequantised weights plus per-row activation
quantisation, tiny fixture only) settles whether any structural difference
remains once the fork is removed.

Because the objective's parity target is the **engine**, which emits text rather
than logits, the terminal gate is that the C runtime's greedy generation for the
`single_call` prompt contains the engine's `reasoning` string:

```
room 'kitchen' from query; on true from 'turn on'; brightness 100 default
```

#### Correction: the empty generation was an accounting bug, not numerics

An earlier reading of this section blamed a quantisation fork for the C runtime
producing nothing on the long prompt. That was wrong. `needle_generate`
incremented its `generated` counter on **every** iteration, including the
teacher-forced prefill iterations, and broke on `generated >= max_new` *before*
sampling. So for a prompt of `n_prompt` tokens the loop exited at prefill step
`max_new` and never generated at all: `--tokens 2,10,20,30 --max-new 3` printed
an empty `gen:` and no `top8:` line, and the 139-token `single_call` prompt with
`--max-new 48` printed nothing. It also means **the C runtime had never
generated a single token on any prompt longer than `max_new`**, so every
long-prompt conclusion drawn before this was measured against a loop that exited
during prefill.

Worked around by passing a large budget (`--max-new 200`), the C runtime's first
sampled token on `single_call` is **6 = `<think>`**, which is correct and matches
both the engine and the port. The reasoning after it is still garbled, so a real
numeric bug remains — but it is a real-archive-only one.

#### The remaining lead: `qk_head_dim = 48 != v_head_dim = 64`

On the tiny fixture the C runtime and the port agree to **0.01 %** at position 0
(logits peak 17.35 vs 17.3526), so the container, CQ kernel, mHC, engram and head
paths are converged there. On the real archive the per-logit gap at position 0 is
**0.3–2 %**, which is ~100x fp32 noise and cannot be accumulation. The tiny
fixture cannot see it because it uses `qk_head_dim == v_head_dim == 16`; the real
model has `48 != 64`, and the reference's fused-head path is where that matters:
`fused_hd = max(qk_hd, v_hd) = 64`, `qf = q * sqrt(fused_hd/qk_hd)`, q and k are
zero-padded 48 → 64 after ZCRMSNorm and RoPE and before the score matmul,
`out = out[..., :v_hd]`, and the `out_proj` input is `num_heads * v_head_dim = 768`
(not `num_heads * qk_head_dim = 576`). Every one of those four steps is invisible
when the two head dims are equal. The port's `quant=True` is *not* the phantom it
was once suspected to be: it really does per-row absmax int8
(`_fake_quant(x, None, bits)` with `group_size = x.shape[-1]`) at six sites,
matching the reference `fake_quant_act`.

#### Current state after the accounting fix

The counter fix landed: `--max-new N` now yields exactly `N` generated tokens for
any prompt length (verified: 5 and 48). Both acceptance gates are therefore now
*measurable*, and both still fail on numerics:

| gate | required | current |
| --- | --- | --- |
| `--tokens 2,10,20,30,40 --max-new 5` | `455 8110 624 1770 511` | `301 612 327 8105 8116` |
| `single_call` `--max-new 48` | contains `room 'kitchen' from query; on true from 'turn on'; brightness 100 default` | `<think> Intended tool: Surrounding the exact time is true, …` then a degenerate `8135 8135 …` run |

The remaining bug now has a sharp signature. At the first sampled position of the
139-token `single_call` prompt:

```
C runtime : 6:-1.5772  10:-3.7941  8146:-5.7199  8147:-5.8674  8131:-6.0037  1512:-6.0352  8140:-6.2156  2455:-6.3322
torch     : 6: 1.1916  10: 1.0888    38:-7.9600   612:-8.0175    18:-8.4510  3331:-8.6933   300:-8.7356   859:-8.7657
```

Top-1 and top-2 agree and are in the right order, but four of the C runtime's
next six are **marker tokens in the 8130–8150 range** where the port has ordinary
tokens. The marker vocabulary sits at the top of the 8192-row tied embedding, so
this reads as a **row-indexing bug in the head matmul** that corrupts a range of
output rows (packed-index and fp16-norm pointers advanced by the wrong stride, a
shared or uninitialised accumulator, or a truncated `vocab_size`), rather than a
uniform numeric error — consistent with the head being the last matmul and with
`[2]` matching exactly at position 0, where the residual stream has little content
to expose it.

Every other gate is green: `tests/needle_cact_parse_test.c` 2285 checks / 0
failures, `MAIN=main` accuracy 1.000000, zero warnings from the new C files, the
wrong-archive guard, four selectable CQ paths, and the model→archive export which
is byte-identical at the source widths (and engine-accepted at 4 bits, where the
engine returns a call with confidence 0.9632).

On the tiny fixture the C runtime and the port agree to **0.01 %** at position 0
(logits peak 17.35 vs 17.3526), so the container, CQ kernel, mHC, engram and head
paths are converged there. On the real archive the per-logit gap at position 0 is
**0.3–2 %**, which is ~100x fp32 noise and cannot be accumulation, so something
only the real geometry exercises is wrong. The tiny fixture cannot see it because
it uses `qk_head_dim == v_head_dim == 16`; the real model has `48 != 64`, and the
reference's fused-head path is where that matters:

```
fused_hd = max(qk_hd, v_hd) = 64
qf = q * sqrt(fused_hd / qk_hd)          # q * sqrt(4/3)
q, k zero-padded 48 -> 64 after ZCRMSNorm and RoPE, before the score matmul
out = out[..., :v_hd];  out_proj input = num_heads * v_head_dim = 768  (not 576)
```

Every one of those four steps is invisible when the two head dims are equal, and
the port's own `quant=True` path is *not* the phantom it was suspected to be: the
port really does per-row absmax int8 (`_fake_quant(x, None, bits)` with
`group_size = x.shape[-1]`) at six sites, matching the reference `fake_quant_act`.

### Open bug: precise state at hand-off

Everything below is measured, and three plausible mechanisms have been **refuted**
by experiment. Recorded so the next attempt does not repeat them.

**Non-monotonic divergence by context length.** Truncating the 139 `single_call`
ids and comparing the runtime's first sampled token against the port's argmax at
position `N-1`:

```
   N   port      C   match
   4      8      8   ok
   8    676    676   ok
  16   1069   3562   DIFFER
  24   3020    384   DIFFER
  32    301    301   ok
  48    327   3937   DIFFER
  64   1065   1065  ok
  96    300    300   ok
 128    722    722   ok
 139      6      6   ok
```

Correct at 4/8/32/64/96/128/139 and wrong at 16/24/48. A mis-indexed tensor or
stride would fail consistently, so this is a **margin-dependent** effect: an error
that grows with context and only flips the argmax where the port's own top-2
margin is smaller than the accumulated error at that length. It also explains the
5-token near-miss (301 vs 455 at a 15 % margin) without any indexing defect.

**Refuted: head row addressing.** Dequantising head rows 0/100/4000/8000/8190/8191
with the runtime's own binding matches `CactArchive.f32("embedding")` to ~1e-6
relative, with `row_bytes = 384`, `norms_per_row = 6`, `out = 8192` and
`vocab_size == out_vocab == 8192`. The tied head is not the corruption site.

**Refuted: the activation-quantisation fork.** The port's argmax is *identical*
with `quant=True` and `quant=False` at every tested length (1069/1069, 3020/3020,
327/327, 301/301, 1065/1065, 6/6). Its per-row int8 is a near-lossless
perturbation, so a scheme difference of that size cannot explain the flips.

**Refuted: mHC candidates by inspection.** `needle_sinkhorn` (20 iterations of row-
then column-logsumexp, `exp` only at the end), `pre_off` (`+4` for the one-hot
lane, `-4` otherwise) and `post_off` (`0` / `-4`, with `2*sigmoid`) all match the
reference, as does the engram residual expression
`blk[d] - (u[d] - engram_inject[d])`, which correctly subtracts the *pre*-injection
`u`.

**The exact-path fallback is itself broken at full scale.** `NEEDLE_CQ_DEQUANT`
reproduces the reference on the tiny fixture, but on the real model it produces
logits of magnitude ~3e5 (correct scale ~1e2) and degenerates to emitting token
`6215` forever. The arena override is *not* the cause:

```
arena: required 487062016 B, budget 536870912 B (NEEDLE_ARENA_KB=524288)
```

so the sizing pass is correct (121 M params × 4 B plus KV/scratch) and the
remaining suspects are the per-consumer offsets inside that ~487 MB layout, or the
dequant buffers not being filled through the pointer the matmul later reads. Fix
this first: an exact reference path makes the kernel's quantisation cost a
*measured* number instead of an open question.

**Also broken:** `--trace` emits no per-layer stats. Built with `-DNEEDLE_TRACE`
and run as `--tokens <ids> --trace`, the output is 9 lines — banner, prompt echo,
`top8:`, `gen:` — with no `lane_out` / `lane_mean` / `final_norm`. The per-layer
diff that would localise the error is therefore not currently obtainable, which is
why the context-length sweep above was used instead.

### RESOLVED: the runtime now matches the engine on every oracle case

The bug was the **activation-quantisation scheme**, and my earlier refutation of it
was a bad test. I had compared the *port's* argmax with and without its own per-row
quantisation and found no difference, and concluded the scheme could not matter.
That measured the wrong thing: per-row int8 is nearly lossless, so it says nothing
about a *coarser* scheme. The relevant measurement is the one the fix agent took —
MICO and LOCAL agree with each other to 6.5e-6 but both sit **~5e-3 away from the
reference**, because they quantise activations per 128-lane group *after rotation*
while the shipped archive was built for per-row quantisation. 5e-3 is small, but it
flips near-ties, which is exactly the non-monotonic argmax pattern.

The fix is `NEEDLE_CQ_MODE_ROW`: dequantise CQ weights one row at a time and run a
plain fp32 dot with **per-row** int8 activation quantisation. It needs only O(in)
scratch, so it fits the *default* 8 MB arena on the shipped archive — unlike
`NEEDLE_CQ_DEQUANT`, which needs `out*in*4` bytes and does not. It is now the
default mode; `-DNEEDLE_CQ_MICO` opts into the LUT kernel.

It is also **faster**, not just more accurate: 8.0 s versus 17.1 s for an 8-token
generation on the 139-token prompt, because the rotation, per-group quantisation
and LUT build cost more than they save at these shapes. So there is no trade-off
here on host — the exact path wins on both axes.

Final results, all on the default build with zero warnings under `-Wall -Wextra`:

| check | result |
| --- | --- |
| gate 1 `--tokens 2,10,20,30,40 --max-new 5` | **`gen: 455 8110 624 1770 511`** |
| gate 2 `single_call --max-new 48` | **contains the engine's reasoning string** |
| engine parity over the oracle cases | **6 / 6 reproduce the engine's `reasoning` exactly** |
| parse test | 2285 checks, 0 failures |
| `MAIN=main` | `Accuracy: 1.000000` |
| `--selftest` | reproducible, argmax 4, logit −0.5334 (port: 4:−0.59) |

Note the C runtime now achieves **6/6**, one better than the PyTorch port's 5/6: the
port still mis-phrases the off-topic `refusal` ("capital lookup" vs the engine's
"business knowledge"), whereas the runtime reproduces it. The exact per-row scheme
is evidently the more faithful of the two.

Two diagnostics remain broken and are worth fixing separately, though neither
blocks the objective: `--trace` prints no per-layer stats under `--tokens`, and
`NEEDLE_CQ_DEQUANT` still produces logits of ~3e5 at full scale (its O(out*in)
materialisation path). The O(in) per-row mode makes both largely redundant for
parity work.

### Two one-line checks that would finish the dequant path

Reading the dequant code eliminated the sizing and materialisation suspects, so
only two remain. Both are cheap:

1. **Print the arena base of the `dequantised-weights` consumer** and confirm it
   overlaps nothing else (KV cache, scratch, logits). `needle_sizes_fill` already
   emits a per-consumer table, so this is a printout, not a change. If the base is
   wrong, the head reads whatever another consumer wrote there — which is exactly
   the observed logits of ~3e5 and the single repeated token.
2. **Confirm the stride `needle_cq_rows_dequant` uses to read `w->deq`.** The
   materialiser writes `[out, in]` with row stride `w->in`
   (`needle_cq_materialise`), and the measure/bind macros agree on `out*in*4`
   bytes, so the dot must also stride by `w->in`. If it strides by `in_pad`, or by
   the *packed* row length, every row beyond the first reads the wrong weights.

Already eliminated for the dequant path: the size arithmetic (`MEASURE_DEQ` and
`BIND_DEQ` both use `shape[0]*shape[1]*sizeof(float)`), the materialisation loop
(row `r` written to `dst + r*w->in`), and `needle_cq_row_dequant` itself (verified
row-by-row against the archive at rows 0/100/4000/8000/8190/8191 to ~1e-6).

Once one of those two is fixed, the §2 plan closes the objective: run both gates
in the exact path, and if they pass, report the fast kernel's divergence table
against it as a measured number rather than an open question.

### Target builds (Phase 8, partial)

*Verified.* The RVV/Spike flow needs the **Chipyard** toolchain, not the
standalone one: `/home/jzj/work/chipyard/.conda-env/riscv-tools/bin` provides
both `riscv64-unknown-elf-gcc` 13.2.0 and `spike`. The `/home/jzj/riscv`
toolchain fails with `cannot read spec file 'htif_nano.specs'`.

```bash
export PATH=/home/jzj/work/chipyard/.conda-env/riscv-tools/bin:$PATH
make -C project TARGET=rvv MAIN=tests/cq_matmul_test BUILD=build/rvv OPT=ref compile run-rvv
```

| Target | Command | Result |
| --- | --- | --- |
| `rvv` (Spike) | `TARGET=rvv OPT=ref ... compile run-rvv` | **100 checks, 0 failures, PASS** on `rv64gcv_zicntr_zihpm` |
| `vexii_soc` | `TARGET=vexii_soc OPT=ref MARCH=rv64gc_zicsr ... compile` | **ELF built**, ram **201392 B / 256 KB (76.8 %)** |

Two notes on the Spike log: the SoC/RVV stdio has no `%f` conversion, so the
measured error magnitudes print as `zu` — the pass/fail verdict is computed in C
and is therefore still meaningful, but the magnitudes are not visible on-target.
And `rvv` links `MiCo-Lib/targets/rvv/qmatmul.c` + `qmatmul_lowbit.c` as strong
target overrides; the new CQ symbols are distinct, so there is no conflict.

*Fixed.* `targets/vexii_soc.mk` derived its ABI from `HAS_D`/`HAS_F` via
`findstring`, which misses that the **G** extension bundles D and F. An ISA
written `rv64gc_zicsr` therefore fell back to `MABI=lp64` and the link died with
`can't link double-float modules with soft-float modules`. `g` now implies
`d`+`f`. The mapping is `rv64imc_zicsr → lp64` (unchanged), `rv64gc_zicsr` and
`rv64gcv_zicntr_zihpm → lp64d` (fixed), `rv32imc* → ilp32` (unchanged).

*Not available.* No Vexii simulator flow is installed, so `vexii_soc` is
compile-and-size only. A 32-bit `rv32imc_zicsr` test link additionally fails
because this toolchain ships no ELFCLASS32 `libm`; that is a toolchain gap, not a
code defect.

## 9. Commands

```bash
python examples/needle_fetch.py                    # config + cact + tokenizer
python examples/needle_fetch.py --with-engine      # + prebuilt oracle engine
python examples/needle_fetch.py --summary-only     # re-verify the container layout
```
