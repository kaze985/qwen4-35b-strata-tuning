# Qwen4-35B-A3B on a 16 GB Radeon: Strata tuning notes

Running a 35B MoE model on a **Radeon RX 9070 XT (16 GB)** under Strata's HIP backend,
tuned to **194 tok/s engine decode** (84–102 tok/s end-to-end) at **262K context** with
**image input** and **MTP speculative decoding**.

Everything below is measured on one machine, not extrapolated. Where a number came from a
different source it says so.

---

> **Correction, measured later.** An earlier revision of this note reported 194 tok/s as *the* figure.
> That number requires the engine to load a **~10.5 GiB RAM expert arena**. When less RAM is free the
> engine falls back to a **6.4 GiB** arena and the *same configuration* runs at **68 tok/s**.
> Both numbers are real; the arena, not the profile, is the dominant variable. See the section below.
## Target

| Item | Value |
|---|---|
| Decode (engine, decode-only) | **194 tok/s** average over 16 real prompts |
| Decode (end-to-end, 500-token answer) | **84–102 tok/s** |
| Prefill | ~810 tok/s |
| Context | 262,144 with elastic K/V |
| Vision | on (CPU reader, ~7 s per image) |
| Draft acceptance (MTP) | ~84–88% |

## Test platform

| | |
|---|---|
| GPU | AMD Radeon RX 9070 XT, 15.9 GiB (gfx1201), driver 32.0.32029.2010 |
| CPU | Ryzen 7 9800X3D, 8C/16T, AVX-512 |
| RAM | 2 x 16 GB DDR5-6000 (31.3 GB visible) |
| OS | Windows 11 |
| Engine | Strata 0.1.75.1, prebuilt Windows HIP package (archs gfx1200/gfx1201) |
| Model | Qwen4-35B-A3B abliterated, Unsloth UD-Q4_K_XL GGUF |
| Served by | `serve/server.py` from the Strata repo (the engine binary alone speaks a stdin/stdout protocol, not HTTP) |

---

## Pipeline

The engine wants a **trunk-view GGUF** plus a **pack**, not the raw Unsloth shards.

```
# 1. trunk40: split merged tensors, drop the MTP block and the PLE table
python terminal/tools/qwen4_split_gguf.py ^
  --gguf <shard1>.gguf --out qwen4-35b-a3b-trunk40.gguf

# 2. pack: dense tensors + tokenizer
python terminal/tools/iq_pack.py ^
  --gguf qwen4-35b-a3b-trunk40.gguf --out packs/qwen4-q4kx --compat-bf16

# 3. MTP runtime pack — from the SAME shard1, no extra download
python terminal/tools/qwen4_mtp_rt.py ^
  --gguf <shard1>.gguf --out mtp-rt-iq4nl --experts iq4_nl

# 4. expert profile (see below — this is the big one)
python terminal/tools/make_profile.py <traces.bin> --no-base ^
  --n-layer 40 --n-expert 256 --out expert-profile-hot.bin
```

Shard 2 (the 10.7 GiB PLE / n-gram table) is passed straight through as `--ple-gguf` and
**stays on the SSD** — it is read per token by row, so it does not need to be resident.

---

## The six things that mattered

### 1. Train the expert profile on your own traffic — 2x

The default profile is a **uniform** 40x256 ranking. Your traffic is not uniform: a Java
backend question keeps routing to the same experts. Uniform ranking puts *those* experts
outside the VRAM cache, so they get re-read from SSD every round.

Captured routing from 16 realistic prompts (Java / Vue / Linux ops) with
`--dump-routing` while serving, then rebuilt the ranking:

| | SSD expert reads (16 requests) | Bytes read | Engine decode |
|---|---:|---:|---:|
| Uniform profile | 23,967 blobs | 49.7 GB | 95.0 tok/s |
| **Trace-trained** | **3,641 blobs** | **16.6 GB** | **194.0 tok/s** |

Note the draft acceptance rate got *worse* (87.5% -> 83.8%), so the gain is **not** from
speculation. It is purely the expert cache feeding from the right ranks.

Total cost: 16 prompts, ~40 s of serving, one `make_profile.py` call.

### 2. MTP works, and it is already inside your shard 1 — +39%

The engine docs (`docs/QWEN4_35B.md` section 5) say MTP drafting is "not yet" supported for
Qwen4. That page describes engine 0.1.73. On 0.1.75.1 it works.

You do **not** need to download the standalone MTP sidecar: the abliterated shard 1 still
carries the `blk.40` MTP block (the trunk split just leaves it out).
`qwen4_mtp_rt.py` turns it into a 432 MB + 65 MB runtime pack in ~50 s.

| generate-mode, 512 new tokens | Decode |
|---|---:|
| `--spec 2`, no MTP | 38.8 tok/s |
| `--spec 2` + MTP | **53.9 tok/s** |

Acceptance 87.6%, 1.89 tokens per verify round, 1.4 ms/round drafting cost.

### 3. `STRATA_ARENA_PIN_GIB` — the difference between "works" and "randomly crashes"

Symptom: the server sometimes died during startup with

```
strata serve: verify: mapped staging allocation failed [pinned-memory-exhausted]
Hip error: 'unspecified launch failure'(719)
```

The engine sizes the RAM expert arena from *currently free RAM*. On an idle 32 GB box it
grabs the full 19.92 GiB and exhausts Windows' page-locked budget. It is non-deterministic:
the same config started 1 time in 5.

Fix: cap the pinned portion, as the engine's own error message suggests.

```json
"env": { "STRATA_ARENA_PIN_GIB": "6" }
```

With this the arena still loads (19.92 GiB) but only 6 GiB is page-locked, and startup is
stable. **Removing this line brings the crash back.**

### 4. Do not lower `--vram-reserve-mib` on AMD

Tempting: more VRAM for expert slots. Reality on WDDM/gfx12:

| `--vram-reserve-mib` | Expert slots | Decode |
|---|---:|---:|
| default (2560) | ~3,468 | 95–194 tok/s |
| 1280 | 4,123 | **59 / 79 / 58 tok/s** |

More slots, far slower — the driver starts paging VRAM to host RAM. Keep the default.
(The widely-shared 8 GB/80 tok/s guide uses 384; that is an NVIDIA card and does not transfer.)

### 5. `--spec 2` is the sweet spot

| MTP window | Decode |
|---|---:|
| `--spec 2` | 55–85 tok/s |
| `--spec 3` | 46 / 61 / 45 tok/s |

A wider window costs more verification than it earns on natural text.

### 6. Vision is nearly free — once the arena fits

| | Decode |
|---|---:|
| Text only | 96–103 tok/s |
| With vision | 94–108 tok/s |

The CPU image reader costs 0.84 GB of RAM and needs no VRAM. Earlier measurements showed
vision as "30 tok/s slower" — that was not the encoder, it was the smaller RAM arena it
forced (page-locked / commit pressure). Once `STRATA_ARENA_PIN_GIB` was set, both modes
load the full arena and the gap disappeared.

---

## Context: cheaper than you expect

Only **10 of 40 layers are full-attention** (2 KV heads x 256), so the KV cache is tiny at
int8, **10,560 bytes per token**:

| Context | int8 | q4_0 |
|---|---:|---:|
| 32K | 0.32 GiB | 0.18 GiB |
| 128K | 1.29 GiB | 0.70 GiB |
| 256K | 2.6 GiB | 1.4 GiB |
| 1M | 10.3 GiB | 6.0 GiB |

With `--kv-grow` the cache only occupies VRAM for cells a request actually reaches
(0.21 GiB at start for a 262K config) and borrows room from the expert cache as it grows.

Verified by needle tests: 5,522 tokens and **25,263 tokens** both recalled correctly.

---

## Quality: what a smaller quant would cost

If you are tempted to shrink the quant to make the arena fit entirely in RAM/VRAM,
here is Strata's own measurement (Q8_0 as reference, 4,995 positions, HIP):

| Quant | Same top token | Mean KL | KL p99 | Perplexity |
|---|---:|---:|---:|---:|
| UD-Q6_K_XL | 94.61% | 0.033 | 0.494 | 4.020 |
| UD-Q5_K_XL | 94.55% | 0.038 | 0.636 | 4.024 |
| **UD-Q4_K_XL** | **93.09%** | **0.056** | **0.829** | **4.068** |
| UD-IQ4_XS | 88.91% | 0.101 | 1.596 | 4.120 |
| IQ3_S | 87.69% | 0.144 | 1.975 | 4.097 |

Dropping Q4_K_XL -> IQ4_XS costs 4.2 points of top-token agreement and roughly doubles KL.
With the profile fix already delivering 2x, that trade is not worth it.

---

## The RAM arena decides everything

The engine sizes the in-RAM expert arena from **free RAM at launch**, not from a config value. On a 32 GB
box that is the single largest factor in decode speed — bigger than any flag, and bigger than the expert
profile.

| RAM arena | SSD expert reads (16 requests) | Engine decode |
|---:|---:|---:|
| ~10.5 GiB | 3,641 blobs / 16.6 GB | **194 tok/s** |
| 6.4 GiB | 26,143 blobs / 70.5 GB | **68 tok/s** |

Same model, same profile, same flags. The 2.9x gap is entirely how much of the expert set is resident.
Practical consequence: **close other applications before starting.** Browsers and chat clients holding a
few GB are the difference between 68 and 194 tok/s.

This is also why the profile A/B above is valid: both arms of that comparison ran at ~10.5 GiB.

## Switched to UD-IQ4_XS (2026-12-09)

This note started on UD-Q4_K_XL. We moved to **UD-IQ4_XS** — not because a smaller quant is
faster per token, but because its expert arena actually fits.

| | UD-Q4_K_XL | UD-IQ4_XS |
|---|---:|---:|
| trunk40 size | 22.47 GB | 18.55 GB |
| RAM expert arena | 19.92 GiB | **16.25 GiB** |
| Deployable with ~19 GB free RAM | no -> file fallback, **68 tok/s** | **yes -> ~260 tok/s** |
| Decode when the full arena fits | ~150-194 tok/s (single runs) | **~260 tok/s** (repeatable) |
| VRAM expert slots | ~3,468 | ~4,220 |

Read the middle row: when both fit, they are the same speed. The difference is that a 32 GB
machine often has ~19 GB free but rarely 20+, so IQ4_XS reaches the fast path in normal use
while Q4_K_XL silently falls back.

### The IQ4_XS gotcha: 2288 fragmented pinned regions

Carrying Q4_K_XL's `STRATA_ARENA_PIN_GIB=6` over to IQ4_XS makes startup **hang** at
`capturing the 1-token window`, with this in the engine log:

```
expert arena: locked 10499 MiB in 2288 regions   <- hangs
expert arena: locked 14597 MiB in 629 regions    <- starts fine
```

IQ4_NL's grouped quantization splits the arena into thousands of lock ranges. Dropping the pin
cap to **2 GiB** gives 629 ranges and reliable startup. Steady state was confirmed over three separate passes (262.5 / 262.2 / 259.7 tok/s). An earlier single measurement of 151.9 tok/s on this same quant was an environmental outlier, not the MTP. End-to-end with vision on: 116-127 tok/s vs a stale 104–114 tok/s.

### New MTP head on IQ4_XS: no gain (balanced samples)

The 0.2.29 notes claim +6.8 to +13% for the new draft layer on AMD cards. Measured here with
32 requests per arm (two to three full passes of the same corpus, identical config otherwise):

| Draft head | Per-pass decode | Overall | Draft acceptance |
|---|---|---:|---:|
| Original (`mtp-rt-iq4nl`, production) | 260.9 / 265.7 tok/s | **263.3 tok/s** | **83.2%** |
| New 2026-12-07 (`mtp-rt-iq4xs`) | 262.5 / 262.2 tok/s | 262.3 tok/s | 81.4% |

+0.4% is inside the noise of this box (single measurements have ranged 68-260 tok/s depending on
memory state). Not reproducible here — which is **not** the same as the claim being false:

- those numbers ship with **engine 0.1.77, NVIDIA only**. AMD's newest published HIP engine is
  0.1.75.1 (the 0.2.29 feed lists HIP packages at 0.1.73), so the exact combination cannot be reproduced here;
- the AMD rows in their table are GSQ-RCO IQ2_S/IQ3_XXS/IQ3_S, Compact and Ultra - not UD-IQ4_XS
  on an abliterated base;
- they use the head natively via Control; we re-quantize it to IQ4_NL with `qwen4_mtp_rt.py`.

Our acceptance is *lower* with the new head, which fits the earlier finding that it simply predicts
this particular base less well.

**Current default: the new head.** Since the two are performance-equivalent here, we run the new
weights so that an AMD engine with the 0.1.77 MTP path costs nothing to adopt later. Rollback is one
line: point `--mtp` back at `mtp-rt-iq4nl` (kept on disk) if you would rather have the extra 1.8
points of acceptance.
Quality cost, from Strata's own QUANTS table below: top-token agreement 93.09% -> 88.91%,
mean KL 0.056 -> 0.101. For code and ops work the difference is not noticeable in practice.
## The new MTP draft head (Qwen 2026-12-07): worse here, in both forms

Strata 0.2.29 ships a new Qwen MTP draft layer and reports +6.8 to +13% on AMD cards. Qwen updated the
official draft head on 2026-12-07. We measured **three** draft heads against the same 16-prompt corpus.

Draft acceptance is the arena-independent metric (it depends only on how well the head predicts the
target model), so it is the one to compare:

| Draft head | Draft acceptance | Decode | RAM arena in that run |
|---|---:|---:|---:|
| **Original (baked into our shard 1)** | **86.1%** | 68.1 tok/s | 6.41 GiB |
| New official, standalone `MTP/mtp-...-Q8_0.gguf` (1.9 GB) | 81.0% | 68.0 tok/s | 6.44 GiB |
| New official, patched into our abliterated shard via `BPDELTA1` | 81.3% | 150.8 tok/s | 10.07 GiB |

The decode column is **not** comparable across those rows: it tracks the RAM arena, not the draft head.
Read the acceptance column. Both new heads land around 81%, the original at 86% — the original predicts
our base better.

The third row used the abliterated author's own patch (`SC117/...-UD-GGUF/mtp_patch/`), which rewrites
`blk.40.*` in shard 1 with the 2026-12-07 weights while keeping the abliterated base. It applies cleanly
(`--dry-run` confirmed our shard's SHA-256 matches, 30 spans, 594 MB) and it does not help: acceptance
81.3%, statistically the same as the standalone file.

So the abliteration is probably not what costs the accuracy — the new head is simply tuned differently.
**We kept the original.**
## Engine 0.1.79 (2026-12-12): +17% decode in a same-session A/B

Strata v0.2.30 ships engine 0.1.79 for AMD. Note that its `strata-feed.json` still lists HIP packages at
0.1.73 - the new AMD package exists only as a release asset:
`strata-q4-lite-0.1.79-windows-x86_64-hip-rx9070.tar.gz` (526 MB).

Swapped it in and ran the same 16-prompt corpus, three passes each, back to back in one session:

| Engine | Decode | Draft acceptance |
|---|---:|---:|
| 0.1.75.1 (control) | 132.0 tok/s (134.4 / 129.2 / 132.5) | 81.9% |
| **0.1.79** | **155.2 tok/s (157.4 / 152.4 / 155.4)** | 82.4% |

Prefill unchanged (1180 -> 1158 tok/s). Our config needed no edits: every flag we use survives; the four
removed flags (`--loop-cd-*`, `--no-token-graph`) are ones we never set.

> **Method warning.** Absolute numbers on this box swing from 68 to 263 tok/s with machine state. A single
> measurement is worthless here. I first saw 155 on the new engine against 262 on the old one and nearly
> called it a regression - the control run then measured 132 on the OLD engine in the same session, which
> is what turned 155 into a 17% win. Compare arms back to back, never across hours.

## Prefill: `--prefill 16384` (+21% on long prompts)

Same 14,723-token prompt, only the chunk size changed:

| `--prefill` | Prefill |
|---|---:|
| 4096 | 974.4 tok/s |
| **16384 (current)** | **1179.5 tok/s** |

On a 3.8K prompt the two are identical (1120.7 vs 1125.1) - **a chunk setting does nothing until the
prompt is longer than the chunk**, so this only matters for long documents.

Steady-state prefill here is ~1120-1180 tok/s and does not decay with length (3.8K -> 1125, 14.7K -> 1179).

Do not chase the 4500-4900 tok/s figures floating around: those come from a 7900 XTX with 24 GB of VRAM.
Eight more gigabytes of VRAM means bigger prefill batches and buffers; it is not a flag we are missing.
## STRATA_ARENA_PIN_GIB 13 (measured on 0.1.79)

Swept this parameter on engine 0.1.79, same session, 16-prompt corpus x 2 passes:

| pin GiB | arena locked | non-resident experts pinned | decode |
|---:|---:|---:|---:|
| 2  | 14597 MiB (629 regions)  | 32.9% | 121.6 tok/s |
| 6  | 10499 MiB (2288 regions) | 98.7% | 119.9 |
| 8  | 8453 MiB (2027 regions)  | 100%  | 119.8 |
| 10 | 6402 MiB (1704 regions)  | 100%  | 121.4 |
| 12 | 4361 MiB (1344 regions)  | 100%  | 125.5 / 126.6 |
| **13** | 3332 MiB (1119 regions) | 100% | **128.8 / 128.8** |
| 14 | 2658 MiB (961 regions)   | 100%  | crash |
| 16 | 2658 MiB (961 regions)   | 100%  | crash |

Higher pin = more of the non-resident experts pinned (2 GiB -> 32.9%, >=6 GiB -> 100%) but a
smaller arena lock. The gain tops out at 13; 14 and 16 crash mid-request with
`prefill: the QSA step records' upload failed` and `hipModuleUnload: unspecified launch failure`
(the server log shows `the engine stopped 3 times in 10 minutes`). **Do not go above 13.**

Note: on 0.1.75.1 the IQ4_XS arena got split into ~2288 fragmented regions at pin=6 and startup
hung at `capturing the 1-token window`, which forced pin=2 back then. On 0.1.79 pin=6 starts fine,
which is what made the higher values worth testing.

## Engine 0.1.84 (2026-12-18): prefill x3.7, decode +4.8% - and the package-name trap

Strata v0.2.34 ships engine 0.1.84. Two Windows RX 9070 (gfx1201) packages exist:

- `strata-engine-0.1.84-windows-x86_64-hip-rx9070.tar.gz` - compiled for Flash-Next geometry
  (n_embd 2560, n_ff 640). Loading our IQ4_XS exits with `native experts: expert geometry is not
  whole blocks` (640 % 256 != 0).
- `strata-q4-lite-0.1.84-windows-x86_64-hip-rx9070.tar.gz` - compiled for q4_lite geometry
  (n_embd 2048, n_ff 512). This is the one to install.

That was also the real cause of the 0.1.81 failure: the strata-engine package had been installed
instead of strata-q4-lite. `H`/`FF` are compile-time constants (`strata::core::kCompiledGeometry`).

Same-session A/B, pin 13, 16 prompts x 2 passes:

| Engine | Decode | Prefill (14.7K prompt) |
|---|---:|---:|
| 0.1.79 | 124.3 tok/s | 1182 tok/s |
| **0.1.84** | **130.3 / 129.9 tok/s** | **4381 / 4269 tok/s** |

WMMA prompt attention is ON by default for gfx1201 on Windows in 0.1.84 (off in 0.1.79). A
51,246-token prompt prefilled in 12.0 s (4269 tok/s). Vision still works (reads STRATA-4471).

## --spec 4 (+16%) and DFlash2 (slower)

MTP verify-window sweep on 0.1.84 (same session, 16 prompts x 2 passes):

| --spec | decode |
|---:|---:|
| 2 | ~130 tok/s |
| 3 | 142.8 |
| **4** | **151.0** (150.4 / 151.6) |
| 5 | 148.1 |

--spec 4 is now the default (also what 0.2.33 says RDNA4 defaults to).

DFlash2: drafter is `RadixArk/Qwen4-35B-A3B-Dflash2` (model.safetensors, 790 MB), packed with
terminal/tools/dflash2_pack.py (v0.2.34) into a 539.4 MB .pack; the config names it as
`"drafting": "dflash2"` + `"draft_model": "<pack>"` (the server adds `--draft dflash2 --draft-model ...
--draft-fallback none --spec 6 --draft-conf 0.35`). Measured **145.0 / 147.4 tok/s** (acceptance 58-60%)
vs 151.0 for MTP --spec 4 - DFlash2 is 3-4% slower here, so MTP stays.

Note: the pre-0.2.33 Terminal code refuses DFlash2 for Qwen4 ("DFlash2 is for Qwen3.8-Flash-Next only"
/ "isn't available on this graphics card"). v0.2.34 accepts it via the `draft_model` config key.

Env switches tried on 0.1.84: `STRATA_ROUTE_TAIL_SKIP=7` -> 132.4 (+1.6%, within noise, not adopted);
`STRATA_PCIE_FAST_LINK=1` -> 122.0 (slower); `STRATA_HIP_MMVQ_IL=1` -> 130.1 (no change).

## What did NOT work

- `--vram-reserve-mib 1280` — see above, 2-3x slower.
- `--spec 3` — wider verify window, slower.
- `STRATA_RESIDENT_HEADROOM_GIB` tuning — the engine re-derives the arena from free RAM
  anyway, so the knob is unreliable; `STRATA_ARENA_PIN_GIB` is the stable one.
- `collect_profile_traces.py` in generate mode — one full 19.92 GiB model load **per prompt**.
  Use `--dump-routing` on a serving instance instead.
- A smaller quant for speed (see table above).

## Hardware ceiling

The expert arena is **19.92 GiB**; the VRAM expert cache holds **~6.7 GiB**. So about two
thirds of the experts are served from DDR5 (~96 GB/s) rather than VRAM (640 GB/s).
Strata's own docs note decode runs at only 35-40% of the bandwidth bound for *every* quant
format, so the remaining headroom is in kernels, not configuration.

The next real step is a 24 GB card, not another flag.

---

## Caveats

- One machine, one set of measurements. Windows desktop, not an isolated server.
- The trace-trained profile was built from **16 simulated prompts** covering Java backend,
  Vue frontend and Linux ops. If your traffic differs the gain will be smaller —
  re-collect after a week or two of real use.
- The uniform-profile baseline was captured with `--dump-routing` active. The routing dump
  does not cause extra SSD expert reads (that counter is the engine's own), but the exact
  multiplier may shift by a few percent.
- Absolute tok/s depends heavily on expert-cache hit rate, which depends on content.
  Expect 55–105 tok/s end-to-end across different prompts on this box.

## Reference

- [wiseaser/qwen4-35b-on-8gb-vram-80toks](https://github.com/wiseaser/qwen4-35b-on-8gb-vram-80toks) —
  a CUDA / 8 GB write-up that pointed at MTP as the missing piece. Its VRAM-reserve value
  does not transfer to AMD.
- Strata: https://github.com/Niko1221/Strata
