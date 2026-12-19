# Qwen4-35B-A3B on a 16 GB Radeon: Strata tuning notes

Running a 35B MoE model on a **Radeon RX 9070 XT (16 GB)** under Strata's HIP backend on Windows:
**~151 tok/s engine decode**, **~4.3k tok/s prefill**, **262K context**, **vision on**, **MTP drafting**.

Everything below was measured on one machine. Where a number is not ours it says so. Absolute
throughput on this box swings a lot with machine state (68–263 tok/s for the same config), so
**only same-session, back-to-back comparisons are meaningful** — each table says which version it
was measured on.

---

## Final setup

| | |
|---|---|
| GPU | AMD Radeon RX 9070 XT, 15.9 GiB (gfx1201), Windows 11 |
| CPU | Ryzen 7 9800X3D, 8C/16T, AVX-512 |
| RAM | 2 × 16 GB DDR5-6000 (31.3 GB visible) |
| Engine | **Strata 0.1.84** (from v0.2.34; package `strata-q4-lite-0.1.84-windows-x86_64-hip-rx9070.tar.gz`) |
| Model | Qwen4-35B-A3B abliterated, Unsloth **UD-IQ4_XS** (GGUF) |
| Served by | `terminal/serve/server.py` from Strata v0.2.34 (the engine binary alone has no HTTP) |
| Context | 262,144; `--kv int8 --kv-grow` |
| Drafter | MTP, `--mtp mtp-rt-iq4xs` (Qwen 2026-12-07 head), `--spec 4` |
| Prefill | `--prefill 16384` |
| Expert profile | `expert-profile-hot.bin` — trained on this machine's traffic |
| Vision | on: `mmproj-BF16.gguf` + `strata-vision.exe` (CPU reader, ~7 s per image) |
| env | `STRATA_HIPBLASLT_TUNING=<...>/gfx1201-hipblaslt-100500.txt`, `STRATA_ARENA_PIN_GIB=13` |

Final numbers (0.1.84, same session, 16-prompt Java/Vue/Linux-ops corpus × 2 passes):

| Metric | Value |
|---|---:|
| Decode (engine) | **151.0 tok/s** (150.4 / 151.6) |
| Prefill (14.7K prompt) | **4381 / 4269 tok/s** |
| Prefill (51,246-token prompt) | 4269 tok/s (12.0 s) |
| Draft acceptance at `--spec 4` | ~62% |
| Vision | correct (test image read back as STRATA-4471) |

---

## Pipeline: from Unsloth shards to a running engine

```
# 1. trunk40: split merged tensors, drop the MTP block and the PLE table
python terminal/tools/qwen4_split_gguf.py --gguf <shard1>.gguf --out qwen4-35b-a3b-iq4xs-trunk40.gguf

# 2. pack: dense tensors + tokenizer (native experts come from the GGUF in place)
python terminal/tools/iq_pack.py --gguf qwen4-35b-a3b-iq4xs-trunk40.gguf --out packs/qwen4-abl-iq4xs --compat-bf16

# 3. MTP runtime pack — from the SAME shard1, no extra download
python terminal/tools/qwen4_mtp_rt.py --gguf <shard1>.gguf --out mtp-rt-iq4xs --experts iq4_nl

# 4. expert profile (the big one — see below)
python terminal/tools/make_profile.py <routes.bin> --no-base --n-layer 40 --n-expert 256 --out expert-profile-hot.bin
```

Shard 2 (10.73 GiB PLE / n-gram table) is passed straight through as `--ple-gguf` and **stays on the
SSD** — it is read per token by row.

---

## What actually mattered, in order of effect

### 1. Free RAM at launch → the RAM expert arena (the dominant variable)

The engine sizes its in-RAM expert arena from **free RAM at launch**. Same model, same flags:

| RAM arena | SSD expert reads (16 requests) | Decode |
|---:|---:|---:|
| ~10.5 GiB | 3,641 blobs / 16.6 GB | **194 tok/s** |
| 6.4 GiB | 26,143 blobs / 70.5 GB | **68 tok/s** |

A 2.9× gap from memory state alone. **Close browsers / chat apps before starting.**

### 2. Expert profile trained on your own traffic — ~2×

The default profile is a **uniform** 40×256 ranking. Real traffic is not uniform: a Java backend
question keeps routing to the same experts. Captured routing of 16 realistic prompts (Java, Vue,
Linux ops) with `--dump-routing` on a serving instance and rebuilt the ranking:

| | SSD expert reads (16 requests) | Bytes read | Engine decode |
|---|---:|---:|---:|
| Uniform profile | 23,967 blobs | 49.7 GB | 95.0 tok/s |
| **Trace-trained** | **3,641 blobs** | **16.6 GB** | **194.0 tok/s** |

Draft acceptance got slightly *worse* (87.5% → 83.8%), so the gain is not from speculation.
Cost: ~40 s of serving + one `make_profile.py` call.

> Do not use `collect_profile_traces.py` in generate mode: it loads the whole model once per
> prompt. Use `--dump-routing` on a serving instance instead.

### 3. Pick the quant whose arena fits: UD-IQ4_XS, not UD-Q4_K_XL

| | UD-Q4_K_XL | UD-IQ4_XS |
|---|---:|---:|
| trunk40 | 22.47 GB | 18.55 GB |
| RAM expert arena | 19.92 GiB | **16.25 GiB** |
| With ~19 GB free RAM | file fallback, 68 tok/s | **fits → fast path** |

When both fit, decode is the same. The difference is that a 32 GB box often has ~19 GB free but
rarely 20+; IQ4_XS reliably gets the fast path. Quality cost (Strata QUANTS.md, see table below):
top-token agreement 93.09% → 88.91%, mean KL 0.056 → 0.101.

### 4. MTP draft layer — +39%, and it is already inside shard 1

The `blk.40` MTP block is inside the Unsloth shard 1 (the trunk split just leaves it out).
`qwen4_mtp_rt.py` turns it into a 432 MB + 65 MB runtime pack in ~50 s — no download.
Generate-mode, 512 new tokens: **38.8 → 53.9 tok/s** with `--spec 2`, acceptance 87.6%, 1.89
tokens per verify round, 1.4 ms/round drafting cost.

**`--spec 4` is the sweet spot on 0.1.84** (0.2.33 notes also say RDNA4 defaults to 4):

| `--spec` | decode (16 prompts × 2 passes) |
|---:|---:|
| 2 | ~130 tok/s |
| 3 | 142.8 |
| **4** | **151.0** (150.4 / 151.6) |
| 5 | 148.1 |

(Old 0.1.75.1-era note "spec 2 is the sweet spot" was superseded by this.)

### 5. Engine updates — 0.1.79: +17%, 0.1.84: decode +4.8% and prefill ×3.7

| Step | Measured |
|---|---|
| 0.1.75.1 → 0.1.79 | decode 132.0 → **155.2 tok/s** (+17%), prefill unchanged |
| 0.1.79 → 0.1.84 | decode 124.3 → **130.3 tok/s** (+4.8%); prefill 1182 → **4381 tok/s** (×3.7) |

0.1.84 turns **WMMA prompt attention on by default on gfx1201 Windows** (it was off in 0.1.79) —
that is where the prefill jump comes from. 51,246-token prompt prefilled in 12.0 s (4269 tok/s).

**⚠ Package trap (the real cause of the 0.1.81 "geometry" failure):**

- `strata-engine-0.1.84-windows-x86_64-hip-rx9070.tar.gz` is compiled for **Flash-Next geometry**
  (n_embd 2560, n_ff 640). Loading our IQ4_XS exits 1 with
  `native experts: expert geometry is not whole blocks` (640 % 256 != 0).
- `strata-q4-lite-0.1.84-windows-x86_64-hip-rx9070.tar.gz` is compiled for **q4_lite geometry**
  (n_embd 2048, n_ff 512). This is the one to install.

`H`/`FF` are compile-time constants (`strata::core::kCompiledGeometry`). 0.1.81 was fine; the
wrong package had been installed.

### 6. `STRATA_ARENA_PIN_GIB=13` (swept on 0.1.79)

| pin GiB | arena locked | non-resident experts pinned | decode |
|---:|---:|---:|---:|
| 2 | 14597 MiB (629 regions) | 32.9% | 121.6 tok/s |
| 6 | 10499 MiB (2288) | 98.7% | 119.9 |
| 8 | 8453 MiB (2027) | 100% | 119.8 |
| 10 | 6402 MiB (1704) | 100% | 121.4 |
| 12 | 4361 MiB (1344) | 100% | 125.5 / 126.6 |
| **13** | 3332 MiB (1119) | 100% | **128.8 / 128.8** |
| 14 | 2658 MiB (961) | 100% | **crash** |
| 16 | 2658 MiB (961) | 100% | **crash** |

Higher pin pins more non-resident experts (2 GiB → 32.9%, ≥6 GiB → 100%) at the cost of a smaller
arena lock. **Do not go above 13**: 14 and 16 die mid-request with
`prefill: the QSA step records' upload failed` + `hipModuleUnload: unspecified launch failure`.

### 7. `--prefill 16384` (+21% on long prompts)

Measured on 0.1.79, 14,723-token prompt: `--prefill 4096` → 974 tok/s, `--prefill 16384` →
**1180 tok/s**. No effect on prompts shorter than the chunk. 0.1.84 prints a warning that
≥8192 crashed on Windows HIP (RX 7900 XTX); we ran 14.7K and 51.2K prompts fine on gfx1201.

### 8. Vision is nearly free

CPU reader (`strata-vision.exe` + `mmproj-BF16.gguf`, 0.84 GB RAM, no VRAM), ~7 s per image.
With `STRATA_ARENA_PIN_GIB` set, vision on/off decode was within noise (96–103 vs 94–108 in the
0.1.75.1 era).

---

## Context: cheaper than you expect

Only **10 of 40 layers are full-attention** (2 KV heads × 256), so int8 KV is **10,560 bytes/token**:

| Context | int8 | q4_0 |
|---:|---:|---:|
| 32K | 0.32 GiB | 0.18 GiB |
| 128K | 1.29 GiB | 0.70 GiB |
| 256K | 2.6 GiB | 1.4 GiB |
| 1M | 10.3 GiB | 6.0 GiB |

With `--kv-grow` the cache only occupies VRAM for cells a request reaches (0.21 GiB at start of a
262K config) and grows on demand. Needle tests: 5,522 and **25,263 tokens** both recalled correctly.

---

## Quality: what a smaller quant costs (Strata QUANTS.md)

Q8_0 as reference, 4,995 positions, HIP:

| Quant | Same top token | Mean KL | KL p99 | Perplexity |
|---|---:|---:|---:|---:|
| UD-Q6_K_XL | 94.61% | 0.033 | 0.494 | 4.020 |
| UD-Q5_K_XL | 94.55% | 0.038 | 0.636 | 4.024 |
| UD-Q4_K_XL | 93.09% | 0.056 | 0.829 | 4.068 |
| **UD-IQ4_XS** | **88.91%** | **0.101** | **1.596** | **4.120** |
| IQ3_S | 87.69% | 0.144 | 1.975 | 4.097 |

---

## What did NOT help (do not copy)

- **`--vram-reserve-mib 1280`** — 4,123 expert slots but decode dropped to 59 / 79 / 58 tok/s
  (the WDDM driver starts paging VRAM). Keep the default (2560). The popular 8 GB / 80 tok/s guide's
  384 is for NVIDIA and does not transfer.
- **DFlash2** — works on this card (RDNA4) but is slower than MTP: **145.0 / 147.4 tok/s**
  (acceptance 58–60%) vs 151.0 for `--spec 4` MTP. To try it: drafter `RadixArk/Qwen4-35B-A3B-Dflash2`
  (model.safetensors, 790 MB) → `terminal/tools/dflash2_pack.py` (v0.2.34) → 539 MB .pack;
  config `"drafting": "dflash2"` + `"draft_model": "<pack>"`; server adds
  `--draft dflash2 --draft-model ... --draft-fallback none --spec 6 --draft-conf 0.35`.
  Needs Terminal code ≥ v0.2.33 (older code refuses DFlash2 for Qwen4).
- **New MTP head (Qwen 2026-12-07)** — acceptance 81.0–81.3% vs 86.1% for the original head, no
  speed change. (Currently used anyway: perf-equivalent, and it is the head that ships with
  IQ4_XS; the old 86.1% pack is the fallback.)
- **`STRATA_PCIE_FAST_LINK=1`** — 122.0 tok/s (slower).
- **`STRATA_HIP_MMVQ_IL=1`** — 130.1 (neutral).
- **`STRATA_ROUTE_TAIL_SKIP=7`** — 132.4 (+1.6%, within noise, not adopted).
- **`STRATA_RESIDENT_HEADROOM_GIB`** — the engine re-derives the arena from free RAM anyway.

---

## Method warnings

- **Same-session A/B only.** This box has ranged 68–263 tok/s for the same config. Once
  "155 on the new engine vs 262 on the old" looked like a regression; the control in the same
  session measured 132 on the old engine — turning 155 into +17%.
- The expert profile was trained on **16 simulated prompts** (Java backend, Vue frontend, Linux ops).
  Re-train after real traffic if it differs.
- The uniform-profile baseline was captured with `--dump-routing` active (routing dump does not
  add SSD expert reads).
- Numbers that say "0.1.79" or "0.1.75.1" were measured on those engines; the final-state numbers
  at the top are 0.1.84.

## Repository contents

- `configs/config-text-only.example.json`, `configs/config-vision.example.json` — final-state run
  configs with placeholders.
- `corpus/corpus-java-vue-ops.json` — the 16 prompts used to train the expert profile.

## Reference

- [wiseaser/qwen4-35b-on-8gb-vram-80toks](https://github.com/wiseaser/qwen4-35b-on-8gb-vram-80toks)
  — CUDA / 8 GB write-up that pointed at MTP; its VRAM-reserve value does not transfer to AMD.
- Strata: https://github.com/Niko1221/Strata
