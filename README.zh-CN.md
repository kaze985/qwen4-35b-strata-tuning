# 在 16 GB 的 Radeon 显卡上跑 Qwen4-35B-A3B：Strata 调优实录

在 Windows 上用 Strata 的 HIP 后端把 35B MoE 模型跑在 **RX 9070 XT（16 GB）** 上：
**引擎 decode 约 151 tok/s**、**prefill 约 4.3k tok/s**、**262K 上下文**、**开启视觉**、**MTP 草稿**。

下面所有数字都来自同一台机器。引用别处数据的地方会注明。这台机器的绝对吞吐随状态波动很大
（同一份配置见过 68–263 tok/s），**只有同一会话内背靠背的对比才有效**——每张表都标了测的是哪个引擎版本。

---

## 最终配置

| | |
|---|---|
| 显卡 | AMD Radeon RX 9070 XT，15.9 GiB（gfx1201），Windows 11 |
| CPU | Ryzen 7 9800X3D，8C/16T，AVX-512 |
| 内存 | 2 × 16 GB DDR5-6000（可见 31.3 GB） |
| 引擎 | **Strata 0.1.84**（来自 v0.2.34；包：`strata-q4-lite-0.1.84-windows-x86_64-hip-rx9070.tar.gz`） |
| 模型 | Qwen4-35B-A3B abliterated，Unsloth **UD-IQ4_XS**（GGUF） |
| 服务层 | Strata v0.2.34 的 `terminal/serve/server.py`（引擎本体不带 HTTP） |
| 上下文 | 262,144；`--kv int8 --kv-grow` |
| 草稿 | MTP，`--mtp mtp-rt-iq4xs`（Qwen 2026-12-07 草稿头），`--spec 4` |
| Prefill | `--prefill 16384` |
| 专家 profile | `expert-profile-hot.bin` —— 用本机流量训练的 |
| 视觉 | 开：`mmproj-BF16.gguf` + `strata-vision.exe`（CPU 编码器，约 7 秒/张） |
| env | `STRATA_HIPBLASLT_TUNING=<...>/gfx1201-hipblaslt-100500.txt`、`STRATA_ARENA_PIN_GIB=13` |

最终数字（0.1.84，同会话，16 条 Java/Vue/Linux 运维语料 × 2 轮）：

| 指标 | 数值 |
|---|---:|
| Decode（引擎口径） | **151.0 tok/s**（150.4 / 151.6） |
| Prefill（14.7K prompt） | **4381 / 4269 tok/s** |
| Prefill（51,246 token prompt） | 4269 tok/s（12.0 秒） |
| 草稿接受率（`--spec 4`） | 约 62% |
| 视觉 | 正确（测试图读出 STRATA-4471） |

---

## 流程：从 Unsloth 分片到可运行的引擎

```
# 1. trunk40：拆开合并张量，去掉 MTP 块和 PLE 表
python terminal/tools/qwen4_split_gguf.py --gguf <shard1>.gguf --out qwen4-35b-a3b-iq4xs-trunk40.gguf

# 2. pack：dense 张量 + tokenizer（专家直接读 GGUF 原地）
python terminal/tools/iq_pack.py --gguf qwen4-35b-a3b-iq4xs-trunk40.gguf --out packs/qwen4-abl-iq4xs --compat-bf16

# 3. MTP 运行时包 —— 用同一个 shard1，不需要额外下载
python terminal/tools/qwen4_mtp_rt.py --gguf <shard1>.gguf --out mtp-rt-iq4xs --experts iq4_nl

# 4. 专家 profile（重点，见下文）
python terminal/tools/make_profile.py <routes.bin> --no-base --n-layer 40 --n-expert 256 --out expert-profile-hot.bin
```

Shard 2（10.73 GiB 的 PLE / n-gram 表）直接作为 `--ple-gguf` 传入并**留在 SSD 上**——按 token 逐行查表。

---

## 起作用的因素（按影响排序）

### 1. 启动时的空闲内存 → 内存专家 arena（最大变量）

引擎按**启动时的空闲内存**决定内存专家 arena 大小。同一模型、同一套参数：

| RAM arena | SSD 专家读取（16 次请求） | Decode |
|---:|---:|---:|
| ~10.5 GiB | 3,641 blobs / 16.6 GB | **194 tok/s** |
| 6.4 GiB | 26,143 blobs / 70.5 GB | **68 tok/s** |

仅内存状态就能造成 2.9 倍差距。**启动前关掉浏览器 / 聊天软件。**

### 2. 用自己的流量训练专家 profile —— 约 2 倍

默认 profile 是**均匀**的 40×256 排序。真实流量并不均匀：一个 Java 后端问题会反复路由到同一批专家。
在服务态用 `--dump-routing` 抓 16 条真实提示词（Java、Vue、Linux 运维）的路由并重建排序：

| | SSD 专家读取（16 次请求） | 读取量 | 引擎 decode |
|---|---:|---:|---:|
| 均匀 profile | 23,967 blobs | 49.7 GB | 95.0 tok/s |
| **按热度训练** | **3,641 blobs** | **16.6 GB** | **194.0 tok/s** |

草稿接受率反而略降（87.5% → 83.8%），说明收益不来自投机。代价：约 40 秒服务时间 + 一次 `make_profile.py`。

> 不要用 `collect_profile_traces.py` 的 generate 模式：每条提示词都要重新加载整个模型。
> 改用服务实例上的 `--dump-routing`。

### 3. 选一个 arena 装得下的量化：UD-IQ4_XS，而不是 UD-Q4_K_XL

| | UD-Q4_K_XL | UD-IQ4_XS |
|---|---:|---:|
| trunk40 | 22.47 GB | 18.55 GB |
| 内存专家 arena | 19.92 GiB | **16.25 GiB** |
| 约 19 GB 空闲内存时 | 回退读文件，68 tok/s | **装得下 → 快路径** |

两者都装得下时速度相同。区别在于 32 GB 机器经常只有约 19 GB 空闲、很少 20+；IQ4_XS 能稳定走快路径。
质量代价（Strata QUANTS.md，见下表）：同 top token 93.09% → 88.91%，平均 KL 0.056 → 0.101。

### 4. MTP 草稿层 —— +39%，而且就在 shard 1 里

Unsloth shard 1 里带着 `blk.40` MTP 块（切 trunk 时只是没带上）。`qwen4_mtp_rt.py` 约 50 秒就能生成
432 MB + 65 MB 的运行时包，无需下载。generate 模式 512 新 token：`--spec 2` 下 **38.8 → 53.9 tok/s**，
接受率 87.6%，1.89 token/轮，草稿开销 1.4 ms/轮。

**0.1.84 上 `--spec 4` 是最优**（0.2.33 说明也写 RDNA4 默认 4）：

| `--spec` | decode（16 条 × 2 轮） |
|---:|---:|
| 2 | ~130 tok/s |
| 3 | 142.8 |
| **4** | **151.0**（150.4 / 151.6） |
| 5 | 148.1 |

（0.1.75.1 时代"spec 2 最优"的旧结论已被这条取代。）

### 5. 引擎升级 —— 0.1.79：+17%；0.1.84：decode +4.8%、prefill ×3.7

| 步骤 | 实测 |
|---|---|
| 0.1.75.1 → 0.1.79 | decode 132.0 → **155.2 tok/s**（+17%），prefill 不变 |
| 0.1.79 → 0.1.84 | decode 124.3 → **130.3 tok/s**（+4.8%）；prefill 1182 → **4381 tok/s**（×3.7） |

0.1.84 在 gfx1201 Windows 上**默认开启 WMMA prompt attention**（0.1.79 是关的）——prefill 的暴涨来自这里。
51,246 token 的 prompt 12.0 秒读完（4269 tok/s）。

**⚠ 包名陷阱（0.1.81 "几何报错" 的真正原因）：**

- `strata-engine-0.1.84-windows-x86_64-hip-rx9070.tar.gz` 编的是 **Flash-Next 几何**（n_embd 2560、n_ff 640）。
  加载我们的 IQ4_XS 会退出 1 并报 `native experts: expert geometry is not whole blocks`（640 % 256 != 0）。
- `strata-q4-lite-0.1.84-windows-x86_64-hip-rx9070.tar.gz` 编的是 **q4_lite 几何**（n_embd 2048、n_ff 512）。要装这个。

`H`/`FF` 是编译期常量（`strata::core::kCompiledGeometry`）。0.1.81 本身没问题，是装错了包。

### 6. `STRATA_ARENA_PIN_GIB=13`（在 0.1.79 上扫的）

| pin GiB | arena 锁定 | 被 pin 的非驻留专家 | decode |
|---:|---:|---:|---:|
| 2 | 14597 MiB（629 区段） | 32.9% | 121.6 tok/s |
| 6 | 10499 MiB（2288） | 98.7% | 119.9 |
| 8 | 8453 MiB（2027） | 100% | 119.8 |
| 10 | 6402 MiB（1704） | 100% | 121.4 |
| 12 | 4361 MiB（1344） | 100% | 125.5 / 126.6 |
| **13** | 3332 MiB（1119） | 100% | **128.8 / 128.8** |
| 14 | 2658 MiB（961） | 100% | **崩溃** |
| 16 | 2658 MiB（961） | 100% | **崩溃** |

pin 越高，被页锁定的非驻留专家越多（2 GiB → 32.9%，≥6 GiB → 100%），代价是 arena 锁定区变小。
**不要超过 13**：14 和 16 会在请求中途崩：`prefill: the QSA step records' upload failed` +
`hipModuleUnload: unspecified launch failure`。

### 7. `--prefill 16384`（长 prompt +21%）

0.1.79 上 14,723 token 的 prompt 实测：`--prefill 4096` → 974 tok/s，`--prefill 16384` → **1180 tok/s**。
prompt 比 chunk 短时没有效果。0.1.84 会打印 ≥8192 在 Windows HIP 上会崩的警告（RX 7900 XTX），
但我们 14.7K 和 51.2K 的 prompt 在 gfx1201 上都正常跑完。

### 8. 视觉几乎不要钱

CPU 编码器（`strata-vision.exe` + `mmproj-BF16.gguf`，0.84 GB 内存、不占显存），约 7 秒/张。
设好 `STRATA_ARENA_PIN_GIB` 后，视觉开/关的 decode 在噪声内（0.1.75.1 时代 96–103 vs 94–108）。

---

## 上下文：比想象中便宜

40 层里只有 **10 层是全注意力**（2 个 KV head × 256），int8 下每 token 仅 **10,560 字节**：

| 上下文 | int8 | q4_0 |
|---:|---:|---:|
| 32K | 0.32 GiB | 0.18 GiB |
| 128K | 1.29 GiB | 0.70 GiB |
| 256K | 2.6 GiB | 1.4 GiB |
| 1M | 10.3 GiB | 6.0 GiB |

开启 `--kv-grow` 后 KV 只按请求实际到达的格数占显存（262K 配置启动时 0.21 GiB），按需增长。
大海捞针实测：5,522 和 **25,263 token** 都能正确召回。

---

## 质量：换小量化的代价（Strata QUANTS.md）

以 Q8_0 为基准，4,995 个位置，HIP：

| 量化 | 同 top token | 平均 KL | KL p99 | 困惑度 |
|---|---:|---:|---:|---:|
| UD-Q6_K_XL | 94.61% | 0.033 | 0.494 | 4.020 |
| UD-Q5_K_XL | 94.55% | 0.038 | 0.636 | 4.024 |
| UD-Q4_K_XL | 93.09% | 0.056 | 0.829 | 4.068 |
| **UD-IQ4_XS** | **88.91%** | **0.101** | **1.596** | **4.120** |
| IQ3_S | 87.69% | 0.144 | 1.975 | 4.097 |

---

## 试过但没用（别抄）

- **`--vram-reserve-mib 1280`** —— 专家槽涨到 4,123，但 decode 掉到 59 / 79 / 58 tok/s（WDDM 驱动开始
  把显存页到内存）。保持默认（2560）。流行的 8 GB / 80 tok/s 指南里的 384 是 NVIDIA 卡上的值，不能照搬。
- **DFlash2** —— 在这张卡（RDNA4）上能跑，但比 MTP 慢：**145.0 / 147.4 tok/s**（接受率 58–60%）
  vs MTP `--spec 4` 的 151.0。想试的话：草稿是 `RadixArk/Qwen4-35B-A3B-Dflash2`
  （model.safetensors，790 MB）→ `terminal/tools/dflash2_pack.py`（v0.2.34）→ 539 MB 的 .pack；
  config 写 `"drafting": "dflash2"` + `"draft_model": "<pack>"`；server 会加
  `--draft dflash2 --draft-model ... --draft-fallback none --spec 6 --draft-conf 0.35`。
  需要 v0.2.33 以上的 Terminal 代码（旧代码会拒绝 Qwen4 的 DFlash2）。
- **新版 MTP 草稿头（Qwen 2026-12-07）** —— 接受率 81.0–81.3%，原版 86.1%，速度没差。
  （目前仍用新版：性能等价，而且它是 IQ4_XS 自带的那个头；旧的 86.1% 包作为回退。）
- **`STRATA_PCIE_FAST_LINK=1`** —— 122.0 tok/s（更慢）。
- **`STRATA_HIP_MMVQ_IL=1`** —— 130.1（持平）。
- **`STRATA_ROUTE_TAIL_SKIP=7`** —— 132.4（+1.6%，在噪声里，未采用）。
- **`STRATA_RESIDENT_HEADROOM_GIB`** —— 引擎反正会按空闲内存重算 arena。

---

## 测量方法警告

- **只认同会话背靠背的 A/B。** 这台机器同一份配置见过 68–263 tok/s。曾有一次"新版 155 vs 旧版 262"
  差点被判为回退；同一时段对旧引擎做对照测出 132，才把 155 正名为 +17%。
- 专家 profile 是用 **16 条模拟提示词**（Java 后端、Vue 前端、Linux 运维）训的。真实流量不同请重训。
- 均匀 profile 的基线是在 `--dump-routing` 开启时采的（转储本身不增加 SSD 专家读取）。
- 标着 "0.1.79" 或 "0.1.75.1" 的数字是在那些引擎上测的；最上面的最终数字是 0.1.84。

## 仓库内容

- `configs/config-text-only.example.json`、`configs/config-vision.example.json` —— 最终状态的运行配置（路径为占位符）。
- `corpus/corpus-java-vue-ops.json` —— 训练专家 profile 用的 16 条语料。

## 参考

- [wiseaser/qwen4-35b-on-8gb-vram-80toks](https://github.com/wiseaser/qwen4-35b-on-8gb-vram-80toks)
  —— 一份 CUDA / 8 GB 的记录，提示了 MTP；它的显存预留值在 AMD 上不适用。
- Strata：https://github.com/Niko1221/Strata
