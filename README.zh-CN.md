# 在 16 GB 的 Radeon 显卡上跑 Qwen4-35B-A3B：Strata 调优实录

用 Strata 的 HIP 后端，把 35B MoE 模型跑在 **RX 9070 XT（16 GB）** 上，调到了
**引擎 decode 194 tok/s**（端到端 84–102 tok/s）、**262K 上下文**、**开启视觉**、
**开启 MTP 投机解码**。

下面所有数字都是同一台机器实测，不是推算。凡引用别处数据的地方都会注明。

---

> **后来实测的更正。** 本文早先版本把 194 tok/s 当成唯一数字。那个数需要引擎加载**约 10.5 GiB 的
> 内存专家 arena**。空闲内存不足时引擎会回落到 **6.4 GiB**，**同一份配置**就只有 **68 tok/s**。
> 两个数都是真的；主导变量是 arena，不是 profile。详见下方章节。
## 目标

| 项目 | 数值 |
|---|---|
| Decode（引擎口径，纯 decode） | **194 tok/s**（16 条真实请求均值） |
| Decode（端到端，500 token 回答） | **84–102 tok/s** |
| Prefill | 约 810 tok/s |
| 上下文 | 262,144，elastic KV |
| 视觉 | 开启（CPU 编码器，约 7 秒/张图） |
| 草稿接受率（MTP） | 约 84–88% |

## 测试平台

| | |
|---|---|
| 显卡 | AMD Radeon RX 9070 XT，15.9 GiB（gfx1201），驱动 32.0.32029.2010 |
| CPU | Ryzen 7 9800X3D，8C/16T，支持 AVX-512 |
| 内存 | 2 × 16 GB DDR5-6000（系统可见 31.3 GB） |
| 系统 | Windows 11 |
| 引擎 | Strata 0.1.75.1，Windows HIP 预编译包（archs gfx1200/gfx1201） |
| 模型 | Qwen4-35B-A3B abliterated，Unsloth UD-Q4_K_XL GGUF |
| 服务层 | Strata 仓库里的 `serve/server.py`（引擎本体只说 stdin/stdout 协议，不带 HTTP） |

---

## 处理流程

引擎要的是 **trunk 视图 GGUF** 加一个 **pack**，不能直接喂 Unsloth 的原始分片。

```
# 1. trunk40：拆开合并张量，去掉 MTP 块和 PLE 表
python terminal/tools/qwen4_split_gguf.py ^
  --gguf <shard1>.gguf --out qwen4-35b-a3b-trunk40.gguf

# 2. pack：dense 张量 + tokenizer
python terminal/tools/iq_pack.py ^
  --gguf qwen4-35b-a3b-trunk40.gguf --out packs/qwen4-q4kx --compat-bf16

# 3. MTP 运行时包 —— 用同一个 shard1，不需要额外下载
python terminal/tools/qwen4_mtp_rt.py ^
  --gguf <shard1>.gguf --out mtp-rt-iq4nl --experts iq4_nl

# 4. 专家 profile（重点，见下文）
python terminal/tools/make_profile.py <traces.bin> --no-base ^
  --n-layer 40 --n-expert 256 --out expert-profile-hot.bin
```

Shard 2（10.7 GiB 的 PLE / n-gram 表）直接作为 `--ple-gguf` 传入并**留在 SSD 上**——
它是按 token 逐行查表，不需要常驻内存。

---

## 起作用的六件事

### 1. 用自己的流量训练专家 profile —— 提升 2 倍

默认 profile 是**均匀**的 40×256 排序。但你的流量不均匀：一个 Java 后端问题会反复
路由到同一批专家。均匀排序恰好把这些专家排在显存缓存之外，于是每轮都回 SSD 重读。

用 `--dump-routing` 在服务状态下抓取 16 条真实请求（Java / Vue / Linux 运维）的路由，
再重建排序：

| | SSD 专家读取（16 次请求） | 读取量 | 引擎 decode |
|---|---:|---:|---:|
| 均匀 profile | 23,967 blobs | 49.7 GB | 95.0 tok/s |
| **按热度训练** | **3,641 blobs** | **16.6 GB** | **194.0 tok/s** |

注意草稿接受率反而**变差**了（87.5% → 83.8%），所以这个提升**不是**投机解码带来的，
纯粹是专家缓存终于从正确的档位里取数据。

代价：16 条提示词、约 40 秒服务时间、一次 `make_profile.py` 调用。

### 2. MTP 是可用的，而且就在你的 shard 1 里 —— 提升 39%

引擎文档（`docs/QWEN4_35B.md` 第 5 节）写着 Qwen4 的 MTP 草稿"尚不支持"。那一页
描述的是 0.1.73 版引擎，在 0.1.75.1 上已经支持了。

而且**不需要下载独立的 MTP sidecar**：abliterated 的 shard 1 里仍然带着 `blk.40` 这个
MTP 块（切 trunk 时只是没带上它）。`qwen4_mtp_rt.py` 大约 50 秒就能生成
432 MB + 65 MB 的运行时包。

| generate 模式，512 个新 token | Decode |
|---|---:|
| `--spec 2`，无 MTP | 38.8 tok/s |
| `--spec 2` + MTP | **53.9 tok/s** |

接受率 87.6%，每个验证轮次 1.89 个 token，草稿开销仅 1.4 ms/轮。

### 3. `STRATA_ARENA_PIN_GIB` —— "能用" 和 "随机崩溃" 的分界线

症状：服务有时在启动阶段直接死掉：

```
strata serve: verify: mapped staging allocation failed [pinned-memory-exhausted]
Hip error: 'unspecified launch failure'(719)
```

引擎是按**当前空闲内存**决定内存专家 arena 大小的。机器空闲时它会贪心地要吃满
19.92 GiB，把 Windows 的页锁定内存额度撑爆。而且是**非确定性**的：
同一份配置测试 5 次只成功 1 次。

解法就是引擎报错里自己给的提示——限制页锁定上限：

```json
"env": { "STRATA_ARENA_PIN_GIB": "6" }
```

加上之后 arena 依然完整加载（19.92 GiB），但只锁定 6 GiB，启动就稳定了。
**删掉这行，崩溃立刻回来。**

### 4. AMD 上不要调低 `--vram-reserve-mib`

看起来很美：腾出显存装更多专家槽。但在 WDDM / gfx12 上的实际表现：

| `--vram-reserve-mib` | 专家槽 | Decode |
|---|---:|---:|
| 默认（2560） | 约 3,468 | 95–194 tok/s |
| 1280 | 4,123 | **59 / 79 / 58 tok/s** |

槽位更多，速度慢两三倍——驱动开始把显存页回主机内存。保持默认即可。
（广为流传的那份 8 GB / 80 tok/s 指南里写的是 384，那是 NVIDIA 卡上的值，不能照搬。）

### 5. `--spec 2` 是甜点

| MTP 窗口 | Decode |
|---|---:|
| `--spec 2` | 55–85 tok/s |
| `--spec 3` | 46 / 61 / 45 tok/s |

窗口开大后，验证开销超过它多赚的那点 token，自然文本上明显吃亏。

### 6. 视觉几乎不要钱 —— 前提是 arena 装得下

| | Decode |
|---|---:|
| 纯文本 | 96–103 tok/s |
| 开视觉 | 94–108 tok/s |

CPU 图像编码器只占 0.84 GB 内存、不占显存。早先我测出"开视觉慢 30 tok/s"——
那不是编码器的锅，是它逼你把内存 arena 调小（页锁定/提交压力）。
加上 `STRATA_ARENA_PIN_GIB` 之后两种模式都能装下完整 arena，差距就消失了。

---

## 上下文：比想象中便宜

40 层里**只有 10 层是全注意力**（2 个 KV head × 256），所以 int8 下每 token 的 KV
只有 **10,560 字节**：

| 上下文 | int8 | q4_0 |
|---|---:|---:|
| 32K | 0.32 GiB | 0.18 GiB |
| 128K | 1.29 GiB | 0.70 GiB |
| 256K | 2.6 GiB | 1.4 GiB |
| 1M | 10.3 GiB | 6.0 GiB |

开启 `--kv-grow` 后，KV 只按请求实际到达的位置占用显存（262K 配置启动时仅 0.21 GiB），
并随着增长向专家缓存借空间。

大海捞针实测：5,522 token 和 **25,263 token** 都能正确召回。

---

## 质量：换小量化的代价

如果你想让 arena 完整放进内存/显存而考虑降量化，先看 Strata 自己的实测
（以 Q8_0 为基准，4,995 个位置，HIP 后端）：

| 量化 | 与 Q8_0 同 top token | 平均 KL | KL p99 | 困惑度 |
|---|---:|---:|---:|---:|
| UD-Q6_K_XL | 94.61% | 0.033 | 0.494 | 4.020 |
| UD-Q5_K_XL | 94.55% | 0.038 | 0.636 | 4.024 |
| **UD-Q4_K_XL** | **93.09%** | **0.056** | **0.829** | **4.068** |
| UD-IQ4_XS | 88.91% | 0.101 | 1.596 | 4.120 |
| IQ3_S | 87.69% | 0.144 | 1.975 | 4.097 |

从 Q4_K_XL 降到 IQ4_XS，要拿 4.2 个百分点的 top-token 一致性和接近翻倍的 KL 去换。
既然 profile 修复已经带来 2 倍，这笔交易不值。

---

## RAM arena 才是决定性变量

引擎是按**启动时的空闲内存**决定内存专家 arena 大小的，不是配置里的固定值。在 32 GB 的机器上，
这是影响 decode 速度的最大因素——比任何参数都大，也比专家 profile 大。

| RAM arena | SSD 专家读取（16 次请求） | 引擎 decode |
|---:|---:|---:|
| 约 10.5 GiB | 3,641 blobs / 16.6 GB | **194 tok/s** |
| 6.4 GiB | 26,143 blobs / 70.5 GB | **68 tok/s** |

同一个模型、同一个 profile、同一套参数。2.9 倍的差距完全来自有多少专家常驻内存。
实际结论：**启动前先关掉其他程序。** 浏览器和聊天软件占的那几个 GB，就是 68 和 194 的差别。

这也说明前面那个 profile 对比是有效的：那次对比的两组都跑在约 10.5 GiB 的 arena 下。

## 已切换到 UD-IQ4_XS（2026-12-09）

本文最初用的是 UD-Q4_K_XL。现在换成了 **UD-IQ4_XS**——不是因为它单 token 更快，
而是因为它的专家 arena 真的装得下。

| | UD-Q4_K_XL | UD-IQ4_XS |
|---|---:|---:|
| trunk40 体积 | 22.47 GB | 18.55 GB |
| 内存专家 arena | 19.92 GiB | **16.25 GiB** |
| 约 19 GB 空闲内存时能否跑满 | 不能 → 回退读文件，**68 tok/s** | **能 → ~260 tok/s** |
| 完整 arena 时的 decode | ~150-194 tok/s（单次） | **~260 tok/s**（可复现） |
| 显存专家槽位 | 约 3,468 | 约 4,220 |

重点看第三行：**两者都能跑满时，速度是一样的**。区别在于 32 GB 的机器经常只有约 19 GB 空闲、
很难有 20 GB 以上，所以 IQ4_XS 在日常使用中能落到快路径，而 Q4_K_XL 会悄悄回退。

### IQ4_XS 独有的坑：2288 个碎片化锁页区段

直接把 Q4_K_XL 的 `STRATA_ARENA_PIN_GIB=6` 沿用到 IQ4_XS，启动会**卡死**在
`capturing the 1-token window`，引擎日志里是：

```
expert arena: locked 10499 MiB in 2288 regions   <- 卡死
expert arena: locked 14597 MiB in 629 regions    <- 正常启动
```

IQ4_NL 的分组量化把 arena 切成了几千个锁页区段。把锁页上限降到 **2 GiB**，区段降到 629，
启动就稳定了。稳态经三轮独立回测确认（262.5 / 262.2 / 259.7 tok/s）。早先同一量化单次测得的 151.9 tok/s 是环境离群值，与 MTP 无关。带视觉的端到端速度：116–127 tok/s。

### 新版 MTP 在 IQ4_XS 上没有收益（双侧等量样本）

0.2.29 说明称新草稿层在 AMD 卡上提升 6.8%–13%。本机实测，每侧 32 次请求
（同一语料跑满 2–3 轮，其余配置完全一致）：

| 草稿头 | 各轮 decode | 总体 | 草稿接受率 |
|---|---|---:|---:|
| 原始（`mtp-rt-iq4nl`，当前生产） | 260.9 / 265.7 tok/s | **263.3 tok/s** | **83.2%** |
| 新版 2026-12-07（`mtp-rt-iq4xs`） | 262.5 / 262.2 tok/s | 262.3 tok/s | 81.4% |

+0.4% 落在本机噪声范围内（单次测量在 68–260 tok/s 之间大幅波动，取决于内存状态）。
**复现不出来，不等于官方数据是假的**：

- 那些数字随 **引擎 0.1.77 发布，且是 NVIDIA 专属**。AMD 最新的 HIP 引擎是 0.1.75.1
  （0.2.29 的 feed 里 HIP 包还停在 0.1.73），所以本机无法复现那个组合；
- 他表里的 AMD 行是 GSQ-RCO IQ2_S/IQ3_XXS/IQ3_S、Compact、Ultra，不是消融版上的 UD-IQ4_XS；
- 官方走 Control 原生使用草稿头，我们是经 `qwen4_mtp_rt.py` 重量化成 IQ4_NL。

我们用新头时接受率反而更低，这与之前的发现一致：它对这个特定底座就是预测得更差。
**当前默认已切到新头。** 既然两者性能等价，就先用新权重跑着，这样等 AMD 版引擎带上 0.1.77 的 MTP 路径时可以直接吃到收益。
回滚只需一行：把 `--mtp` 指回 `mtp-rt-iq4nl`（旧包在磁盘上），代价是放弃那 1.8 个点的接受率。
质量代价见下方 Strata 官方 QUANTS 表：同 top token 从 93.09% 降到 88.91%，平均 KL 从 0.056 升到 0.101。
对代码和运维这类问答，实际体感差异很小。
## 新版 MTP 草稿层（Qwen 2026-12-07）：两种形式都更差

Strata 0.2.29 随附了 Qwen 的新版 MTP 草稿层，官方称 AMD 卡上提升 6.8%–13%；Qwen 在 2026-12-07
更新了官方草稿头。我们针对同一套 16 条语料测了**三种**草稿头。

草稿接受率是与 arena 无关的指标（只取决于草稿头对目标模型的预测能力），所以看这一列：

| 草稿头 | 草稿接受率 | Decode | 该轮 RAM arena |
|---|---:|---:|---:|
| **原始（shard 1 内自带）** | **86.1%** | 68.1 tok/s | 6.41 GiB |
| 新官方独立文件 `MTP/mtp-...-Q8_0.gguf`（1.9 GB） | 81.0% | 68.0 tok/s | 6.44 GiB |
| 新官方经 `BPDELTA1` 补丁打回消融版 shard | 81.3% | 150.8 tok/s | 10.07 GiB |

**Decode 那列在行之间不可比**——它反映的是 RAM arena 大小，不是草稿头。要看的是接受率列。
两个新草稿头都落在 81% 附近，原始的是 86%，说明原始的更契合我们的底座。

第三行用的是消融版作者自己的补丁（`SC117/...-UD-GGUF/mtp_patch/`），它把 shard 1 里的
`blk.40.*` 替换为 2026-12-07 的权重，同时保留消融底座。补丁应用得很干净
（`--dry-run` 确认我们 shard 的 SHA-256 完全匹配，30 个区段、594 MB），但**没有帮助**：
接受率 81.3%，与独立文件在统计上没有区别。

所以消融多半不是掉点的主因，新草稿头本身调得不一样。**保留了原始那个。**
## 引擎升级到 0.1.79（2026-12-12）：同会话对照下 decode +17%

Strata v0.2.30 给 AMD 发了 0.1.79 引擎。注意它的 `strata-feed.json` 里 HIP 包还停在 0.1.73——
新 AMD 包只存在于 release 资产里：`strata-q4-lite-0.1.79-windows-x86_64-hip-rx9070.tar.gz`（526 MB）。

换上去后，同一会话内背靠背跑同一套 16 条语料，各 3 轮：

| 引擎 | decode | 草稿接受率 |
|---|---:|---:|
| 0.1.75.1（对照） | 132.0 tok/s（134.4 / 129.2 / 132.5） | 81.9% |
| **0.1.79** | **155.2 tok/s（157.4 / 152.4 / 155.4）** | 82.4% |

prefill 基本不变（1180 -> 1158 tok/s）。配置无需改动：我们用到的参数全部保留，
被移除的 4 个（`--loop-cd-*`、`--no-token-graph`）我们从未使用。

> **方法论警告。** 这台机器的绝对数字会随状态在 68-263 tok/s 之间漂移，单次测量毫无意义。
> 我最初看到新版 155、旧版 262，差点判定为回退；随后同一时段对旧引擎做对照，测出 132，
> 才把 155 正名为 +17%。务必背靠背对比，不要跨时段比。

## Prefill：`--prefill` 调到 16384（长 prompt +21%）

同一份 14,723 token 的 prompt，只改 chunk 大小：

| `--prefill` | prefill |
|---|---:|
| 4096 | 974.4 tok/s |
| **16384（当前）** | **1179.5 tok/s** |

3.8K 的 prompt 下两者完全一样（1120.7 vs 1125.1）——**prompt 比 chunk 短时这个参数不起作用**，
所以它只对长文档有意义。

本机 prefill 稳态约 1120–1180 tok/s，且不随长度衰减（3.8K → 1125，14.7K → 1179）。

别拿别处传的 4500–4900 tok/s 当目标：那是 7900 XTX（24 GB 显存）的成绩。多出来的 8 GB 显存
意味着更大的 prefill 批和缓冲，不是我们少开了一个开关。
## STRATA_ARENA_PIN_GIB：已调到 13（0.1.79 实测）

0.1.79 上重新扫了这个参数。同一会话内、16 条语料 × 2 轮，decode：

| pin GiB | arena 锁定 | 被 pin 的非驻留专家 | decode |
|---:|---:|---:|---:|
| 2  | 14597 MiB (629 区段)  | 32.9% | 121.6 tok/s |
| 6  | 10499 MiB (2288 区段) | 98.7% | 119.9 |
| 8  | 8453 MiB (2027)       | 100%  | 119.8 |
| 10 | 6402 MiB (1704)       | 100%  | 121.4 |
| 12 | 4361 MiB (1344)       | 100%  | 125.5 / 126.6 |
| **13** | 3332 MiB (1119)   | 100%  | **128.8 / 128.8** |
| 14 | 2658 MiB (961)        | 100%  | 崩溃 |
| 16 | 2658 MiB (961)        | 100%  | 崩溃 |

规律：pin 越高，引擎锁进页锁定内存的专家越多（2 GiB -> 32.9%，6 GiB 以上 -> 100%），
但同时把 arena 本身的锁定区域压小。到 13 收益到顶；14 和 16 会在跑请求时崩：
`prefill: the QSA step records' upload failed` + `hipModuleUnload: unspecified launch failure`
（引擎日志 `the engine stopped 3 times in 10 minutes`）。**不要超过 13。**

> 早先在 0.1.75.1 上，pin=6 时 IQ4_XS 的 arena 会被切成 2288 个碎片区段并卡在
> `capturing the 1-token window`，当时只能把 pin 压到 2 才起得来。0.1.79 上这个现象没有再出现
> （pin=6 起得来），所以才重新调高了。

## 引擎 0.1.84（2026-12-18）：prefill ×3.7、decode +4.8% —— 以及包名陷阱

Strata v0.2.34 发的是引擎 0.1.84。Windows RX 9070 (gfx1201) 有两个包：

- `strata-engine-0.1.84-windows-x86_64-hip-rx9070.tar.gz` —— 编的是 Flash-Next 几何（n_embd 2560、n_ff 640）。
  加载我们的 IQ4_XS 会报 `native experts: expert geometry is not whole blocks` 并退出（640 % 256 != 0）。
- `strata-q4-lite-0.1.84-windows-x86_64-hip-rx9070.tar.gz` —— 编的是 q4_lite 几何（n_embd 2048、n_ff 512）。要装这个。

之前 0.1.81 的失败也是这个原因：装成了 strata-engine 包。`H`/`FF` 是编译期常量 `strata::core::kCompiledGeometry`。

同会话对照（pin=13，16 条语料 × 2 轮）：

| 引擎 | decode | prefill（14.7K prompt） |
|---|---:|---:|
| 0.1.79 | 124.3 tok/s | 1182 tok/s |
| **0.1.84** | **130.3 / 129.9 tok/s** | **4381 / 4269 tok/s** |

0.1.84 在 gfx1201 Windows 上默认开启了 WMMA prompt attention（0.1.79 默认关）。51,246 token 的 prompt 用 12.0 秒（4269 tok/s）读完。视觉正常（读到 STRATA-4471）。

## `--spec 4`（+16%）与 DFlash2（更慢）

0.1.84 上的 MTP 窗口扫描（同会话，16 条语料 × 2 轮）：

| `--spec` | decode |
|---:|---:|
| 2 | ~130 tok/s |
| 3 | 142.8 |
| **4** | **151.0**（150.4 / 151.6） |
| 5 | 148.1 |

`--spec 4` 现在是默认值（0.2.33 的说明也写了 RDNA4 默认 4）。

DFlash2：草稿是 `RadixArk/Qwen4-35B-A3B-Dflash2` 的 `model.safetensors`（790 MB），用 terminal/tools/dflash2_pack.py（v0.2.34）打成 539.4 MB 的 .pack；配置里写 `"drafting": "dflash2"` + `"draft_model": "<pack>"`（server 会加 `--draft dflash2 --draft-model ... --draft-fallback none --spec 6 --draft-conf 0.35`）。实测 **145.0 / 147.4 tok/s**（接受率 58–60%），对比 MTP `--spec 4` 的 151.0 —— **DFlash2 慢 3–4%**，所以保留 MTP。

注意：0.2.33 之前的 terminal 代码会拒绝 Qwen4 的 DFlash2（"DFlash2 is for Qwen3.8-Flash-Next only" / "isn't available on this graphics card"）。v0.2.34 通过 `draft_model` 配置键放行。

0.1.84 上试过的环境开关：`STRATA_ROUTE_TAIL_SKIP=7` → 132.4（+1.6%，噪声内，未采用）；`STRATA_PCIE_FAST_LINK=1` → 122.0（更慢）；`STRATA_HIP_MMVQ_IL=1` → 130.1（持平）。

## 试过但无效的路

- `--vram-reserve-mib 1280` —— 见上，慢 2–3 倍。
- `--spec 3` —— 窗口更宽，反而更慢。
- 调 `STRATA_RESIDENT_HEADROOM_GIB` —— 引擎反正会按空闲内存重算 arena，这个旋钮不可靠；
  稳定的是 `STRATA_ARENA_PIN_GIB`。
- 用 `collect_profile_traces.py` 的 generate 模式 —— **每条提示词**都要重新加载
  19.92 GiB 模型。改用服务实例上的 `--dump-routing`。
- 靠降量化提速度（见上表）。

## 硬件天花板

专家 arena 需要 **19.92 GiB**，而显存专家缓存只有 **约 6.7 GiB**。也就是约三分之二的
专家要从 DDR5（~96 GB/s）读取，而不是显存（640 GB/s）。
Strata 官方文档也写明：decode 只跑到带宽理论界的 35–40%，而且"每种量化格式都如此"——
所以剩余空间在内核，不在配置。

真正的下一步是换 24 GB 显存的卡，而不是再调一个参数。

---

## 注意事项

- 单机、单轮测量，跑在普通 Windows 桌面上，不是隔离的服务器环境。
- 热度 profile 只用了 **16 条模拟请求**训练，覆盖 Java 后端、Vue 前端、Linux 运维。
  你的真实流量不一样时收益会打折——建议真实用一两周后重训一次。
- 均匀 profile 的基线是在 `--dump-routing` 开启状态下采的。转储本身不会造成额外的
  SSD 专家读取（那是引擎自己的计数器），但精确倍数可能有几个百分点偏差。
- 绝对 tok/s 高度依赖专家缓存命中率，而命中率依赖内容。这台机器上不同提示词
  端到端大致落在 55–105 tok/s。

## 参考

- [wiseaser/qwen4-35b-on-8gb-vram-80toks](https://github.com/wiseaser/qwen4-35b-on-8gb-vram-80toks) ——
  一份 CUDA / 8 GB 的记录，提示了 MTP 这个缺失项；但它的显存预留值在 AMD 上不适用。
- Strata：https://github.com/Niko1221/Strata
