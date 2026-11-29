# 传统 DnCNN vs Converse-DnCNN 去噪对比报告

- 项目根目录：`C:\Users\彭浩\Desktop\workspace\智能计算系统\converse2d_denoise`（2026-11-21 从上级目录整体迁入）
- 生成时间：2026-11-21
- 设备：NVIDIA GeForce RTX 4060 Laptop GPU（8 GB）/ torch 2.4.0+cu124 / 环境 `converse2d`
- 结论：**Converse-DnCNN 在 σ=25 高斯去噪上稳定优于传统 DnCNN（Set12 +0.27 dB，BSD68 +0.13 dB），但推理慢 160–340 倍、显存高 8–24 倍**

---

## 1. 对比协议（为什么这个对比是公平的）

| 项目 | 做法 |
|---|---|
| 噪声 | 与两个官方脚本完全一致：`np.random.seed(0)` → `np.random.normal(0, σ/255, shape)`，两个模型喂**同一张**含噪图 |
| 模型输入 | **未量化**的 float32 噪声图（官方脚本就是这样喂的；若先 round 成 uint8 再送入，Converse 会同口径掉 ~0.1 dB，属于错误做法） |
| 指标 | 直接 import ConverseNet 的 `utils.utils_image.calculate_psnr / calculate_ssim`，与官方日志同实现，`border=0` |
| 输出 | 模型输出 clamp 到 [0,1] 后 round 成 uint8 再算 PSNR/SSIM（与 `tensor2uint` 一致） |
| 推理 | 单张、单次前向，不启用脚本里的 `--x8` 多次测试增强 |
| DnCNN 权重 | KAIR `model_zoo/dncnn_25.pth`（17 层、BN 已合并、`act_mode='R'`、残差学习 `out = x - net(x)`，555,137 参数） |
| Converse 权重 | `repo/ConverseNet/model_zoo/converse_dncnn.pth`（796,353 参数） |

## 2. 结果总表（σ=25，灰度）

| 数据集 | 方法 | 平均 PSNR (dB) | 平均 SSIM |
|---|---|---|---|
| Set12 | Noisy | 20.37 | — |
| Set12 | DnCNN | 30.43 | 0.8617 |
| Set12 | **Converse-DnCNN** | **30.70** | **0.8683** |
| BSD68 | Noisy | 20.50 | — |
| BSD68 | DnCNN | 29.23 | 0.8279 |
| BSD68 | **Converse-DnCNN** | **29.36** | **0.8330** |

![平均 PSNR 对比](outputs/compare/fig_avg_psnr.png)

逐图差异（Converse − DnCNN）：

| 数据集 | 提升 | 持平 | 退步 | 平均增益 | 最大增益 / 最大退步 |
|---|---|---|---|---|---|
| Set12（12 张） | **12** | 0 | 0 | **+0.267 dB** | +0.503 / +0.112 dB |
| BSD68（68 张） | **67** | 0 | 1 | **+0.130 dB** | +0.663 / −0.007 dB |

唯一的退步是 BSD68 `test032.png`（29.31 → 29.30，−0.007 dB），属于数值噪声级别，可忽略。

![BSD68 逐图 PSNR](outputs/compare/fig_per_image_psnr.png)

## 3. Set12 逐图明细（σ=25）

| 图像 | DnCNN PSNR | DnCNN SSIM | Converse PSNR | Converse SSIM | ΔPSNR |
|---|---|---|---|---|---|
| 01.png | 30.21 | 0.8753 | 30.44 | 0.8806 | +0.23 |
| 02.png | 33.10 | 0.8611 | 33.60 | 0.8654 | +0.50 |
| 03.png | 30.82 | 0.8787 | 31.09 | 0.8838 | +0.27 |
| 04.png | 29.36 | 0.8673 | 29.58 | 0.8705 | +0.22 |
| 05.png | 30.41 | 0.9204 | 30.55 | 0.9253 | +0.14 |
| 06.png | 29.07 | 0.8688 | 29.27 | 0.8734 | +0.20 |
| 07.png | 29.44 | 0.8618 | 29.58 | 0.8644 | +0.14 |
| 08.png | 32.41 | 0.8686 | 32.80 | 0.8786 | +0.39 |
| 09.png | 30.01 | 0.8786 | 30.41 | 0.8907 | +0.40 |
| 10.png | 30.20 | 0.8095 | 30.45 | 0.8198 | +0.25 |
| 11.png | 30.08 | 0.8216 | 30.19 | 0.8257 | +0.11 |
| 12.png | 30.08 | 0.8281 | 30.42 | 0.8419 | +0.34 |
| **平均** | **30.43** | **0.8617** | **30.70** | **0.8683** | **+0.27** |

## 4. 视觉对比

### 4.1 局部放大与差值热图

在同一张含噪图（σ=25，seed=0）上运行两个模型，从图像内部选出两者输出平均绝对差值最大的 64×64 窗口。黄框标出该窗口，第二行以相同灰度范围和最近邻插值放大四张图的同一区域。

![Set12 02 整图、局部放大和差值热图](outputs/artifacts/artifact_02_difference.png)

左下热图以 **Converse − DnCNN** 显示两个输出在哪些像素上有差异。右下热图绘制 **|DnCNN − GT| − |Converse − GT|**，红色表示该像素的 DnCNN 误差更大，蓝色表示 Converse-DnCNN 误差更大。同组的整图和局部共用色标。

在 Set12 02 的屋檐局部，DnCNN 和 Converse-DnCNN 的 MAE 分别为 **5.63** 和 **5.03** 个灰阶，整图 PSNR 分别为 **33.10** 和 **33.60 dB**。另外两张样例见 [Set12 08](outputs/artifacts/artifact_08_difference.png) 和 [Set12 12](outputs/artifacts/artifact_12_difference.png)。

本节图片来自 CPU 复跑。02 图的 Converse-DnCNN SSIM 为 0.8655，§3 的原 GPU 实验为 0.8654。

### 4.2 原三联图

同一噪声实例（seed=0, σ=25），上排原尺寸，下排 3× 局部放大（crop 64–160）。

**Set12 01.png（cameraman）**

![Set12 01 三联对比](outputs/compare/01_sigma25_triptych.png)

**BSD68 test001.png**

![BSD68 test001 三联对比](outputs/compare/test001_sigma25_triptych.png)

原尺寸下两者的差别较小，§4.1 的局部图和 §4.3 的灰度拉伸图可以显示更多细节。

### 4.3 伪影放大对比（"一眼可见"版）

**为什么原图看不出**：两模型 PSNR 只差 0.2–0.5 dB，逐像素平均差异只有 3.6–3.9 灰阶，1:1 显示时人眼无法分辨。所以用三种手段把差异"提"出来：

1. **平坦区对比度拉伸**：自动找 GT 局部标准差最小的 48×48 窗口（天空/墙面这种本应均匀的区域），把显示范围压到该窗口自身的十几级灰度内 → 1 个灰阶的差异就被放大成可见色块。
2. **6×/10× nearest 放大**：不插值，保留真实像素格，避免重采样把伪影抹平。
3. **误差 ×8 热图 + 误差差图**：`|输出−GT|` 统一放大 8 倍、共用色标；右下角 `|DnCNN−GT| − |Converse−GT|`，红色 = DnCNN 更差。

**主推图（Set12 02，平坦区对比拉伸）**

![伪影对比 02 大图](outputs/artifacts/artifact_02_big.png)

一眼能看到的结论：
- **左（GT）**：干净天空本身带细密颗粒，local std **1.34**
- **中（DnCNN）**：颗粒没清干净，还留下**大片低频斑驳（mottling）**，std **1.41** 甚至略高于 GT —— 典型的 DnCNN 涂抹不均伪影
- **右（Converse-DnCNN）**：几乎被压成平板，std **0.78**（不到 GT 的 60%），细颗粒被抹光，呈**塑料感/蜡像感**（over-smoothing）

**完整九宫格（平坦区 + 边缘区 + 误差热图 + 误差差图）**

![伪影对比 02 九宫格](outputs/artifacts/artifact_02.png)

**边缘区放大（看锯齿 / 振铃）**

![伪影对比 02 边缘](outputs/artifacts/artifact_02_big_edge.png)

**三张图的量化指标**（窗口自动选取，三个面板同窗口）

| 图像 | PSNR（DnCNN → Converse） | 平坦区 local std（GT / DnCNN / Converse） | 边缘区 edge energy（GT / DnCNN / Converse） |
|---|---|---|---|
| Set12 02 | 33.10 → **33.60** | 1.34 / 1.41 / **0.78** | 117.7 / 107.8 / 105.0 |
| Set12 08 | 32.41 → **32.80** | 3.32 / 1.85 / 1.80 | 166.2 / 148.2 / 148.9 |
| Set12 12 | 30.08 → **30.42** | 3.76 / 3.12 / 2.76 | 195.8 / 180.6 / 182.2 |

解读：
- **平坦区**是差异最明显的地方：DnCNN 的 std 常常接近甚至超过 GT（残留噪声 + 斑驳），Converse 系统性低于 GT（过度平滑）。02 最典型（1.41 vs 0.78）。
- **边缘区**两者差距很小且方向不稳定（02 上 DnCNN 略高 107.8 vs 105.0，12 上 Converse 略高 182.2 vs 180.6）→ Converse 的优势主要在平坦区更干净，而不是"边缘一定更锐"。
- **诚实说明**：拉伸视图里的"块状台阶"有相当一部分是 **uint8 量化的 1 灰阶台阶被放大**，不是模型额外造出的伪影；但"斑驳 vs 平板"这个低频差异是真实存在的。

**动态版**：`outputs/artifacts/artifact_02_flip.gif`（每 1 秒在 DnCNN / Converse 的拉伸平坦区之间切换，投影时最直观）。


## 5. 与官方数字的交叉验证

| 参考 | 官方/论文 | 本次复现 | 结论 |
|---|---|---|---|
| DnCNN，Set12，σ=25 | 30.43（DnCNN 论文 Table） | **30.43** | ✅ 完全一致 |
| DnCNN，BSD68，σ=25 | 29.23 | **29.23** | ✅ 完全一致 |
| Converse-DnCNN，Set12，σ=25 | 30.70（仓库脚本日志） | **30.70** | ✅ 完全一致 |
| Converse-DnCNN，BSD68，σ=25 | ≈29.36（README PSNR 图） | **29.36** | ✅ 一致 |

两条独立链路（自家脚本 + 本对比脚本）给出同一 Converse 结果，且 DnCNN 精确复现论文值 —— 说明数据、噪声协议、指标实现都没问题。

## 6. 代价：参数量、显存与速度

同机、batch=1、3 次 warmup 后取 10 次中位数（笔记本 GPU，频率随温度波动，绝对值可差 ±2×，倍数关系稳定）：

| 模型 | 参数量 | 256×256 | 512×512 | 峰值显存 @256 | 峰值显存 @512 |
|---|---|---|---|---|---|
| DnCNN | 555,137 | 8.6 ms | 51.6 ms | 38 MiB | 135 MiB |
| Converse-DnCNN | 796,353 | 1,394 ms | 17,516 ms | 915 MiB | 3,212 MiB |
| 倍数 | 1.43× | **162×** | **340×** | 24× | 24× |

> 说明：`outputs/compare/*_metrics.csv` 里的 `ms_*` 列是**单次**实测（含首次调用的 plan/缓存开销），噪声大，正式测速请看本节这张表。

性能瓶颈很明确：每个 `Converse2D` 要在 128 通道、padding 后尺寸上做 3 次 FFT（复数张量），20 个 block 串起来 → 大量显存带宽 + 复数内存分配。512² 时单张中间张量约 281 MB，峰值 3.2 GB。

## 7. 复现命令

```powershell
# Set12 对比（生成 CSV + 前 2 张三联图）
conda run -n converse2d --no-capture-output python tools\compare_dncnn_vs_converse.py --set set12 --sigma 25

# BSD68 对比
conda run -n converse2d --no-capture-output python tools\compare_dncnn_vs_converse.py --set bsd68 --sigma 25 --figures 3

# 汇总表与统计图
conda run -n converse2d --no-capture-output python tools\make_compare_assets.py

# 局部放大与差值热图
conda run -n converse2d --no-capture-output python tools\make_artifact_views.py --images 02 08 12 --difference-only

# 速度/显存基准
conda run -n converse2d --no-capture-output python tools\bench_infer.py
```

## 8. 产物清单

| 文件 | 内容 |
|---|---|
| `outputs/compare/set12_sigma25_metrics.csv` | Set12 逐图 PSNR/SSIM/耗时 |
| `outputs/compare/bsd68_sigma25_metrics.csv` | BSD68 逐图 PSNR/SSIM/耗时 |
| `outputs/compare/*_summary.json` | 汇总指标 |
| `outputs/compare/fig_avg_psnr.png` | 平均 PSNR 柱状图 |
| `outputs/compare/fig_per_image_psnr.png` | BSD68 逐图 PSNR 折线 |
| `outputs/compare/01_sigma25_triptych.png` | Set12 01 三联图（含 3× 放大） |
| `outputs/compare/02_sigma25_triptych.png` | Set12 02 三联图 |
| `outputs/compare/test00{1,2,3}_sigma25_triptych.png` | BSD68 三联图 |
| `tools/compare_dncnn_vs_converse.py` | 对比主脚本 |
| `tools/make_compare_assets.py` | 统计表/图生成 |
| `tools/bench_infer.py` | 速度/显存基准 |
| `outputs/artifacts/artifact_{02,08,12}_difference.png` | 整图、同位置局部放大、输出差值与误差差值热图 |
| `outputs/artifacts/artifact_{02,08,12}_big.png` | 平坦区 3 联对比（对比度拉伸，演示首选） |
| `outputs/artifacts/artifact_{02,08,12}_big_edge.png` | 边缘区 3 联对比（6× 放大） |
| `outputs/artifacts/artifact_{02,08,12}.png` | 九宫格：平坦区 / 边缘区 / 误差 ×8 / 误差差图 |
| `outputs/artifacts/artifact_{02,08,12}_flip.gif` | 动态切换版（GIF） |
| `tools/make_artifact_views.py` | 伪影视图生成脚本 |
| `repo/DnCNN/model_zoo/dncnn_25.pth` | DnCNN 权重（2,224,903 B，来自 KAIR） |

## 9. 观察与解读

1. **提升幅度不大但一致**：Set12 +0.27 dB、BSD68 +0.13 dB，68 张里 67 张都提升。这与 ConverseNet 论文结论一致——reverse convolution 带来的是**结构性红利**，不是噪声级改进，主要在边缘/纹理处体现。
2. **参数量仅多 43%**（796K vs 555K），但计算量爆炸，因为 FFT 是 O(N log N) 且作用在 128 通道上，而 DnCNN 是 3×3 卷积堆叠。
3. **SSIM 提升比 PSNR 更明显**（Set12 0.8617→0.8683，BSD68 0.8279→0.8330），符合“结构更锐”的观感。
4. **部署角度看，Converse-DnCNN 目前不实用**（512² 单张 17.5 s / 3.2 GB）。若要做工程化，需要：减少 block 数、降低 FFT 通道数、或把 Converse2D 换成频域预计算/半精度。

## 10. 下一步建议

1. **补充 σ=15 / σ=50**：`--sigma 15`、`--sigma 50` 各跑一遍，看增益是否随噪声强度变化（需对应 `dncnn_15.pth` / `dncnn_50.pth`，目前只下了 σ=25）。
2. ~~做报告用的"放大局部 + 差值图"~~ **已完成**（§4.1、§4.3）：局部放大、差值热图、平坦区对比拉伸和 GIF。
3. **如果要写"效率 vs 效果"章节**，直接用第 6 节表格，并说明 8 GB 显存下 512² 已接近上限（3.2 GB / 8 GB）。
4. 可选：把 Converse 的 `--x8` 多次测试增强也跑一次，看 +x8 能再涨多少 dB（代价是 8 倍时间）。
