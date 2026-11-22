# Converse-DnCNN 去噪复现与对比（智能计算系统 课程项目）

在本地复现 **ConverseNet** 的 Converse-DnCNN 灰度高斯去噪，并与传统基线 **DnCNN** 做同口径对比。

## 结果摘要（σ=25，NVIDIA RTX 4060 Laptop）

| 数据集 | Noisy | DnCNN | Converse-DnCNN | 增益 |
|---|---|---|---|---|
| Set12 (12 张) | 20.37 dB | 30.43 dB / 0.8617 | **30.70 dB / 0.8683** | **+0.27 dB** |
| BSD68 (68 张) | 20.50 dB | 29.23 dB / 0.8279 | **29.36 dB / 0.8330** | **+0.13 dB** |

- DnCNN 复现值与论文表格一致（30.43 / 29.23），Converse 与官方脚本日志一致（30.70）→ 链路可信
- 代价：Converse 参数 796K（DnCNN 555K），推理慢 160–340 倍，512×512 峰值显存 3.2 GB

## 目录结构

```
repo/ConverseNet/     ConverseNet 源码 + 4 个预训练权重（上游 commit 368aa39）
repo/DnCNN/           仅入库 model_zoo/dncnn_25.pth（KAIR 来源，2.2 MB）
data/denoise/Set12/   12 张测试图
data/denoise/BSD68/   68 张测试图
outputs/smoke_test/   冒烟测试输出（12 张 PNG + 日志）
outputs/compare/      对比指标 CSV/JSON 与统计图
outputs/artifacts/    伪影放大对比图（对比度拉伸 / 九宫格 / GIF）
tools/                5 个脚本（见下）
setup_report.md       环境配置与复现报告
compare_report.md     对比报告（含伪影分析 §4.1）
```

`data/FFDNet/`、`repo/DnCNN/` 的其余部分被 `.gitignore` 排除：前者只是数据来源（数据已提取到 `data/denoise`），后者 165 MB 多为 MATLAB 训练代码，复现只需其中的 `dncnn_25.pth`。

## 环境

```
conda create -n converse2d python=3.10 -y
conda run -n converse2d python -m pip install torch==2.4.0 torchvision==0.19.0 \
    --index-url https://download.pytorch.org/whl/cu124
conda run -n converse2d python -m pip install "numpy==1.26.4" opencv-python scikit-image \
    matplotlib tqdm pillow scipy
```

- **`numpy` 必须 <2**：torch 2.4.0 是 NumPy 1.x 编译的，用 2.x 会导致 `Failed to initialize NumPy`
- 官方没有 `torch 2.3.0 + cu124`（cu124 从 2.4.0 才有），所以用 2.4.0
- 国内网络下 `git clone` / `pip` 可能需要走本地代理，见 `setup_report.md` §8

## 复现命令

```powershell
# 冒烟测试：Set12 全量、σ=25（Windows 中文路径需用 wrapper，见下）
conda run -n converse2d --no-capture-output python tools\run_converse_dncnn_unicode.py `
  --model_name converse_dncnn --testset_name set12 --noise_level_img 25 `
  --testsets data\denoise --results outputs\smoke_test

# 对比：DnCNN vs Converse-DnCNN
conda run -n converse2d --no-capture-output python tools\compare_dncnn_vs_converse.py --set set12 --sigma 25
conda run -n converse2d --no-capture-output python tools\compare_dncnn_vs_converse.py --set bsd68 --sigma 25

# 统计图 + 伪影视图
conda run -n converse2d --no-capture-output python tools\make_compare_assets.py
conda run -n converse2d --no-capture-output python tools\make_artifact_views.py --images 02 08 12 --gif

# 速度 / 显存基准
conda run -n converse2d --no-capture-output python tools\bench_infer.py
```

## 脚本说明

| 文件 | 作用 |
|---|---|
| `tools/run_converse_dncnn_unicode.py` | 原脚本的 Unicode 路径 wrapper（`cv2.imread/imwrite` 不支持中文路径） |
| `tools/compare_dncnn_vs_converse.py` | 同噪声、同指标的双模型对比，输出 CSV/JSON |
| `tools/make_compare_assets.py` | 平均 PSNR 柱状图、逐图折线图 |
| `tools/make_artifact_views.py` | 伪影放大图：平坦区对比度拉伸 + 6× 放大 + 误差热图 + GIF |
| `tools/bench_infer.py` | 256/512 分辨率的速度与显存基准 |

## 已知问题

1. **中文路径**：`cv2.imread` 在 Windows 上按 ANSI 解析路径，项目路径含中文会返回 `None`；wrapper 用 `np.fromfile + cv2.imdecode` 绕过，未改仓库源码。
2. **`torch.load` FutureWarning**：torch 2.6 起 `weights_only` 默认值会变，升级时需注意。
3. **参数量差异**：README 写 Converse-DnCNN 734,913，实际实例化 796,353，`strict=True` 加载成功，不影响推理。

## 参考

- ConverseNet：Huang et al., *Reverse Convolution and Its Application to Image Restoration*, ICCV 2025（https://github.com/cszn/ConverseNet）
- DnCNN：Zhang et al., *Beyond a Gaussian Denoiser*, TIP 2017（权重取自 https://github.com/cszn/KAIR）
- 测试数据：cszn/FFDNet 的 `testsets/Set12`、`testsets/BSD68`
