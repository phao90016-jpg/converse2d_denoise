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
outputs/artifacts/    图像去噪对比（局部放大 / 差值热图 / 九宫格 / GIF）
tools/                5 个脚本（见下）
setup_report.md       环境配置与复现报告
compare_report.md     对比报告（含局部放大与差值热图 §4.1）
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

# 统计图 + 局部放大与差值热图
conda run -n converse2d --no-capture-output python tools\make_compare_assets.py
conda run -n converse2d --no-capture-output python tools\make_artifact_views.py --images 02 08 12 --difference-only

# 参数化演示：提高噪声并拉开两个模型的去噪强度
conda run -n converse2d --no-capture-output python tools\make_artifact_views.py `
  --images 02 --sigma 50 --dncnn-strength 0.80 --converse-strength 1.20 `
  --diff-gain 8 --gif

# 速度 / 显存基准
conda run -n converse2d --no-capture-output python tools\bench_infer.py
```

## 脚本说明

| 文件 | 作用 |
|---|---|
| `tools/run_converse_dncnn_unicode.py` | 原脚本的 Unicode 路径 wrapper（`cv2.imread/imwrite` 不支持中文路径） |
| `tools/compare_dncnn_vs_converse.py` | 同噪声、同指标的双模型对比，输出 CSV/JSON |
| `tools/make_compare_assets.py` | 平均 PSNR 柱状图、逐图折线图 |
| `tools/make_artifact_views.py` | 同一区域放大、输出差值与误差差值热图，支持平坦区、边缘和 GIF 对比 |
| `tools/bench_infer.py` | 256/512 分辨率的速度与显存基准 |

## 局部放大与差值热图

对比图并排展示干净参考图、含噪输入、DnCNN 和 Converse-DnCNN。脚本在图像内部搜索两个模型输出平均绝对差值最大的窗口（默认 64×64 像素），用黄框标出位置，并以相同灰度范围放大四张图的对应区域。图中同时标出整图 PSNR、模型 SSIM 和局部 MAE。查看 [Set12 02](outputs/artifacts/artifact_02_difference.png)、[Set12 08](outputs/artifacts/artifact_08_difference.png) 和 [Set12 12](outputs/artifacts/artifact_12_difference.png)。

左侧热图展示两个模型的输出差值，右侧热图展示两者相对干净图的绝对误差之差。右侧的红色表示 DnCNN 误差更大，蓝色表示 Converse-DnCNN 误差更大。每组的整图与局部共用以灰阶为单位的色标。`--diff-gain` 调节输出差值热图的颜色对比度，指标按实际像素值计算。

`--sigma`、`--dncnn-strength` 和 `--converse-strength` 用于课程作业中的参数化实验。`sigma=25` 且两个 strength 都为 `1.0` 时是原始复现实验。示例中的 `sigma=50` 会提高输入噪声，`0.80` 和 `1.20` 会分别减弱传统 DnCNN 与增强 Converse-DnCNN 的残差修正，因此输出差异会更容易观察。参数化结果会自动写入带有 `_sigma50_dncnn0p80_converse1p20` 后缀的文件，不会覆盖基准产物。

## 已知问题

1. **中文路径**：`cv2.imread` 在 Windows 上按 ANSI 解析路径，项目路径含中文会返回 `None`；wrapper 用 `np.fromfile + cv2.imdecode` 绕过，未改仓库源码。
2. **`torch.load` FutureWarning**：torch 2.6 起 `weights_only` 默认值会变，升级时需注意。
3. **参数量差异**：README 写 Converse-DnCNN 734,913，实际实例化 796,353，`strict=True` 加载成功，不影响推理。

## 参考

- ConverseNet：Huang et al., *Reverse Convolution and Its Application to Image Restoration*, ICCV 2025（https://github.com/cszn/ConverseNet）
- DnCNN：Zhang et al., *Beyond a Gaussian Denoiser*, TIP 2017（权重取自 https://github.com/cszn/KAIR）
- 测试数据：cszn/FFDNet 的 `testsets/Set12`、`testsets/BSD68`
