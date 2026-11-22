# ConverseNet / Converse-DnCNN 环境配置与复现报告

- 项目根目录：`C:\Users\彭浩\Desktop\workspace\智能计算系统\converse2d_denoise`（2026-11-21 从上级目录整体迁入）
- 目录结构：`repo/`（ConverseNet、DnCNN、FFDNet 三个仓库）｜`data/`（FFDNet 源 + denoise/Set12 + denoise/BSD68）｜`outputs/`（smoke_test、compare、artifacts）｜`tools/`（5 个脚本）｜`setup_report.md`（本文件）｜`compare_report.md`
- 报告生成时间：2026-11-21
- 结论：**GPU 环境可用、数据齐全、权重齐全、冒烟测试通过**（Set12 / σ=25 平均 PSNR **30.70 dB**）

---

## 1. 操作系统与 Shell

| 项目 | 值 |
|---|---|
| OS | Microsoft Windows 11 家庭中文版 |
| 版本 | 10.0.26200（Build 26200），64-bit |
| Shell | PowerShell 5.1.26100.9818（Desktop），默认 `cmd.exe` |
| WSL | 未使用（`WSL_DISTRO_NAME` 为空） |
| 主机名 | DESKTOP-RGSU1QH |

## 2. 工具版本

| 工具 | 版本 / 状态 |
|---|---|
| git | 2.49.0.windows.1（`C:\Program Files\Git\cmd\git.exe`） |
| conda | 25.5.1（`D:\anaconda3\Scripts\conda.exe`） |
| python（系统 PATH） | ⚠️ MSYS2 Python **3.14.5**，**无 pip** —— 未使用，全部通过 `conda run` 走独立环境 |
| nvidia-smi | NVIDIA-SMI 617.42 / KMD 617.42 / CUDA UMD **13.4** |
| nvcc | ❌ 未安装（推理不需要：PyTorch wheel 自带 CUDA runtime 与 cuDNN） |

## 3. GPU 与 PyTorch

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| 显存 | 8188 MiB（空闲约 8.1 GB） |
| 驱动支持的最高 CUDA | 13.4（向下兼容 cu124） |
| 计算能力 | sm_89 |
| torch | **2.4.0+cu124** |
| torchvision | 0.19.0+cu124 |
| torch.version.cuda | 12.4 |
| cuDNN | 90100 |
| torch.cuda.is_available() | **True** |
| 是否使用 GPU | **是**（完整 GPU 路径，无 CPU fallback） |

> 与原始要求的偏差：原计划 `torch 2.3.0 + CUDA 12.4`，但 PyTorch 官方 `cu124` 索引最早版本为 2.4.0（实测索引仅含 2.4.0/2.4.1/2.5.0/2.5.1/2.6.0），**2.3.0 不存在 cu124 wheel**。且仓库脚本头部自述环境即为 `PyTorch 2.4.0`，故经确认改用 2.4.0 + cu124。备选方案（未采用）：2.3.0 + cu121。

## 4. 仓库

| 项目 | 值 |
|---|---|
| 路径 | `repo\ConverseNet` |
| 来源 | `https://github.com/cszn/ConverseNet.git`（`--depth 1`） |
| 分支 | main |
| 提交哈希 | `368aa39cebaa075b04926264c7494d969e8ee835` |
| 提交时间 | 2025-08-15 10:02:38 +0800 |
| 大小 | 14.7 MB |
| README | ✅ `README.md` |
| 测试脚本 | ✅ `main_test_converse_dncnn.py`（另有两个 SR/去模糊脚本） |
| `model_zoo/` | ✅ 存在，4 个权重 |
| `requirements.txt` | ❌ 不存在（依赖按脚本 import 自行确定） |

### model_zoo 实际权重清单

| 文件 | 大小 (bytes) |
|---|---|
| `converse_dncnn.pth` | 3,281,914 |
| `conversenet.pth` | 1,007,994 |
| `converse_srresnet.pth` | 2,889,893 |
| `converse_usrnet.pth` | 1,276,538 |

## 5. 去噪数据

| 数据集 | 路径 | 文件数 | 大小 | 校验 |
|---|---|---|---|---|
| Set12 | `data\denoise\Set12` | **12**（`01.png`–`12.png`） | 1.1 MB | ✅ 与要求一致 |
| BSD68 | `data\denoise\BSD68` | **68**（`test001.png`–`test068.png`） | 6.2 MB | ✅ 与要求一致 |

- 来源：`https://github.com/cszn/FFDNet.git`（`--depth 1`，clone 于 `data\FFDNet`，commit `e787f46df2f374ff3591186706229cb9a0591fea`）
- 均为平铺目录、无子目录、`.png` 格式，与脚本 `util.get_image_paths` 兼容
- 未下载 DIV2K / GoPro / CBSD68 等其他数据集（FFDNet 仓库自带的其他测试集仅原样保留在 `data\FFDNet`，未复制）

## 6. Python 环境

| 项目 | 值 |
|---|---|
| 环境名 | `converse2d` |
| 路径 | `D:\anaconda3\envs\converse2d` |
| Python | 3.10.22 |
| 体积 | 4.91 GB |
| 安装方式 | 全部 `conda run -n converse2d python -m pip ...`，**未激活 shell、未全局安装** |

关键包：

```
torch          2.4.0+cu124
torchvision    0.19.0+cu124
numpy          1.26.4      # 刻意降级，见 §8
opencv-python  5.1.0.95
scikit-image   0.25.2
scipy          1.15.3
matplotlib     3.10.9
pillow         12.3.0
tqdm           4.70.1
```

## 7. 冒烟测试

### 实际执行命令

```powershell
conda run -n converse2d --no-capture-output python `
  "C:\Users\彭浩\Desktop\workspace\智能计算系统\converse2d_denoise\tools\run_converse_dncnn_unicode.py" `
  --model_name converse_dncnn `
  --testset_name set12 `
  --noise_level_img 25 `
  --testsets "C:\Users\彭浩\Desktop\workspace\智能计算系统\converse2d_denoise\data\denoise" `
  --results  "C:\Users\彭浩\Desktop\workspace\智能计算系统\converse2d_denoise\outputs\smoke_test"
```

参数均取自 `main_test_converse_dncnn.py` 的 `argparse` 定义，无臆造参数。wrapper 见 §8-问题 4。

### 结果

| 验收项 | 结果 |
|---|---|
| 加载 Converse-DnCNN 预训练权重 | ✅ `load_state_dict(..., strict=True)` 成功，`Params number: 796353` |
| 输出去噪结果图 | ✅ **12/12** 张 PNG |
| 无 illegal memory access / CUDA error / 权重缺失 | ✅ 无（仅一条 `torch.load(weights_only=False)` FutureWarning，非错误） |
| 输出路径与文件大小 | ✅ 见下 |

输出目录：`outputs\smoke_test\set12_converse_dncnn\`

```
   29860  01.png     23206  02.png     36852  03.png     40983  04.png
   37824  05.png     31867  06.png     34782  07.png    132794  08.png
  173704  09.png    133382  10.png    144601  11.png    145831  12.png
    1424  set12_converse_dncnn.log
```

（共 0.9 MB；输出 PNG 实测可解码，尺寸 256×256，uint8）

### PSNR / SSIM（σ=25，Set12）

| 图像 | PSNR | SSIM | 图像 | PSNR | SSIM |
|---|---|---|---|---|---|
| 01 | 30.44 | 0.8806 | 07 | 29.58 | 0.8644 |
| 02 | 33.60 | 0.8654 | 08 | 32.80 | 0.8786 |
| 03 | 31.09 | 0.8838 | 09 | 30.41 | 0.8907 |
| 04 | 29.58 | 0.8705 | 10 | 30.45 | 0.8198 |
| 05 | 30.55 | 0.9253 | 11 | 30.19 | 0.8257 |
| 06 | 29.27 | 0.8734 | 12 | 30.42 | 0.8419 |

**平均 PSNR 30.70 dB / SSIM 0.8683**，与论文 README 中 Set12 σ=25 的结果一致，说明权重与推理链路正确。

## 8. 遇到的错误与解决方案

### 问题 1：`git clone` 直连 GitHub 失败

```
fatal: unable to access 'https://github.com/cszn/ConverseNet.git/': Recv failure: Connection was reset
（重试）Failed to connect to github.com port 443 after 21115 ms: Could not connect to server
```

- 诊断：`Test-NetConnection github.com -Port 443` 为 False，但 `Invoke-WebRequest https://github.com/...` 返回 200 → 直连 TCP 被拦，系统实际走本地代理
- 发现：注册表 `HKCU\...\Internet Settings` 中 `ProxyServer = 127.0.0.1:7897`（端口实测开放），而 `netsh winhttp show proxy` 为 Direct、git 无全局代理配置
- 解决：**仅对该命令**加 `-c http.proxy=http://127.0.0.1:7897 -c https.proxy=...`，未修改任何全局 git 配置，也未改系统代理

### 问题 2：`torch==2.3.0` + `cu124` 不存在

- 实测 `https://download.pytorch.org/whl/cu124/torch/` 索引中 2.3.0 出现次数为 **0**，最早为 2.4.0
- 解决：改用 **torch 2.4.0 / torchvision 0.19.0 + cu124**（与仓库脚本自述环境一致）

### 问题 3：NumPy 2.x 与 torch 2.4 不兼容

```
UserWarning: Failed to initialize NumPy: _ARRAY_API not found
A module that was compiled using NumPy 1.x cannot be run in NumPy 2.2.6
```

- 原因：pip 自动装了 numpy 2.2.6，而 torch 2.4.0 wheel 针对 NumPy 1.x 编译
- 影响：`torch.from_numpy` / `tensor.numpy()` 不可靠，脚本的 `single2tensor4` 与 PSNR 计算会受影响
- 解决：`pip install "numpy==1.26.4"`，复验 `from_numpy` 数值一致，cv2 / skimage / scipy 均可正常 import

### 问题 4：OpenCV 不支持中文路径，首次冒烟测试失败

```
[ WARN:0@4.172] findDecoder imread_('...\data\denoise\set12\01.png'): can't open/read file
numpy.exceptions.AxisError: axis 2 is out of bounds for array of dimension 1
  at utils_image.py:194  np.expand_dims(img, axis=2)
```

- 原因：`cv2.imread` / `cv2.imwrite` 在 Windows 使用 ANSI 接口，项目根目录含中文（`彭浩`、`智能计算系统`），读图返回 `None`；`cv2.imwrite` 更会静默返回 False 不落盘
- 验证：同一文件用 `np.fromfile + cv2.imdecode` 正常读出 (256,256)
- 解决：**未修改仓库任何代码**，新增项目内 wrapper `tools\run_converse_dncnn_unicode.py`，仅在运行时把 `cv2.imread/imwrite` 替换为 `np.fromfile/imdecode`、`cv2.imencode/tofile` 的等价实现（ASCII 路径仍走原生 cv2，行为不变），再调用原脚本 `main()`
- 代价：无。PSNR 结果与论文一致可反证未引入偏差

## 9. 偏差与注意事项

1. **参数量差异**：README 表格写 Converse-DnCNN 为 734,913，实际实例化 `Params number: 796353`。`strict=True` 加载成功，说明权重与代码结构匹配；差异应来自 README 统计口径/版本，不影响推理。
2. **未安装 nvcc**：不影响，PyTorch wheel 自带 CUDA runtime + cuDNN 90100。
3. **未改动**：系统 CUDA 驱动、系统代理设置、全局 git 配置、全局 Python 包。`conda tos accept` 为 conda 自身渠道条款，非系统级改动。
4. **保留 `data\FFDNet`（80.2 MB）**：作为数据来源留存，如需清理请确认后再删。
5. `torch.load(weights_only=False)` 会有 FutureWarning；torch 2.6 起默认值变更，若将来升级需注意。

## 10. 下一步建议

1. **对比展示已完成** ✅：DnCNN 权重（KAIR `dncnn_25.pth`）已下载至 `repo/DnCNN/model_zoo/`，Set12/BSD68 对比、三联图与速度基准已生成，详见 [compare_report.md](compare_report.md)。
2. 生成对比图建议用同一张图、同一噪声种子（脚本内 `np.random.seed(0)`，σ=25），拼 `noisy / DnCNN / Converse-DnCNN` 三联图，并把两边 PSNR 标在图上。
3. 若要跑完整表格，可用 `--testset_name bsd68` 复用同一命令（68 张，GPU 上约 2–3 分钟）。
4. 展示时可直接引用本次结果：Converse-DnCNN 在 Set12/σ=25 上平均 **30.70 dB**。
5. 若需分享环境，可导出 `conda env export -n converse2d > environment.yml`（注意固定 numpy==1.26.4）。
