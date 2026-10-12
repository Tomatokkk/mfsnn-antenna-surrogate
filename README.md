# MFSNN Antenna Surrogate with CST 2025

一个可以从 CST 2025 自动仿真走到 PyTorch 多保真神经网络训练的工程。当前以论文 **Efficient Antenna Modeling and Optimization Using Multifidelity Stacked Neural Network** 中的第一副天线（CPW-fed elliptical wideband monopole, Antenna 1）为目标原型，配方仍有待核对的尺寸、间隙及数值设置假设，不能视为已经完成严格电磁复现；同时保留原来的 FakeSimulator 示例。

最新交接说明和可复制的新任务提示词见 [2026-10-13项目交接](docs/handoff_20261013.md)。已核实的100个初始HF样本中有2个在导出频点上满足全带−10 dB，但两点均不在随后16→6维的降维域中；100个降维预筛选样本没有达标点。详见 [实际CPW筛选诊断](docs/validation/cpw_screening_20261013.md)。现阶段没有完成已收敛的−30 dB真实设计，不得把程序测试通过等同于天线优化验收通过。

## v3.3：论文FGSA降维 + 性能/PCA设计域约束

当前主流程使用论文 *Design-Ready Antenna Modeling Using Sensitivity-Based Dimensionality Reduction and Performance-Driven Domain Confinement* 的两步思想：无代理近邻FGSA找联合方向，再对优良样本作中心化PCA并取可行域交集。不是删除几个原始参数，也不是输出独立区间。初始范围由配置提供，不查询商品材料。

新实验可打开 `configs/antenna1_fgsa_pca.json`。完整操作、实现约定与限制见 [FGSA/PCA使用说明](docs/paper_fgsa_pca.md)。默认50个FGSA样本＋50个预筛选样本、HF、Cmin=0.9；无达标或退化样本时不强行缩域。正式采样、模型预测、PSO均保持同一个耦合域。MFSNN暂保留物理参数输入，减少的是采样内在维度；PSO粒子直接在降维坐标中更新。

含耦合域的配置使用schema v3，旧schema v2和未降维模型继续兼容。Windows与Linux训练代码都要更新；新训练功能标识为`paper_affine_v1`。旧Morris/DGSM和工程域探索代码及历史数据保留，但不再冒充论文FGSA或占据主流程页面。

2026-10-09 实际验证包含70组条件界/扩域解析测试、原训练器与5次PSO串联、3LF+7HF真实CST反证。真实CPW尚未达到宽带−10dB，紧间隙LF有明显数值问题；详见 [完整验证报告](docs/validation/engineering_domain_20261009.md)，不能将解析算例的成功结果当作真实CPW精度证据。

主界面只保留三个阶段，复用现有算法、数据格式和 CST 自动化，不删除旧实验数据：

1. **敏感参数与范围**：① 初始范围LHS仿真 → 近邻FGSA谱分解 → 联合方向降维；② 降维域仿真 → 性能筛选 → 中心化PCA旋转包络 → 可行域交集。无需先训练MFSNN。
2. **训练代理模型**：确认变量、固定值和设计域 → 域内采样与LF/HF/独立测试数据采集 → WSL一键训练。未降维域仍用原LHS，耦合域采用受约束Hit-and-run；训练自动打包导入。
3. **寻找最优解**：加载已有模型或使用新训练模型 → PSO 搜索 → Top-N → CST HF 验证与曲线比较。以 CST 验证结果判断是否达到目标。

“设置与检查”集中放置工作目录、运行/远程传输设置、LF/HF网格和模型后敏感度复查。FGSA和性能PCA是第一部分两个独立页；高级坐标选项默认折叠。旧实验目录和接口保留，新的耦合域以版本信息防止旧程序误读。

筛选给出的是**指定指标、给定初始范围内**的参数影响和建议，不是全局最优存在性保证。LF/HF 校准也不代替网格收敛、端口模式及物理建模检查。

第二页明确报告达标数、选入PCA的样本数、实际保留维度及退回原因。Cmin不是精度或最优解覆盖概率，不宣称“99%包含最优解”。旋转域只保证包住选中的已观测样本；旧工程域与Lipschitz研究说明仍保存在 [历史范围工具说明](docs/range_search.md)。

## 当前已实现

- Windows 可视化控制台：设置 LF/HF/测试样本数、参数范围、频段、输出目录和传输方式。
- 配置驱动的天线配方：设计变量、材料、几何体、布尔开槽、边界和端口不再写死在 Python 中。
- 变量数量与名称自动贯穿 LHS、CST 任务、CSV 数据协议、MFSNN 训练和模型预测。
- 版本兼容检查与参数选择页：从论文参数中勾选设计变量并自由设置范围。
- CST 预览确认门禁：未人工确认，或确认后配置发生变化时，禁止启动批量仿真。
- LHS 设计采样，论文变量范围 `Rx,Ry=5-15.5 mm`、`Gx,Gy=6-11 mm`。
- CST 2025 自动创建椭圆辐射贴片、中心 CPW 馈线和两侧倒角地，配置材料、端口、边界、网格和时域求解器。
- LF/HF 分级：不同网格密度、稳态阈值和材料损耗。
- 一键保真度校准：对同一代表结构运行 LF/HF，自动检查网格比、耗时比、Re/Im 相关性和 S11 被动性；大批量运行前设置门禁。
- 每个样本独立保存，支持断点续跑；导出 Touchstone 和标准 CSV。
- 数据包带 SHA-256 校验，可复制到共享目录或通过 SCP 上传 Linux。
- Linux/PyTorch MFSNN：LFNN -> 冻结 -> nonlinear HFNN1 + linear HFNN2 -> 求和输出 HF。
- Adam、MSE、L2 regularization、early stopping、分结构验证和独立 HF 测试。
- 输出 RMSE、MAE、预测 CSV、模型、训练曲线、HF 对比曲线和 HTML 报告。
- 无代理前置FGSA：全参数可行LHS、近邻响应差、重定位谱和联合方向，保留参数耦合。
- 性能预筛选与PCA：优良样本中心化、旋转包络与原降维可行域交集，完整保存映射、范围和几何约束；不足时不缩域。
- 旧Morris、DGSM及工程/Lipschitz范围工具保持代码和历史数据兼容，不再作为默认前置页面。
- 面向指定 S11 性能的全局敏感度分析：参数重要度、频率相关敏感度、FGSA 风格关键组合方向和局部 LHS 建议范围。
- MFSNN + 标准 PSO 天线优化：动态参数维数、两种 S11 fitness、实时收敛与最佳曲线、Top-N、暂停/停止和可重复实验记录。
- 最优候选一键进入现有 CST 2025 HF 流程，自动输出优化前后、训练集最佳、MFSNN 预测与 CST 真实 S11 对比。

## 工程结构

```text
configs/                    仿真与训练配置
configs/antennas/           从论文整理出的可复用天线配方
docs/                       配方格式与扩展说明
windows_cst_runner/         Windows/CST 自动化、GUI、传输
linux_mfsnn_trainer/        Linux 训练、导入和预测
shared/                     跨系统配置与数据协议
mfsnn/                      MFSNN 网络和通用训练组件
optimization/               PSO、目标函数、代理接口、优化控制器和 GUI 页面
sensitivity/                参数敏感度、关键方向、建议范围、结果保存和 GUI 页面
scripts/                    安装和 Windows exe 构建脚本
tests/                      单元测试
windows_gui.py              Windows 图形界面入口
windows_cli.py              Windows 命令行入口
linux_train.py              Linux 命令行入口
train.py                    原 FakeSimulator 最小示例
```

首次启动必须选择一个工作目录，建议放在 D 盘或其他数据盘。程序不会再把配置、CST 工程和结果默认写入项目所在的 C 盘。工作目录结构为：

```text
<用户选择的工作目录>/
├── configs/
│   ├── active_experiment.json
│   ├── config.snapshot.json
│   ├── model_approval.json
│   └── antennas/<天线配方>.json
├── cst/jobs/<task_id>/
│   ├── job.json
│   ├── status.json
│   ├── model.cst
│   ├── s11.s1p
│   └── s11.csv
├── data/campaign/
│   ├── manifest.csv
│   └── campaign.json
├── data/datasets/
│   ├── lf_dataset.csv
│   ├── hf_dataset.csv
│   └── test_dataset.csv
├── data/calibration/
│   ├── fidelity_calibration.json
│   └── paired_s11.csv
├── data/packages/
├── training/outputs/
├── results/sensitivity/<timestamp>/
├── results/optimization/<timestamp>/
└── logs/
```

## 论文天线与建模说明

论文给出的固定值为：基板 `W=31 mm`、`L=44.3 mm`、`h=1.6 mm`、`εr=4.2`，馈线 `w0=1.6 mm`，倒角 `H1=7 mm`、`w1=3 mm`，频段 `2-10 GHz`。`Rx`、`Ry` 按椭圆半轴实现：`2*Rx_max=W=31 mm`，且在 `Gy_min` 时有 `Gy+H1+g+2*Ry_max=L=44.3 mm`，这一解释同时满足论文给出的参数边界和基板包络。

论文只标出了 CPW 间隙 `g`，未报告具体数值；配方把 `g=0.3 mm` 明确记录为可修改的工程假设。铜厚、介质损耗与端口空气余量同样保留为假设项。波导端口覆盖完整板宽，并在基板上下包含空气区域；校准还会要求 HF 至少出现一次低于 `-10 dB` 的有效共振，避免“曲线被动但端口错误”的假通过。

第一副天线的完整结构配方在 `configs/antennas/paper_2024_antenna1_wideband_monopole.json`。以后从其他论文新增天线时，优先新增配方而不是修改 CST worker。配方支持任意数量的设计变量，以及长方体、z 轴圆柱、任意平面多边形、椭圆、实体布尔运算、介质、开放边界和波导端口。详细格式与能力边界见 `docs/antenna_recipe_schema.md`。

> v2.5.0 物理模型修正：早期版本把 `Rx/Ry` 当作完整轴长，并且端口没有包含足够的空气区域；这批数据会得到接近 0 dB 的错误平坦曲线。旧数据和旧 `.pt` 仅保留作历史对照，不能与修正配方混用。v2.5.1 增加物理配方版本门禁，会在 CST 启动前拒绝残留的旧工作区配方；若启动设置仍指向旧配置，程序会显示警告并回退到新版内置模板。请重新保存工作目录、确认模型、执行保真度校准并采集数据；模型中的天线指纹还会阻止新旧模型误配。

## Windows：图形界面运行 CST

前提：CST Studio Suite 2025 已安装，默认目录为 `D:\cst2025`；Python 3.10+ 环境安装了本项目依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe windows_gui.py
```

界面建议操作顺序：

1. 首次启动默认读取 `configs/antenna1_fgsa_pca.json`；有上次工作目录时仍恢复原实验，不强制覆盖。程序先校验配置与配方版本。
2. 仅在尚未配置工作目录时，程序会提示选择 D 盘或其他数据盘目录，并立即保存可编辑实验配置。以后启动会自动打开上次配置和工作目录；仍可用“打开配置”或“选择…”主动切换。
3. 如修改参数，点击“保存配置”；程序自带模板保持只读。
4. 第1步选择全部候选参数、初始有限范围、频段和FGSA样本数，生成FGSA任务。
5. 在“① FGSA联合方向降维”构建预览并人工确认，再开始/续跑；完成后查看谱因子和载荷，进入第二步。
6. 在“② 性能筛选与PCA约束”设置Nq、全频带S11目标和筛选规则，生成降维域任务、运行并分析。查看达标数和耦合域后点击“采用耦合设计域 → 训练采样准备”。保存参数和完整映射后再正式采样，不能仅复制几个投影区间。
7. 设置 LF/HF/测试设计数和频点，点击“环境检查”“生成任务”，构建预览模型并人工确认。
8. 用“查看 LF/HF 网格设置”检查数值设置，返回采集页执行“保真度校准”。校准是数据一致性检查，不等于网格收敛证明。
9. 点击“开始/续跑仿真”。正式设计总数超过配置阈值（默认 4）且未通过校准时，会暂停批量启动。
10. 数据完成后点击“数据已收集 → 训练 MFSNN”，检查 WSL 环境并一键打包训练。
11. 第 3 步可做单点预测检查，或进入“PSO 优化与 HF 验证”。训练完成后模型自动连接；最终候选必须用 CST HF 验证。

“打开配置”只能打开实验配置，例如工作目录中的 `configs/active_experiment.json`。`configs/antennas` 下的文件是结构配方，程序会拒绝把它当成实验配置打开，避免覆盖论文原始结构。

“停止”采用安全停止：当前 CST 样本完成后，不再启动下一项，防止留下损坏工程。再次运行会跳过已经具有 `s11.csv` 的任务。

命令行具有相同能力：

```powershell
python windows_cli.py doctor  --config D:\MFSNN-Antenna\configs\active_experiment.json
python windows_cli.py validate --config D:\MFSNN-Antenna\configs\active_experiment.json
python windows_cli.py prepare --config D:\MFSNN-Antenna\configs\active_experiment.json --fresh
python windows_cli.py build   --config D:\MFSNN-Antenna\configs\active_experiment.json
python windows_cli.py approve --config D:\MFSNN-Antenna\configs\active_experiment.json
python windows_cli.py calibrate --config D:\MFSNN-Antenna\configs\active_experiment.json
python windows_cli.py run     --config D:\MFSNN-Antenna\configs\active_experiment.json
python windows_cli.py package --config D:\MFSNN-Antenna\configs\active_experiment.json
python windows_cli.py transfer --config D:\MFSNN-Antenna\configs\active_experiment.json
```

只运行一个真实样本：

```powershell
python windows_cli.py run --config D:\MFSNN-Antenna\configs\active_experiment.json --limit 1
```

## 数据传输

同一台 Windows + WSL2 机器优先使用共享目录，避免依赖会变化的 WSL2 虚拟 IP：

```json
"transfer": {
  "mode": "shared_folder",
  "shared_directory": "C:\\mfsnn-exchange"
}
```

独立 Linux 服务器可以使用 SCP：

```json
"transfer": {
  "mode": "scp",
  "scp": {
    "host": "192.168.1.100",
    "port": 22,
    "username": "mluser",
    "remote_directory": "/data/mfsnn/incoming",
    "identity_file": "C:\\Users\\you\\.ssh\\id_ed25519"
  }
}
```

密码不会写入配置或 Git。未设置密钥时，系统 `scp` 会交互式询问密码；长期运行建议使用 SSH 密钥。

## Linux：导入和训练

CentOS Stream 8：

```bash
sudo dnf install -y python39 python39-pip
bash scripts/install_linux.sh
source .venv-linux/bin/activate
```

### 推荐：Windows GUI 一键训练（v2.8.0）

完成 CST 批量仿真后，进入第 2 步的“③ 训练 MFSNN”：

1. WSL 发行版填写 `CentOS8`。
2. Linux 项目目录填写 `/home/pota/mfsnn-antenna-surrogate`。
3. Linux Python 路径填写实际虚拟环境，例如 `/mnt/c/Users/Administrator/Documents/ChatGPT/ann/.venv-linux/bin/python`。
4. Linux 训练工作区填写一个本次实验专用目录，例如 `/home/pota/mfsnn-data/ann_cpw_200_20_50`。
5. 先点“检查 WSL 训练环境”，通过后点“打包当前数据并开始训练”。

程序会自动检查 `lf_dataset.csv`、`hf_dataset.csv` 和 `test_dataset.csv`，生成带 SHA-256 校验的数据包，通过 `/mnt/<盘符>/...` 让 WSL 直接读取，随后执行解包、LFNN 训练、冻结 LFNN、HFNN1/HFNN2 训练和测试评估。完成后自动显示 RMSE/MAE，并把新模型连接到第 3 步，可直接预测或运行 PSO。模型后精细敏感度移至“设置与检查”。

训练过程不会阻塞 GUI，日志会实时显示；“停止训练”会终止当前 Linux 训练进程。中断后的输出目录可能不完整，重新点击训练即可覆盖完整模型成果。

### 备用：Linux 命令行训练

将 Windows 数据包解压到指定的 Linux 工作目录：

```bash
python linux_train.py unpack /data/mfsnn/incoming/antenna1_wideband_monopole_paper_*.tar.gz \
  --workspace /data/mfsnn/antenna1
```

训练：

```bash
python linux_train.py train \
  --config /data/mfsnn/antenna1/configs/active_experiment.json \
  --workspace /data/mfsnn/antenna1
```

训练完成后打开：

```text
/data/mfsnn/antenna1/training/outputs/report.html
```

其中包含 RMSE、MAE、真实 HF 与 MFSNN 预测曲线、训练历史。模型文件为 `mfsnn_model.pt`。

## 使用训练模型预测新结构

例如预测 `Rx=10.25 mm, Ry=10.25 mm, Gx=8.5 mm, Gy=8.5 mm` 的完整频率曲线：

```bash
python linux_train.py predict \
  --model /data/mfsnn/antenna1/training/outputs/mfsnn_model.pt \
  --param Rx=10.25 --param Ry=10.25 --param Gx=8.5 --param Gy=8.5 \
  --output prediction_antenna1.csv
```

`--param` 可重复任意次数，因此其他天线不需要修改预测命令的 Python 代码。输入必须位于训练范围内，程序会拒绝参数缺失、多余参数和越界外推。

## Windows 界面调用 WSL 模型

第 3 步的“模型加载与单点检查”可以直接调用 WSL 中训练好的 `.pt`，Windows 程序本身不需要安装 PyTorch：

1. 填写 WSL 发行版（例如 `CentOS8`）、Linux 项目目录、虚拟环境的 `bin/python` 路径和 `.pt` 的 Linux 路径。Python 不在项目目录时也可以直接指定，例如 `/mnt/c/.../.venv-linux/bin/python`。
2. 点击“连接并读取模型”，程序会读取训练参数、边界和频率设置。
3. 输入参数或点击“读取论文参数页数值”，再点击“生成 MFSNN 预测”。越界值会被拒绝，不允许外推。
4. 点击“运行 HF CST 并对比”，程序会使用同一组参数在 Windows CST 中运行一次 HF 仿真，并叠加显示 Re(S11)、Im(S11) 和 |S11| dB 曲线。

预测 CSV/PNG 保存在工作目录的 `data/predictions`；CST 对比 CSV、PNG 和 `metrics.json` 保存在 `data/validation/<task_id>`。相同配置和参数的 HF CST 结果会复用，避免重复求解。

Linux 项目目录必须已经安装 `.venv-linux`，并且代码版本包含 `inspect-model` 命令。更新项目后可执行：

```bash
cd /home/pota/mfsnn-antenna-surrogate
git pull --ff-only
```

## 参数敏感度 / Sensitivity Analysis

第 1 步以 CST Morris 初筛为主；设计域探索是折叠的高级研究工具，模型后的精细分析在“设置与检查”中。

### A. CST 建模前筛选（无需代理模型）

1. 从天线配方的全部参数中选择候选结构尺寸、代表值和初始范围。
2. 生成 `r × (k+1)` 个 Morris 点；同一轨迹相邻设计只改变一个参数，默认 `r=8`。
3. 构建一个代表模型并暂停，人工确认几何、端口和边界后才允许运行。
4. 使用现有 CST worker 和 LF 网格求解；结果单独写入 `results/sensitivity/morris_*`，不会混入正式 MFSNN 数据集。
5. 计算 `μ`、`μ*`、`σ`、逐频率 elementary effects 和曲线能量，并用 400 次 bootstrap 输出 95% 区间、入选概率和排名波动。
6. 初筛后运行“设计域发现”：LHS 全域 LF 建立 bootstrap RBF 集成，以 DGSM 二次确认敏感度，用 `μ-κσ` 潜在最优集合得到保守范围。
7. 程序主动仿真推荐范围外最可能更优的反证点，并复查暂时固定参数；最后执行少量配对 HF，检查 LF/HF 排名和误差。
8. 结果给出 Low/Medium/High 可信度。点击“应用筛选结果 → 训练参数”，在第 2 步确认后生成正式 LHS LF/HF 数据。

程序支持目标频段最差 S11、超限惩罚、平均 S11、平滑有效带宽和共振频率偏差。对任意新天线，程序只能筛选配方中已经参数化的尺寸，不能自动发现未命名的 CAD 特征；候选范围还必须保证几何有效。

### B. MFSNN 模型后精细分析

从“设置与检查 → 高级：模型后敏感度复查”进入，复用已连接的 MFSNN 作为黑盒性能评价器：

1. 选择要分析的结构参数及范围；未勾选参数保持固定值。范围必须位于模型训练域内。
2. 选择特定 S11 性能：目标频段最差 S11、超过目标值的惩罚、频段平均 S11，或低于目标值的平滑有效带宽。
3. 使用 LHS 在完整参数域选取全局梯度样本，通过归一化有限差分计算 DGSM 参数重要度。因此毫米跨度不同的参数仍可公平比较。
4. 对梯度协方差矩阵进行特征分解，输出 FGSA/主动子空间风格的关键参数组合方向；再从全域 LHS 优良候选中给出下一轮局部采样的建议范围。

每次结果保存在：

```text
<workspace>/results/sensitivity/<timestamp>/
├── config.json
├── parameter_sensitivity.csv
├── active_directions.csv
├── frequency_sensitivity.csv
├── suggested_ranges.csv
├── elite_candidates.csv
├── summary.json
├── sensitivity_log.txt
├── parameter_importance.png
└── frequency_sensitivity.png
```

建模前设计域发现的详细数学定义、证书边界、18 次重复验证结果和操作方法见 [`docs/design_domain_discovery.md`](docs/design_domain_discovery.md)。它在给定原始范围内提供统计/工程证据，不声称对连续 CST 黑盒作无条件全局最优证明。模型后分析产生的 `suggested_ranges.csv` 仍只是训练模型上的候选 ROI。当前训练模型只输出 Re/Im(S11)，界面仅提供 S11 指标；轴比和增益需要先扩展 CST 数据协议与相应代理模型，不显示未实现的占位选项。

算法回归还包括四个透明的天线基准：半波偶极子、四分之一波单极子、矩形微带贴片和宽带 CPW。前三者分别检查半波/四分之一波谐振长度以及矩形贴片 `TM10` 长度和有效介电常数关系；报告位于 `docs/validation/morris_benchmarks.md`。这些解析基准用于验证筛选算法和排序逻辑，不冒充真实 CST 结果；新天线的最终结论仍应运行第 1 步的 CST LF 筛选并抽样做 HF 复核。

## 天线优化 / Antenna Optimization

第 3 步实现完整的 `MFSNN → PSO → CST HF` 闭环，并对 Windows
窗口移动/缩放、Matplotlib 重绘和 PSO 实时事件进行了合并限流：

1. 第 2 步训练完成后会自动连接模型；也可以在第 3 步手工连接已有模型。PSO 页面会自动读取模型参数、训练域、训练日期、样本数和验证 RMSE。
2. 勾选参与优化的参数，设置上下限和未优化参数的 baseline。PSO 参数不允许超出模型训练域；显式勾选并再次确认后才允许外推。
3. 设置目标频段、目标 S11、fitness 模式、粒子数、迭代数、`w/c1/c2`、随机种子和 Top-N。
4. 点击“开始 PSO 优化”，实时查看全局最佳 fitness、参数、收敛曲线和 S11；支持暂停/继续和安全停止。PSO 系数与种子在折叠的“高级”中。
5. 在候选表中选择候选，点击“运行 CST HF 验证”。程序使用现有配置配方和 HF 网格自动重建 CST 模型、求解并显示最终对比。

`Iterations` 是 PSO 代数，不是候选结构总数。候选评价数为
`Population Size × Iterations`；例如 30 粒子、100 代会评价 3000 条设计曲线。
程序按代把 30 个粒子拼成一个批次送入常驻 MFSNN，因此通常只有 100 次批量推理请求，
但神经网络实际计算的是 `3000 × evaluation_points` 行输入。GUI 和
`best_parameters.json` 会同时记录代数、候选评价数、批量请求数、曲线数和网络输入行数。

Fitness 模式：

- `Minimize Maximum S11`：最小化目标频带内 `max(S11_dB)`，对应论文 Antenna 1 的优化思想。
- `Target -10 dB Bandwidth`：`max(S11_dB) + alpha * sum(max(S11_dB-target, 0)^2)`。

默认论文目标频段为 `3.1–10.6 GHz`。如果当前模型或 CST 配置只覆盖 `2–10 GHz`，系统会阻止未确认的频率外推；可靠验证应重新生成覆盖 10.6 GHz 的数据并训练模型，或把本次优化上限设置为 10 GHz。

每次实验保存到：

```text
<workspace>/results/optimization/<timestamp>/
├── config.json
├── pso_history.csv
├── top_candidates.csv
├── best_parameters.json
├── mfsnn_prediction.csv
├── cst_hf_result.csv
├── comparison.csv
├── verification_metrics.json
├── optimization_log.txt
├── convergence.png
└── s11_comparison.png
```

`Adaptive Optimization` 已在配置和界面中预留，当前第一阶段不自动追加 HF 数据或重训模型。

## Smoke 配置与论文规模配置

- `configs/antenna1_smoke.json`：2 LF + 1 HF + 1 test，用于确认软件闭环，不能用于论文结论。
- `configs/antenna1_paper.json`：200 LF + 20 HF + 100 test；每个训练结构使用 50 个频点，测试曲线使用 121 个频点。

建议先完成 smoke，再估算整批 CST 时间和磁盘空间。论文中的 5000/130000 网格数是参考目标，实际网格数会受 CST 2025 版本、有限地板、端口与自动网格策略影响。

## Windows 可执行程序

可选构建：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
```

输出位于 `dist\MFSNN-CST-Desktop-v3.0.1.exe`（版本号由 `windows_cst_runner/workflow.py` 统一管理）。CST 求解仍调用本机 CST 自带 Python 和有效许可证；训练与模型推理由 WSL 中的 PyTorch 环境完成，敏感度和 PSO 运行过程中不会重复加载 `.pt`。

## 测试

```bash
python -m unittest discover -v
```

原 FakeSimulator 流程仍可运行：

```bash
python train.py
```

## 后续优化方向

完成基础数据后，优先级较高的优化包括：

1. 用少量 pilot 样本自动标定 LF/HF 网格，使误差相关性与仿真时间比达到合适区间。
2. 根据 LFNN 不确定性或 HF 校正残差主动选择下一批 HF 点，而不是一次固定 14 个。
3. 增加重复任务缓存、许可证占用检测和失败类型分类。
4. 第二阶段增加 Adaptive Optimization、灵敏度分析和多目标 PSO。
5. 对端口参考面、有限地板与材料损耗做敏感性分析，再决定是否追求论文曲线的数值复现。

论文：J. Tan et al., “Efficient Antenna Modeling and Optimization Using Multifidelity Stacked Neural Network,” IEEE Transactions on Antennas and Propagation, 2024, DOI: `10.1109/TAP.2024.3384758`。
