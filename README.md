# MFSNN Antenna Surrogate with CST 2025

一个可以从 CST 2025 自动仿真走到 PyTorch 多保真神经网络训练的最小完整工程。工程实现论文 **Efficient Antenna Modeling and Optimization Using Multifidelity Stacked Neural Network** 中的第一种简单天线（CPW-fed slot dipole, Antenna 1），同时保留原来的 FakeSimulator 示例。

## 当前已实现

- Windows 可视化控制台：设置 LF/HF/测试样本数、参数范围、频段、输出目录和传输方式。
- LHS 设计采样，论文变量范围 `W=5-10 mm`、`L=28-50 mm`。
- CST 2025 自动创建 CPW 馈电槽偶极子，配置材料、端口、边界、网格和时域求解器。
- LF/HF 分级：不同网格密度、稳态阈值和材料损耗。
- 每个样本独立保存，支持断点续跑；导出 Touchstone 和标准 CSV。
- 数据包带 SHA-256 校验，可复制到共享目录或通过 SCP 上传 Linux。
- Linux/PyTorch MFSNN：LFNN -> 冻结 -> nonlinear HFNN1 + linear HFNN2 -> 求和输出 HF。
- Adam、MSE、L2 regularization、early stopping、分结构验证和独立 HF 测试。
- 输出 RMSE、MAE、预测 CSV、模型、训练曲线、HF 对比曲线和 HTML 报告。

## 工程结构

```text
configs/                    仿真与训练配置
windows_cst_runner/         Windows/CST 自动化、GUI、传输
linux_mfsnn_trainer/        Linux 训练、导入和预测
shared/                     跨系统配置与数据协议
mfsnn/                      MFSNN 网络和通用训练组件
scripts/                    安装和 Windows exe 构建脚本
tests/                      单元测试
windows_gui.py              Windows 图形界面入口
windows_cli.py              Windows 命令行入口
linux_train.py              Linux 命令行入口
train.py                    原 FakeSimulator 最小示例
```

运行数据默认写入 `runs/`，该目录不会提交 Git。每次 CST 任务产生：

```text
runs/antenna1_smoke/
├── manifest.csv
├── campaign.json
├── config.snapshot.json
├── raw/<task_id>/
│   ├── job.json
│   ├── status.json
│   ├── model.cst
│   ├── s11.s1p
│   └── s11.csv
├── datasets/
│   ├── lf_dataset.csv
│   ├── hf_dataset.csv
│   └── test_dataset.csv
├── packages/
└── training_outputs/
```

## 论文天线与建模说明

论文给出的固定值：CPW 中心线宽 `w=0.5 mm`、间隙 `s=4.0 mm`、基板厚度 `h=1.6 mm`、介电常数 `εr=4.4`、频段 `2.0-2.7 GHz`。图中的 `L` 是左右槽臂各自的长度，而不是整个槽的总长。

论文声明使用无限地板，但没有给出可直接复现的有限基板尺寸、端口参考面和完整材料牌号。因此本工程采用可配置的有限 FR-4 基板（默认 `130 x 80 mm`），保存所有近似参数。正式研究时应先用少量样本对照论文趋势或实测结果，再固定配置批量生成数据。

## Windows：图形界面运行 CST

前提：CST Studio Suite 2025 已安装，默认目录为 `D:\cst2025`；Python 3.10+ 环境安装了本项目依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe windows_gui.py
```

界面建议操作顺序：

1. 选择 `configs/antenna1_smoke.json`。
2. 点击“环境检查”。
3. 点击“生成任务”。
4. 点击“构建单个模型”，在 CST 中人工确认几何和端口。
5. 点击“开始/续跑仿真”。
6. 在“数据预览”页检查 Re(S11) 和 Im(S11)。
7. 点击“打包数据”，再按配置选择“传入 Linux”。

“停止”采用安全停止：当前 CST 样本完成后，不再启动下一项，防止留下损坏工程。再次运行会跳过已经具有 `s11.csv` 的任务。

命令行具有相同能力：

```powershell
python windows_cli.py doctor  --config configs\antenna1_smoke.json
python windows_cli.py prepare --config configs\antenna1_smoke.json --fresh
python windows_cli.py build   --config configs\antenna1_smoke.json
python windows_cli.py run     --config configs\antenna1_smoke.json
python windows_cli.py package --config configs\antenna1_smoke.json
python windows_cli.py transfer --config configs\antenna1_smoke.json
```

只运行一个真实样本：

```powershell
python windows_cli.py run --config configs\antenna1_smoke.json --limit 1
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

将 Windows 数据包解压到配置对应的工作目录：

```bash
python linux_train.py unpack /data/mfsnn/incoming/antenna1_cpw_slot_paper_*.tar.gz \
  --config configs/antenna1_paper.json
```

训练：

```bash
python linux_train.py train --config configs/antenna1_paper.json
```

训练完成后打开：

```text
runs/antenna1_paper/training_outputs/report.html
```

其中包含 RMSE、MAE、真实 HF 与 MFSNN 预测曲线、训练历史。模型文件为 `mfsnn_model.pt`。

## 使用训练模型预测新结构

例如预测 `W=7.5 mm, L=39 mm` 的完整频率曲线：

```bash
python linux_train.py predict \
  --model runs/antenna1_paper/training_outputs/mfsnn_model.pt \
  --W 7.5 --L 39 \
  --output prediction_W7.5_L39.csv
```

输入必须位于训练范围内。当前版本不会把外推结果当作可靠预测。

## Smoke 配置与论文规模配置

- `configs/antenna1_smoke.json`：2 LF + 1 HF + 1 test，用于确认软件闭环，不能用于论文结论。
- `configs/antenna1_paper.json`：124 LF + 14 HF + 100 test；训练几何使用 10 个均匀频点，测试曲线使用 71 个频点。

建议先完成 smoke，再估算整批 CST 时间和磁盘空间。论文中的 5000/130000 网格数是参考目标，实际网格数会受 CST 2025 版本、有限地板、端口与自动网格策略影响。

## Windows 可执行程序

可选构建：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_windows.ps1
```

输出位于 `dist\MFSNN-CST-Desktop.exe`。CST 求解仍调用本机 CST 自带 Python 和有效许可证。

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
4. 在优化阶段加入物理约束，例如 `|S11| <= 1`、参数边界和频带目标。
5. 对端口参考面、有限地板与材料损耗做敏感性分析，再决定是否追求论文曲线的数值复现。

论文：J. Tan et al., “Efficient Antenna Modeling and Optimization Using Multifidelity Stacked Neural Network,” IEEE Transactions on Antennas and Propagation, 2024, DOI: `10.1109/TAP.2024.3384758`。
