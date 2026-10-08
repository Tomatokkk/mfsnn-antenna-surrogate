# 指标驱动的敏感参数与设计域发现

> 此文主要记录 v2.9 的历史方案。当前实现不再使用分位数裁掉潜在点，不直接固定低敏感参数，也不把证据等级解释成覆盖概率。请以 [v3.1 范围搜索](range_search.md) 和 [v3.2 工程边界](engineering_domain.md) 为准；下方旧重复测试不是任意天线的成功保证。

本模块位于整个天线代理建模流程的最前端，解决两个不同但连续的问题：

1. 针对给定性能指标，哪些已参数化的结构变量真正重要？
2. 在给定原始物理范围内，怎样得到尽量不遗漏高性能结构的保守训练范围？

它不会宣称对连续 CST 黑盒给出不需要假设的全局最优数学证明。它提供的是可复现、可反证、带 LF/HF 证据的高置信度设计域。结论的有效范围始终限定在用户给出的原始范围及几何约束内。

## 数学原理

### 1. Functional Morris

对归一化变量 \(z_j\in[0,1]\)，Morris elementary effect 为

\[
EE_j(\mathbf z)=\frac{J(\mathbf z+\Delta\mathbf e_j)-J(\mathbf z)}{\Delta}.
\]

程序同时计算标量指标的 \(\mu_j\)、\(\mu_j^*\)、\(\sigma_j\)，以及完整 S11 曲线扰动的均方根能量：

\[
F_j=\mathbb E\left[\sqrt{\frac{1}{N_f}\sum_f EE_j(f)^2}\right].
\]

默认综合重要度为

\[
I_j=0.65\frac{\mu_j^*}{\sum_i\mu_i^*}
    +0.35\frac{F_j}{\sum_iF_i}.
\]

因此只改变局部频段、谐振点或曲线形状的参数不会因标量压缩而完全丢失。程序对轨迹执行 400 次 bootstrap，输出 \(\mu^*\) 的 95% 区间、入选概率和排名标准差。高 \(\sigma/\mu^*\) 参数按交互/非线性风险保留。

### 2. 带不确定度的全域近似

所有候选参数映射到单位超立方体。初始样本使用 LHS，随后拟合 Gaussian RBF kernel-ridge bootstrap 集成：

\[
k(\mathbf z,\mathbf z')=
\exp\left(-\frac{\lVert\mathbf z-\mathbf z'\rVert^2}{2\ell^2}\right),
\qquad
(K+\lambda I)\boldsymbol\alpha=\mathbf y.
\]

长度尺度和正则项通过确定性的候选网格与留出误差选择。多个 bootstrap 模型给出均值 \(\mu(\mathbf z)\) 和模型分歧；交叉验证 RMSE 作为不确定度下限，避免训练点附近的虚假零方差。

### 3. DGSM 二次敏感度确认

在大规模 LHS 候选池上对集成均值做归一化有限差分，计算

\[
\nu_j=\mathbb E\left[\left(\frac{\partial\mu}{\partial z_j}\right)^2\right].
\]

DGSM 与 Functional Morris 按 60%/40% 合并。累计重要度默认覆盖 90%，同时保留最少两个参数以及高交互风险参数。不同毫米跨度的参数在单位空间中比较，因此不会因单位或数值范围不同产生虚假排名。

### 4. 潜在最优集合和保守范围

对于需要最小化的指标，程序不是围绕单个预测最优点取固定百分比，而是定义下置信界：

\[
LCB(\mathbf z)=\mu(\mathbf z)-\kappa\sigma(\mathbf z),\qquad \kappa=2.
\]

潜在最优集合为

\[
\mathcal P=\{\mathbf z:LCB(\mathbf z)\le J_{best}+\epsilon\}.
\]

其中 \(\epsilon\) 至少为目标变化范围的 5% 和 1.5 倍交叉验证 RMSE 中的较大者。每个敏感参数范围由 \(\mathcal P\) 的 1%～99% 分位数加原始跨度 5% 的保护边界得到，最小宽度为原始跨度的 10%。这是一种保守包络，而不是局部最优点附近的任意小窗口。

### 5. 主动反证

程序在推荐范围以外寻找 LCB 最低的候选点，并用 maximin 距离保持挑战点分散。下一轮 CST LF 同时评价：

- 当前预测最优点；
- 推荐范围之外最可能更优的点。

如果反证点更好，模型会扩大或移动推荐范围。暂时固定的参数还会在当前最佳结构附近取原始范围的 0%、25%、75%、100% 复查；能产生超过容差改进的参数自动重新加入活动集合。

### 6. LF/HF 迁移验证

最终选择 LF 最佳点及反证点执行配对 HF。程序报告 LF/HF 指标 RMSE 和排名相关系数。默认只有排名相关系数不低于 0.70，且 RMSE 不超过两倍目标容差时，才通过保真度迁移检查并允许给出 `High` 证据等级。

## 证书的含义

- `Low`：样本或近似误差尚不足，范围只能用于继续采样。
- `Medium`：全域 LF、候选池反证和固定参数复查支持该范围。
- `High`：在 `Medium` 基础上，配对 HF 也支持 LF 排名和范围。

证书只覆盖配置中的原始参数范围。若最佳点贴近原始边界，程序报告边界风险，用户应扩大原始范围后重新运行。

## 重复验证结果

可执行：

```powershell
.\.venv\Scripts\python.exe scripts\validate_domain_discovery.py
```

当前固定随机种子验证包含：

- 5 次各向异性凸函数；
- 5 次旋转交互谷函数；
- 5 次双分离最优盆地函数；
- 3 次具有非线性 LF/HF 偏差的 CPW FakeSimulator。

共 18 次。当前报告结果为：解析问题敏感参数召回率 100%，已知最优坐标的敏感参数范围覆盖率 100%，18 次均找到了容差内的性能等价结构。机器可读结果在 `outputs/domain_discovery_validation/repeated_validation.csv` 和 `summary.json`。

这些结果分别验证排序、交互、多个局部盆地、范围覆盖和 LF/HF 偏差处理，但不冒充真实 CST 数据。每一种新天线仍需在第 2 页完成实际 CST LF 探索和 HF 校准，软件会把该天线自己的证据保存到工作目录。

## GUI 操作顺序

1. 在第 2 页选择所有可能影响目标的已参数化结构尺寸及宽初始范围。
2. 运行 Morris LF，检查代表模型后完成初筛。
3. 设置“设计域发现”预算。
4. 点击“生成设计域任务”。
5. 点击“运行自适应发现 + HF”。
6. 查看敏感参数、推荐范围和可信度。
7. 只有证据合格后，点击“把建议参数应用到第 1 页”。
8. 在新范围内生成正式 LF/HF LHS 数据并训练 MFSNN。

输出目录：

```text
<workspace>/results/sensitivity/domain_<timestamp>/
├── config.json
├── domain_manifest.csv
├── domain_evaluations.csv
├── domain_s11_curves.csv
├── adaptive_history.csv
├── parameter_assessment.csv
├── recommended_ranges.csv
├── challenge_points.csv
├── candidate_predictions.csv
├── lf_hf_verification.csv
├── domain_summary.json
├── recommended_ranges.png
└── domain_discovery_log.txt
```

## 理论来源

- Morris, *Factorial Sampling Plans for Preliminary Computational Experiments*, Technometrics, 1991.
- Campolongo et al., *An effective screening design for sensitivity analysis of large models*, Environmental Modelling & Software, 2007.
- Lamboni et al., *A methodology for global-sensitivity analysis of time-dependent outputs*, Reliability Engineering & System Safety, 2011.
- Constantine and Diaz, *Global sensitivity metrics from active subspaces*, Reliability Engineering & System Safety, 2017.
- Song et al., *A unified approach for global sensitivity analysis based on active subspace and Kriging*, Reliability Engineering & System Safety, 2022.
- Koziel et al., *Cost-efficient behavioral modeling of antennas by means of global sensitivity analysis and dimensionality reduction*, Scientific Reports, 2025.

