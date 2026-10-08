# v3.2：有限工程范围与有依据的收益停止

## 为什么采用这个方案

“收益小就设上界”可以用于**近最优工程设计**，不能用于宣称严格最优点一定在裁剪后的范围中。两种问题需要分开：

1. 严格最优点保留：使用有效的全域 Lipschitz 下界；无法排除区域时保留。
2. 工程可接受设计：有限尺寸/制造/成本约束下，允许损失不超过明确的 ε，追求更小结构或更低成本。严格最优点可能被排除，必须如实说明。

Morris 筛选、模型收敛、PSO 收敛、CST 数值收敛、工程收益饱和是五件不同的事。预算结束不是收敛；代理模型不准确不能用“设范围”掩盖。

## 1. 有限工程域先于收敛

配置中的初始范围是探索起点。第二步可使用用户明确提供的更宽 `engineering_domain.hard_bounds`，每个扩大范围需记录依据。没有更宽工程预算时使用初始有限范围，不自动猜测制造上限，不接受 infinity。

第二步直接在完整工程硬域采样，并检查几何耦合约束，因此初始范围不包含较好设计时仍能探索允许的域外部分；不是让旧 MFSNN 外推。设计域变化后，原 Morris 排名不作为新域的量化先验，新域重算 DGSM，并保持全部候选尺寸可变。若需要新域下的 Morris 定量结论，应回第一步重新筛选。

对于当前半轴 CPW 配方：

`2Rx <= W`，`w0/2 + g + Gx <= W/2`，`Gy + H1 + g + 2Ry <= L`，`w1 <= Gx`。

固定 W=31 mm 时，Rx<=15.5 mm 是几何事实，不是“观察到收益小”的猜测。对耦合参数，以其他参数允许的最有利极值作区间投影，可以删除**必定不可行**的上界部分。例如 `Ry <= (L_max-Gy_min-H1_min-g_min)/2`；每个具体组合还须检查原不等式。只对识别出的当前半轴配方应用该规则；任意其他天线必须提供各自约束。

若无法缩小范围或搜索尚未收敛，返回这个有限工程可行域，仍可进入正式采样训练的**参数准备**。这不代表仿真数据合格；LF/HF 不可靠时必须先调整数值设置、网格/端口验证和保真度校准。

## 2. S11：用反射功率量化剩余收益

对实数参考阻抗的单端口反射，功率比例 `R=|S11|²=10^(S11_dB/10)`。由于对数单调，`min max_f S11_dB` 和 `min max_f R` 的最优参数相同，但 R 有物理下界 0，而 dB 在完全匹配时趋向负无穷。

若 HF 最差 S11 测得 y dB，并有独立成立的误差上界 η dB，那么

`0 <= R* <= R(current) <= 10^((y+η)/10)`。

因此相对于任何更好设计、甚至理想零反射的**绝对入射功率比例收益**，最多还有 `10^((y+η)/10)`。选择允许的剩余收益 ε_R，例如 0.001（0.1%入射功率），在 `y+η <= 10 log10 ε_R = -30 dB` 时可以停止追求更低反射。-50 dB 的反射比例为 0.001%，相对零反射还可改善的绝对比例也最多这么多。

这不是增益或辐射效率保证；接受功率还可能转化为损耗。目标频带内必须看**最差值**，不是某个频点的 -50 dB 深谷。默认检查只覆盖导出频率网格；若要连续频带结论，η 必须包含频率离散误差。η 未知时不授予停止结论。软件不会由两次网格结果自动声称获得全域数值误差上界。

## 3. 条件性有限尾部界

针对一个严格定义的标量剖面 φ(t)，若能独立证明它在区间 `[t_previous,H]` 凸且非增，则边际收益 `-φ'(t)` 非增。带观测误差 `|y-φ|<=η` 的前一区间给出

`m_upper = (y_previous - y_current + 2η)/(t_current-t_previous)`，

`φ(t_current)-φ(H) <= m_upper*(H-t_current)`。

当右侧≤ε 时，可在该剖面、该有限 H、这些条件下接受当前边界。H=∞ 时，仅有一个有限斜率不够，代码拒绝计算该尾部界。

真实天线通常有多个谐振和参数交互，不能默认凸或单调。若只是连续几次观测收益很小，输出“经验平台，不能自动裁剪”。单变量剖面不能证明整个多维域包含性；即便是剖面最优曲线，也需证明对应条件，而不是把固定其余参数的曲线当成剖面全局最优。

数学原理对应基本凸性和多指标权衡思想，不是假称某篇论文提出了本工程规则：[Boyd & Vandenberghe, Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)，第3章与4.7节。反射功率与回波损耗定义参考 [Keysight Reflection Measurements](https://helpfiles.keysight.com/csg/pxivna/Tutorials/Reflection_Measurements.htm) 和 [Rohde & Schwarz dB Calculator](https://scdn.rohde-schwarz.com/ur/pws/dl_downloads/dl_application/application_notes/1gp77/1GP77_8e_dB_Calculator.pdf)。

## 4. 配置方法

实验配置保留 schema_version=2；新增可选一级字段 `engineering_domain`，其自己的 schema_version=1：

```json
"engineering_domain": {
  "schema_version": 1,
  "hard_bounds": {"g": [0.15, 1.0]},
  "bound_reasons": {"g": "本实验允许的有限间隙探索预算；每个结构还需通过基板几何约束"},
  "reflected_power_tolerance": 0.001
}
```

这个 g=1.0 示例是配置用法，不是证明好的 CPW 设计必在其内，也不是制造商保证。候选参数需要先在第一步勾选。未知 HF 误差时不要填写 `hf_error_bound_db`；若确有独立误差论证，可同时填写该非负数值和 `error_bound_basis`。配置模板不提供虚构的误差界。

扩大工程域前先确认结构仍属于可接受拓扑，材料、端口和制造假设合理。敏感模块不能从一篇论文自动推断所有制造约束，更不能保证陌生天线必定满足目标。

## 5. 验证复现

```text
python -m unittest discover -s tests -q
python scripts/validate_engineering_domain.py --output outputs/engineering_domain_validation_20261009
python scripts/validate_engineering_training.py --workspace runs/new_unique_smoke_directory
```

真实 CST 小规模试验通过 CST bundled Python 运行 `scripts/validate_engineering_cst.py`；它与训练集隔离，拒绝覆盖已有试验目录。原端点 LF/HF、小规模域外 HF 只能用于发现模型/网格/趋势问题，不能当作全局优化或精确复现论文。详细结果另见本次验证报告。
