# CPW：T04新版MFSNN的有限PSO结果

日期：2026-10-20，北京时间。

按照用户指令，先将现有源码上传GitHub main（提交`8c6c4da2cb8117c0f3d553c29c3f18f987d9a0c7`），再使用已有T04模型执行PSO。没有重训，没有新增LF/HF仿真。

**本轮最好候选的模型预测全带最差S11为−12.375330dB，频率5.6275GHz。** 该结果来自2001点密频预测，频带3.1–10.6GHz；是有限搜索得到的代理候选，尚未CST复验，也没有全局最优证明。

## 搜索设置与实现

- 调用既有`OptimizationController.run()`、`AntennaOptimizer`和`ParticleSwarmOptimizer`，入口为`scripts/run_surrogate_pso.py`；没有另建算法Demo或调用CST验证方法。
- 模型：T04，SHA256为`c49bb34cbfae3e7a6fe8402213a85785df7cafc20034b9a99a217ac383ab3ebb`。
- 保持8个几何变量、7个实体固定量及原数值协议，PSO自动在既有5维联合域内搜索；domain ID为`4b461f26f9c7644ed3ab6fa5c3cdf110b829dab468c3f123a54a57e23eaa3f2f`。
- 目标为最小化全带最大`20log10(abs(S11_MFSNN))`。−10dB只用于结果达标判断，没有强迫预测值接近某个指定负值。
- 5个seed：42、17、2026、7、103；每组48粒子、180轮；PSO用201个频点，最终候选用包含原网格的2001点复核。
- 初始基准为当前最好真实HF结构`formal_hf_00000`的完整8参数，检查其在5维域内并满足几何约束。未使用配置中不在联合域内的旧代表参数。
- 独立精度门槛没有被取消。本轮按用户授权显式使用`--allow-unvalidated-model`，输出标记`surrogate_validation_override_used=true`、`independent_accuracy_certified=false`和`real_hf_candidate_verified=false`。

| seed | 201点预测全带最差S11/dB | 该组最好候选2001点复核/dB | PSO用时/秒 |
|---|---:|---:|---:|
| 42 | −11.733154 | −11.732914 | 2.907 |
| 17 | −11.753911 | −11.753397 | 3.029 |
| 2026 | −11.547763 | −11.546708 | 2.642 |
| 7 | −12.374707 | −12.367862 | 2.899 |
| **103** | **−12.383563** | **−12.375330** | **2.999** |

五组共43,200次位置评估，其中26,173个不合法位置在模型调用前被拒绝；实际预测17,032条曲线（含5次基准），不是43,200次电磁仿真。100个归档领先候选按物理参数全范围归一化L∞距离0.001去重，保留5个不同候选，再按2001点最差值选择。搜索与密频筛选合计约15.59秒，不含前置模型装载及工件复制。

## 最好候选的参数

以下几何量单位均为mm，展示值经过四舍五入。后续建模应直接读取[完整精度JSON](../results/cpw_surrogate_pso_20261020/best_parameters.json)，以免手工取整破坏联合域约束。

| 参数 | 值/mm |
|---|---:|
| Rx | 14.592912509 |
| Ry | 6.329812953 |
| Gx | 10.999999520 |
| Gy | 10.999998771 |
| H1 | 8.411340132 |
| w1 | 3.238661071 |
| w0 | 1.700062879 |
| g | 0.192356642 |

7个实体固定量为：`epsilon_r=4.2`、`substrate_thickness=1.6mm`、`board_width=31mm`、`board_length=44.3mm`、`loss_tangent=0.02`、`metal_thickness=0.035mm`、`connection_overlap=0.15mm`。端口数值量`port_air_margin_factor=4.0`单独归入数值设置。JSON同时保留兼容的16项`complete_parameters`、15项`physical_parameters`和`numerical_settings`，没有把端口量重新纳入优化变量。

201点网格的最差预测为−12.383563dB，出现在3.775GHz；加密到2001点后最差变为−12.375330dB，出现在5.6275GHz。两者相差约0.008233dB。必须报告全带最大值，不能挑选约−27dB的深谷充当结果。

额外只用模型重算了已有200个LF采样几何：其中预测最好为`prescreen_0024`，201点最差−9.170558dB。本轮PSO的模型预测优于这些已知采样几何的模型预测；这一比较没有增加真实LF/HF标签，也不证明真实电磁性能改善。

## 复核与局限

独立只读复核确认：模型/配置/源快照/原数据SHA及domain一致；候选在5维域内、满足几何约束；公开预测接口重放两份CSV，dB数值差小于4×10⁻¹⁵。5组历史各180行，总900行，最好适应度单调不增。本轮没有新CST任务或工程。

Gx和Gy接近11mm上界，最近已有样本的全范围归一化L∞距离为0.2762；当前候选区域仍缺同几何真实HF数据。内部验证误差不是新候选的可靠误差上界，不能拿“预测余量2.38dB”减去旧验证误差来证明实际达标。频点加密仍只是模型推断，不能证明连续频带或网格收敛。

现有真实HF最好仍为`formal_hf_00000`，全带最差−8.549172dB。图中的该HF曲线对应另一几何，已明确标注；它不是本次PSO候选的真实复验曲线。

## 工件与运行方式

精简结果随此报告上传，完整本机目录为`artifacts/cpw_fixed8_pso_20261020`，保留模型副本、源代码快照、每组控制器日志与候选列表。训练数据和模型二进制仍保存在本机，本次上传范围为源码及精简结果。

- [完整参数和资格标记](../results/cpw_surrogate_pso_20261020/best_parameters.json)
- [2001点预测CSV](../results/cpw_surrogate_pso_20261020/best_prediction_dense.csv)、[201点预测CSV](../results/cpw_surrogate_pso_20261020/best_prediction_native.csv)
- [全部PSO历史CSV](../results/cpw_surrogate_pso_20261020/pso_history_all_seeds.csv)、[5组结果](../results/cpw_surrogate_pso_20261020/run_results.json)、[计划与SHA](../results/cpw_surrogate_pso_20261020/plan.json)
- [预测曲线](../results/cpw_surrogate_pso_20261020/best_prediction.png)、[搜索收敛曲线](../results/cpw_surrogate_pso_20261020/convergence_all_seeds.png)

在本仓库现有Windows环境运行，`--output`必须使用尚未存在的新目录，避免覆盖已归档结果：

```powershell
.venv\Scripts\python.exe scripts/run_surrogate_pso.py --model artifacts/cpw_fixed8_training_quality_20261020/trials_1792437009956743600/T04_frequency/training/outputs/mfsnn_model.pt --config artifacts/cpw_fixed8_training_quality_20261020/trials_1792437009956743600/T04_frequency/configs/training.json --output artifacts/cpw_fixed8_pso_new_run --reference-hf D:/KJJproject/ann_cpw_fixed8_s11_20261019/data/datasets/hf_dataset.csv --allow-unvalidated-model
```

此前完整回归231项通过、20跳过；新增入口通过语法与参数检查，并由本轮真实模型执行和独立重放核验。程序测试、模型重放与PSO收敛均不替代候选的真实HF验证。

## 后续真实HF结果

用户随后授权该候选的一次CST复验，实际全带最差为−6.089139dB@3.1GHz，未达−10dB；此前−12.375330dB是代理预测，不能作为真实达标结果。完整对照、原始证据及网格状态见[候选HF复验报告](cpw_pso_candidate_hf_20261020.md)。本页保留先前有限搜索的历史数据，不用实测回填或篡改预测。
