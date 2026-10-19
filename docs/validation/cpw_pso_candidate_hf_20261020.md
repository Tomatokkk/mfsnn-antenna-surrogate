# CPW：PSO候选的实际CST复验未达标

日期：2026-10-20，北京时间。按用户“用这个答案用CST仿真一下”的指令，对上一轮seed103的完整精度候选执行一次真实HF，不重训、不重跑PSO、不追加其他仿真。

**本次真实CST全带最差S11为−6.089139dB，出现在3.1GHz；没有达到3.1–10.6GHz全带≤−10dB目标。** 该候选此前的代理全带最差预测为−12.375330dB，目标指标乐观6.286191dB。不能将这组参数作为已达标天线交付。

## 同一结构的预测与真实结果

| 指标 | 数值 |
|---|---:|
| MFSNN密频预测全带最差值，2001点 | −12.375330dB，5.6275GHz |
| MFSNN在CST相同201点上的最差值 | −12.383563dB，3.775GHz |
| 实际CST全带最差值，201点 | **−6.089139dB，3.1GHz** |
| 密频预测最差值−真实最差值 | −6.286191dB，负号表示过于乐观 |
| 同一3.1GHz点，MFSNN预测 | −14.860443dB |
| 同一3.1GHz点，实际CST | −6.089139dB |
| 201点复数S11 RMSE | 0.193903 |
| 201点S11 dB曲线RMSE | 5.813854dB |
| 实际导出点中满足−10dB的区间 | 5.2–10.6GHz |

线性插值估计−10dB交点约5.17419GHz，只作读图参考，不是连续频带认证。本次原生1D曲线和Touchstone导出均为201点，原生曲线最差值为−6.0891394203dB，导出曲线为−6.0891394214dB，两者一致。

![同一PSO候选的代理预测与真实CST](../results/cpw_candidate_hf_20261020/comparison.png)

这里黑线与蓝线是同一个候选的实际HF和预测。此前PSO图中用于参考的旧最好HF属于另一结构，不能拿它作为本候选的复验结果。

## 执行范围与证据

- 只执行1个HF任务：`prediction_hf_4fc65d958fbf4c41`。没有LF、远场、增益或功率损耗仿真，没有其他端口/网格对照场景。
- 使用既有`CampaignController._job()`生成完整job，直接运行冻结版本的生产`cst_worker.py`。用户已明确授权单候选复验；未伪造GUI模型审批记录，也未为此再做预览仿真。
- 8个完整精度几何参数、7个固定实体量和端口数值设置均与PSO答案一致；HF、端口、几何实现、材料、边界和频率配置与T04训练标签协议一致。
- 模型SHA为`c49bb34cbfae3e7a6fe8402213a85785df7cafc20034b9a99a217ac383ab3ebb`；源代码提交为`1d336ff`。模型、job、输入配置及冻结CST源代码SHA复核通过。
- 原生参考阻抗全为50Ω，无缺失或未定义模态警告。Touchstone头为`# GHz S RI R 50`，独立解码后与CSV的频率差和复数差均为0。
- 完成1次宽带扫频，17个插值求解采样点后满足频率插值收敛条件，再导出201点；124,134个网格单元。
- 总用时564.619秒，约**9分25秒**；其中求解552.273秒，约9分12秒。没有启动第二次仿真。

## 网格状态与代理结论的边界

初始网格自适应达到原协议16轮上限，最后ΔS为0.00077986，高于设置的0.0005，未满足初始停止准则。该次单宽带扫频的曲线、归一化和模式检查通过；没有全带网格收敛证明，`mesh_convergence_proven=false`。频率插值收敛不等于网格收敛。

参数/物理版本/数值协议/标签对照未见错配，因此应如实记录：**代理对这一新候选的匹配程度存在明显误判。** Gx、Gy几乎位于11mm上界，候选与已有HF几何距离较大；当前17个HF拟合结构及3个开发验证结构未能约束住这个区域。训练拟合误差变小，不是此处预测误差的保证。

网格触顶是尚未消除的数值不确定性。没有网格对比证据，不能把约6.29dB差距全部归因于网格，也不能用它豁免代理误差。当前证据否定了该候选的“预测达标”结论，但不能证明整个物理设计域不存在−10dB结构。

当前已观测的最好真实HF仍是旧`formal_hf_00000`，全带最差−8.549172dB；本次候选比它差约2.460033dB，未替换该已知基准。新候选结果保存在独立目录，未写回旧训练CSV或自动加入训练集。

## 文件位置

本机完整工程、配套结果与源快照：

`C:\Users\Administrator\Documents\ChatGPT\ann\artifacts\cpw_fixed8_candidate_hf_20261020`

实际CST工程：

`C:\Users\Administrator\Documents\ChatGPT\ann\artifacts\cpw_fixed8_candidate_hf_20261020\experiment\cst\jobs\prediction_hf_4fc65d958fbf4c41\model.cst`

配套的`model`目录保存CST结果，工程与该目录均保留在本机，没有只留下一个无结果的曲线截图。

随报告保存的精简证据：

- [完整复验JSON](../results/cpw_candidate_hf_20261020/verification_result.json)、[预测/实际对照CSV](../results/cpw_candidate_hf_20261020/comparison.csv)
- [完整参数](../results/cpw_candidate_hf_20261020/candidate.json)、[实际job配置](../results/cpw_candidate_hf_20261020/job.json)、[任务状态](../results/cpw_candidate_hf_20261020/status.json)
- [真实S11 CSV](../results/cpw_candidate_hf_20261020/s11.csv)、[原始Touchstone](../results/cpw_candidate_hf_20261020/s11.s1p)、[原生50Ω曲线](../results/cpw_candidate_hf_20261020/native_s11_50ohm.csv)
- [模式/数值检查](../results/cpw_candidate_hf_20261020/sampling_report.json)、[CST Model.log](../results/cpw_candidate_hf_20261020/Model.log)、[CST输出日志](../results/cpw_candidate_hf_20261020/output.txt)
- [文件及工程SHA](../results/cpw_candidate_hf_20261020/evidence_manifest.json)、[冻结源码与启动清单](../results/cpw_candidate_hf_20261020/launch_spec.json)

归档job的`output_dir`指向已完成工程，不要直接重跑覆盖。若将来另做实验，必须使用新目录和独立记录；本次没有追加实验。
