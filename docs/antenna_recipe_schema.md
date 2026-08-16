# 天线配方（Antenna Recipe）

本工程把一副天线拆成两个配置层：

- `configs/antennas/*.json`：与天线结构有关的可复用配方，包括设计变量、固定参数、材料、几何、端口、边界和论文依据。
- `configs/*.json`：一次具体实验，包括样本数、频段、LF/HF 精度、CST 路径、输出目录和训练参数。

实验配置通过相对路径引用配方：

```json
"antenna": {
  "recipe": "antennas/paper_2024_antenna1_wideband_monopole.json"
}
```

实验配置和天线配方都必须声明 `"schema_version": 2`。程序会拒绝高于当前能力的实验配置版本，也会拒绝不是 v2 的天线配方；未知几何操作或端口类型同样会在启动 CST 前失败。

## 从论文到配方

论文不能视为完整的 CST 工程规范。整理配方时必须记录三类信息：

1. 论文明确给出的设计变量、上下界、固定尺寸、材料与频段。
2. 从结构图中确认的拓扑关系，例如 `L` 是单边槽臂长度还是总长度。
3. 论文未给出但 CST 必须使用的工程假设，例如有限地板尺寸、金属厚度、损耗角正切和端口参考面。

第三类信息必须写入 `source.assumptions`，并在批量运行前用少量 pilot 样本校准。

## 设计变量

变量名不再限定为 `W` 和 `L`，也不限定变量数量：

```json
"variables": {
  "radius": {
    "bounds": [8.0, 15.0],
    "unit": "mm",
    "description": "annular-slot outer radius"
  },
  "gap": {
    "bounds": [0.2, 1.2],
    "unit": "mm"
  }
}
```

变量声明的顺序会成为 LHS、任务清单、CSV 和 MFSNN 输入的顺序。频率始终自动追加为最后一个输入。

论文配方还应包含全部可见参数的 `parameters` 目录。界面从此目录生成参数表；`selected=true` 的参数进入 `variables`，其他参数进入 `fixed`：

```json
"parameters": {
  "W": {
    "value": 7.5,
    "bounds": [5.0, 10.0],
    "unit": "mm",
    "description": "slot width",
    "source": "paper",
    "selected": true
  },
  "metal_thickness": {
    "value": 0.035,
    "unit": "mm",
    "source": "engineering_assumption",
    "selected": false
  }
}
```

用户可以在界面中改变选择。例如把 `feed_gap` 勾选为第三个设计变量并填写范围后，程序会自动生成三维 LHS，导出三个参数列，并以 `[W, L, feed_gap, frequency]` 训练网络。

## 固定参数与表达式

`fixed` 中保存数值常量。几何坐标可以使用变量和固定参数组成的安全算术表达式：

```json
"fixed": {
  "board_width": 80.0,
  "substrate_thickness": 1.6
}
```

```json
"x": ["-board_width/2", "board_width/2"]
```

表达式只允许数值、已声明参数以及 `+ - * / **` 和括号；函数调用、属性访问和代码执行会被拒绝。

## 材料

当前解释器可创建普通介质，CST 内置的 `PEC`、`Vacuum` 可直接用于几何体：

```json
"materials": [
  {
    "name": "MFSNN_FR4",
    "kind": "dielectric",
    "epsilon_r": "epsilon_r",
    "loss_tangent": "loss_tangent"
  }
]
```

当 LF 的 `lossy_material` 为 `false` 时，解释器把介质损耗设为零；HF 使用配置中的损耗值。

## 几何操作

`operations` 按顺序执行。目前支持：

- `brick`：长方体，可用于基板、贴片、地板、矩形槽和馈线。
- `cylinder`：沿 z 轴的圆柱，可用于圆贴片、圆孔和环形槽的布尔工具。
- `polygon`：平面点列沿 z 方向拉伸，用于倒角地等任意直边轮廓。
- `ellipse`：用可配置点数近似椭圆并沿 z 方向拉伸，`diameter_x` 与 `diameter_y` 表示完整轴长。
- `subtract`、`add`、`intersect`：CST 实体布尔运算。
- `delete`：删除指定实体。

长方体示例：

```json
{
  "op": "brick",
  "name": "substrate",
  "component": "antenna",
  "material": "MFSNN_FR4",
  "x": ["-board_width/2", "board_width/2"],
  "y": ["-board_length/2", "board_length/2"],
  "z": [0, "substrate_thickness"]
}
```

布尔开槽示例：

```json
{
  "op": "subtract",
  "target": "antenna:ground",
  "tool": "tools:slot_tool"
}
```

样条曲线、阵列复制、共形曲面等尚未承诺为纯配置功能。遇到这些结构时，应先给解释器增加一个经过 CST 验证的通用构件，再在配方中调用。

## 边界与端口

边界按 CST 名称声明。当前配方解释器已经验证波导端口；离散端口会作为后续 LF 校准功能加入，不应在未验证时自动替换：

```json
"ports": [
  {
    "kind": "waveguide",
    "number": 1,
    "orientation": "ymin",
    "modes": 1,
    "x": ["-port_width/2", "port_width/2"],
    "y": ["-board_length/2", "-board_length/2"],
    "z": [0, "substrate_thickness+metal_thickness"]
  }
]
```

## 校验与试建模

先做不启动 CST 的配置检查：

```powershell
python windows_cli.py validate --config configs\antenna1_paper.json
```

再用各设计变量的代表值实际构建一个 CST 工程，不运行求解器：

```powershell
python windows_cli.py build --config configs\antenna1_smoke.json
```

人工检查结构、端口、边界和网格后，明确写入确认记录：

```powershell
python windows_cli.py approve --config configs\antenna1_smoke.json
```

GUI 中对应“确认模型正确”按钮。没有确认记录时批量仿真会被强制暂停；配方、参数角色、上下界或固定值变化后，配置指纹改变，旧确认自动失效。新增天线必须遵循“配置校验 -> 单模型构建 -> 人工确认 -> 少量 LF/HF pilot -> 批量采样”的顺序。
