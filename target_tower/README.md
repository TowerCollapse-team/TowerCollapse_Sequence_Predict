# 单块搭建任务 v1

本任务给定整座塔的目标中心序列，让 planner 从空场景开始，每层放一块积木。每次执行后，MuJoCo 把真实塔状态反馈给下一步。交付包含任务环境、两种 planner、目标数据集、离线报告和可视化。这里的 **任务 v1** 指一层一块的任务版本，**Predictor v2** 指仓库已有模型，`dataset_v2/` 指扩充后的题集版本。

## 任务设定

| 项目 | 约定 |
|---|---|
| 输入 | `target_xy_cm` 为 4–10 个世界坐标下的 `[x,y]`，单位 cm。第一项必须为 `[0,0]`，底座计入层数。旧样例也可用 `target_x_cm`。 |
| 动作 | `{"block":"C","x_cm":2,"y_cm":1}` 表示选块型并指定释放点。一次只放一块，释放朝向固定。 |
| 块型 | A–E 的宽度分别为 7、9、11、13、15 cm，深度均为 10 cm，高度均为 7 cm。每种可重复取用。 |
| 状态 | MuJoCo 保留已搭积木的位置、四元数和速度。新块释放后，旧块可以移动。 |
| 执行 | 几何预检用顶块投影检查接触机会并计算释放高度。中间层执行 1 秒，末层执行 6 秒。 |
| 倒塌 | 相对该步释放时的状态，任一块位移超过 3.5 cm 或旋转超过 30°，持续约 0.1 秒则判倒塌。窗口结束还检查相邻块中心高度顺序。 |
| 成功 | 搭满指定层数且通过执行检查。倒塌、未完成和非法动作分别记录。 |

正式对比报告完成率、倒塌率和成功局的**所有层平均平面误差**。v2 还输出所有层误差之和 `total_error_cm`。CLI 的历史 `score` 是 0–100 分，成功局对第 2 层至最后一层计算 `100 * mean(max(0, 1 - error_cm/3))`，失败局记零。CLI 的历史 `mean_error_cm` 同样排除底座，和 benchmark 的全层平均口径有区别。

## Planner 与闭环流程

### 默认 MuJoCo 贪心

1. 首层只试原点。之后枚举目标周围半径 2 cm 的整数偏移，加上场景原点。
2. 以指令坐标离目标的距离排序，同一落点按 E 到 A 尝试。
3. 从同一个当前塔状态逐个试跑，选第一个通过几何和仿真检查的候选。失败的试跑可以丢弃。保留入选候选的真实末状态，再选下一层。
4. 生成动作序列后，由评估器从空塔重放评分。

### Predictor v2 贪心

1. 首层只试原点。之后枚举目标点及沿 x、y 分别偏移 ±1 cm 的邻点，与五种块型组合。
2. 几何筛选后，把已有块的实际位置和姿态加上候选块拟放位姿组装为 spec。调用 `PredictorV2.predict_batch()`，候选无需 MuJoCo 预演。模型的静态输入将初始速度设为零。
3. 使用仓库的风险函数。风险 R 为 0.7 倍倒塌分数，加上 0.3 倍按本批候选最大位移归一化的位移项。位置 E 为所有已放层预测中心到目标的平均平面距离。中间层取 1 秒预测，末层取模型轨迹最后的 3 秒预测。
4. 选择最低成本 `lambda * R + (1 - lambda) * min(E / 3 cm, 1)`，默认 lambda 为 0.5。同成本按固定候选枚举顺序选择。
5. MuJoCo 只执行选中的动作，反馈真实状态。真实倒塌立即结束，末层没有长仿真试错回退。回放、评分和 `predictor_trace` 来自这次执行。

两种方法共用执行环境，但候选集、可用信息和排序依据有区别。端到端对照比较的是两套策略的表现。要估计预测器本身的收益，需要进一步使用相同候选集和排序口径。

## 数据与结果

| 数据 | 文件与用途 |
|---|---|
| 旧版回归与调参集 | [lambda_cases.json](lambda_cases.json)，28 题，开发与测试各 14，七种目标路径。 |
| 旧版 v2 对比 | [lambda_report.json](lambda_report.json)，逐题状态、预测动作、各权重指标。 |
| 旧版 MuJoCo 对照 | [lambda_mujoco_baseline.json](lambda_mujoco_baseline.json)，同 28 题默认贪心结果。 |
| 固定动作压力扫描 | [stress_results.json](stress_results.json) 288 局，[stress_xy.json](stress_xy.json) 864 局。它们执行预设序列，用来研究高度、偏移方向和块型对物理结果的影响。 |
| 新主集 | [dataset_v2/cases.json](dataset_v2/cases.json)，240 题，开发 156、测试 84。另有 16 道压力题。 |
| 新主集说明和目录 | [数据集 README](dataset_v2/README.md)、[可视化总表](dataset_v2/index.html)、[CSV](dataset_v2/catalogue.csv)、[筛选统计](dataset_v2/screening.json) 和 [逐题 PNG](dataset_v2/images/)。 |

新题集从 720 个目标中筛选，每个高度档 80 题。覆盖任意方向、逐层变向、晚折返、变步长、延迟偏移和回中心。主集每题均有稳定回放且全层平均误差不超过 0.75 cm 的参考序列。开发与测试按源组划分，测试另留出 40 道回中心题。参考动作仅用于验收，planner 输入只使用目标。压力集单独统计。参见数据集 README 中的难度分布和局限。

旧测试集上默认 MuJoCo 贪心完成 14/14，v2 五档权重均完成 11/14。成功局每层误差在 lambda=0、0.25、0.5、0.75、1 时分别为 0.502、0.445、0.445、0.481、0.865 cm。新题集只抽测了 4 层渐进偏移 `T1-02-0` 和 8 层转向 `T3-12-0`，两种 planner 均完成。新题集尚无全量排名。

## 文件导航

| 路径 | 职责 |
|---|---|
| [pipeline.py](pipeline.py) | 任务校验、MuJoCo 环境、默认贪心、固定动作回放、评分、CLI。 |
| [predictor_planner.py](predictor_planner.py) | 将目标和当前状态转换成候选 spec，使用 v2 排序并闭环执行。 |
| [../seqpred/infer_api_v2.py](../seqpred/infer_api_v2.py) | 仓库已有的零预演预测接口。 |
| [../planner/risk.py](../planner/risk.py) | 候选风险公式。 |
| [../weights/v2_distill_so2.pt](../weights/v2_distill_so2.pt) | 默认 v2 权重，可用 `--checkpoint` 替换。 |
| [build_dataset.py](build_dataset.py) | 新题集生成、参考验收、分组划分和图表导出。 |
| [tune_lambda.py](tune_lambda.py) | 旧 28 题的开发集网格搜索及测试。 |
| [replay.html](replay.html)、[export_gif.py](export_gif.py) | HTML 回放模板，以及无需 JavaScript 的 GIF 导出。 |
| [example.json](example.json)、[example_xy.json](example_xy.json) | 最小 x-only 和二维目标输入。 |

## 复现

在仓库根目录运行。已验证环境为 Python 3.11、MuJoCo 3.2.7、NumPy、PyTorch CPU 和 Pillow。默认仿真不需要 PyTorch，题集制图和 GIF 导出需要 Pillow。Windows 上 MuJoCo 报随包插件 `WinError 1114` 时，可对本任务启用核心仿真模式。

```powershell
$env:TARGET_TOWER_CORE_ONLY = "1"

# 默认 MuJoCo 贪心
& .\.venv\Scripts\python.exe target_tower/pipeline.py evaluate target_tower/example_xy.json

# Predictor v2 和回放
& .\.venv\Scripts\python.exe target_tower/pipeline.py evaluate target_tower/example_xy.json --planner predictor --lambda 0.5 --replay target_tower/predictor_v2_replay.html
& .\.venv\Scripts\python.exe target_tower/export_gif.py target_tower/predictor_v2_replay.html target_tower/predictor_v2_replay.gif

# 旧题集调参
& .\.venv\Scripts\python.exe target_tower/tune_lambda.py target_tower/lambda_cases.json target_tower/lambda_report.json --all-test-weights

# 新题集重新生成，会更新 dataset_v2 下的交付文件
& .\.venv\Scripts\python.exe target_tower/build_dataset.py
```

要挑一条新题运行，可从 `dataset_v2/cases.json` 取出该条记录的 `target_xy_cm`，保存为只包含该字段的 JSON，再传给 `evaluate`。若加入 `actions`，默认入口会直接重放指定序列。静态图总表和 PNG 可直接用浏览器打开。
