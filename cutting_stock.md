# Cutting Stock Problem

一个用于展示“下料问题（Cutting Stock Problem）”列生成算法实现的 Python 示例仓库。

## 项目简介

本仓库包含一个基于 Google OR-Tools 的下料问题求解器，使用列生成（Column Generation）方法，求解多规格原材料与多种需求件的最优切割方案，目标是最小化原材料总成本。

## 主要功能

- 使用 OR-Tools GLOP 求解受限主问题（LP 松弛）
- 使用 OR-Tools CP-SAT 求解背包子问题，生成改进切割模式
- 最终使用整数规划求解最优切割方案
- 支持多种原材料规格与多种需求件规格
- 包含示例用例，方便快速测试与演示

## 依赖

- Python 3.8+
- OR-Tools

安装依赖：

```bash
pip install ortools
```

## 使用方法

直接运行示例：

```bash
python cutting_stock.py
```

也可以在代码中直接调用 `solve_cutting_stock` 函数或 `CuttingStockSolver` 类：

```python
from cutting_stock import solve_cutting_stock

stocks = [
    (120, 15),
    (100, 10),
    (80, 7),
]
demands = [
    (50, 30),
    (40, 60),
    (30, 40),
    (20, 50),
]
solution = solve_cutting_stock(stocks, demands, verbose=True)
print(solution.total_cost)
```

## 输入格式说明

- `stocks`: 原材料列表，每项为 `(length, unit_price)`，表示原材料长度和对应单价。
- `demands`: 需求列表，每项为 `(piece_length, quantity)`，表示所需件长度和数量。

示例：

```python
stocks = [(100, 10), (120, 13)]
demands = [(45, 97), (36, 610), (31, 395)]
```

## 输出说明

最终输出结果包含：

- `total_cost`: 最优切割方案的总成本
- `patterns_used`: 使用的切割模式及对应次数
- `lp_lower_bound`: LP 松弛下界，用于评估整数解与松弛下界之间的最优性间隙

## 文件说明

- `cutting_stock.py`：核心实现文件，包含列生成算法、数据结构、主流程与示例演示。

## 注意事项

- 该实现依赖 OR-Tools，如果未安装会无法运行。
- 对于较大规模的问题，CP-SAT 求解背包子问题时可能需要较多计算时间。
- 若所有需求件长度都超过可用原材料长度，程序会抛出异常并提示无法生成初始切割模式。
