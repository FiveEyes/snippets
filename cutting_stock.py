"""
列生成算法 (Column Generation) 求解下料问题 (Cutting Stock Problem)
=================================================================

使用 Google OR-Tools 实现。

输入:
  - stocks:  List[(原材料长度, 单价)]  —— 可用的原材料规格与对应单价
  - demands: List[(所需木棍长度, 数量)] —— 需要切割出的木棍规格与数量

输出:
  - 最优切割方案，使总原材料费用最小化

算法流程:
  1. 生成初始切割模式 (每种模式只切割一种需求件)
  2. 列生成循环:
     a. 求解受限主问题 (LP 松弛) → 获取对偶价格
     b. 对每种原材料，求解背包子问题 → 寻找负检验数的新模式
     c. 若找到改进模式则加入主问题，否则停止
  3. 用整数规划求解最终方案
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Optional

from ortools.linear_solver import pywraplp
from ortools.sat.python import cp_model


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
@dataclass
class CuttingPattern:
    """一个切割模式：选择某种原材料，按特定方式切割出若干需求件。"""
    stock_index: int          # 使用的原材料编号
    cuts: List[int]           # cuts[i] = 该模式切割出第 i 种需求件的数量


@dataclass
class CuttingSolution:
    """最终求解结果。"""
    total_cost: float
    patterns_used: List[Tuple[CuttingPattern, int]]   # (模式, 使用次数)
    lp_lower_bound: float                              # LP 松弛下界


# ---------------------------------------------------------------------------
# 核心：列生成求解器
# ---------------------------------------------------------------------------
class CuttingStockSolver:
    """
    列生成法求解多规格下料问题。

    Parameters
    ----------
    stocks : list of (length, price)
        原材料规格列表，每项为 (长度, 单价)。
    demands : list of (length, quantity)
        需求列表，每项为 (所需件长度, 所需数量)。
    """

    # 检验数阈值：小于此值视为有改进
    _RC_TOL = -1e-6
    # 对偶值缩放因子（CP-SAT 仅支持整数目标）
    _DUAL_SCALE = 100_000

    def __init__(
        self,
        stocks: List[Tuple[float, float]],
        demands: List[Tuple[float, int]],
    ) -> None:
        self.stocks = stocks
        self.demands = demands
        self.num_stocks = len(stocks)
        self.num_demands = len(demands)

        # 存放所有已生成的切割模式
        self.patterns: List[CuttingPattern] = []

    # ------------------------------------------------------------------ #
    #  初始模式生成
    # ------------------------------------------------------------------ #
    def _generate_initial_patterns(self) -> None:
        """为每种原材料 × 每种需求件生成一个简单模式（尽量多切同一种件）。"""
        for s_idx, (stock_len, _) in enumerate(self.stocks):
            for d_idx, (piece_len, _) in enumerate(self.demands):
                if piece_len <= stock_len:
                    cuts = [0] * self.num_demands
                    cuts[d_idx] = int(stock_len // piece_len)
                    self.patterns.append(CuttingPattern(s_idx, cuts))

        if not self.patterns:
            raise ValueError(
                "无法生成任何可行的初始切割模式！"
                "请检查是否所有需求件长度都超过了原材料长度。"
            )

    # ------------------------------------------------------------------ #
    #  受限主问题 (Restricted Master Problem)
    # ------------------------------------------------------------------ #
    def _solve_master_lp(self) -> Tuple[float, List[float], List[float]]:
        """
        求解受限主问题的 LP 松弛。

        Returns
        -------
        obj_value : float
            LP 最优目标值（下界）。
        duals : list[float]
            各需求约束的对偶价格。
        x_vals : list[float]
            各模式的使用量（连续值）。
        """
        solver = pywraplp.Solver.CreateSolver("GLOP")
        if solver is None:
            raise RuntimeError("无法创建 GLOP 求解器")

        # 决策变量：x[p] = 模式 p 的使用次数（连续松弛）
        x = [
            solver.NumVar(0, solver.infinity(), f"x_{p}")
            for p in range(len(self.patterns))
        ]

        # 目标：最小化总费用
        objective = solver.Objective()
        for p_idx, pat in enumerate(self.patterns):
            cost = self.stocks[pat.stock_index][1]
            objective.SetCoefficient(x[p_idx], cost)
        objective.SetMinimization()

        # 约束：满足每种需求
        demand_cts = []
        for d_idx in range(self.num_demands):
            qty = self.demands[d_idx][1]
            ct = solver.Constraint(qty, solver.infinity(), f"demand_{d_idx}")
            for p_idx, pat in enumerate(self.patterns):
                ct.SetCoefficient(x[p_idx], pat.cuts[d_idx])
            demand_cts.append(ct)

        status = solver.Solve()
        if status != pywraplp.Solver.OPTIMAL:
            raise RuntimeError(f"主问题 LP 求解失败，状态码: {status}")

        obj_value = solver.Objective().Value()
        duals = [ct.dual_value() for ct in demand_cts]
        x_vals = [x[p].solution_value() for p in range(len(self.patterns))]
        return obj_value, duals, x_vals

    # ------------------------------------------------------------------ #
    #  子问题 (Pricing Subproblem) —— 背包问题
    # ------------------------------------------------------------------ #
    def _solve_subproblem(
        self, duals: List[float]
    ) -> Optional[CuttingPattern]:
        """
        对每种原材料求解一个背包子问题，寻找检验数最小（最负）的新模式。

        子问题目标：
            max  Σ dual[i] * a[i]
            s.t. Σ piece_len[i] * a[i] ≤ stock_len
                 a[i] ≥ 0, 整数

        检验数 = stock_price - Σ dual[i] * a[i]
        若检验数 < 0，则该模式可以改进目标。

        Returns
        -------
        best_pattern : CuttingPattern or None
            若找到改进模式则返回，否则返回 None。
        """
        best_rc = self._RC_TOL
        best_pattern: Optional[CuttingPattern] = None

        # 将对偶值缩放为整数（CP-SAT 要求）
        scaled_duals = [int(round(d * self._DUAL_SCALE)) for d in duals]

        for s_idx, (stock_len, stock_price) in enumerate(self.stocks):
            model = cp_model.CpModel()

            # 变量：a[i] = 切割第 i 种需求件的数量
            a = []
            for d_idx, (piece_len, _) in enumerate(self.demands):
                ub = int(stock_len // piece_len) if piece_len <= stock_len else 0
                a.append(model.new_int_var(0, ub, f"a_{d_idx}"))

            # 容量约束
            model.add(
                sum(
                    int(self.demands[d][0]) * a[d]
                    for d in range(self.num_demands)
                )
                <= int(stock_len)
            )

            # 目标：最大化缩放后的对偶值之和
            model.maximize(
                sum(scaled_duals[d] * a[d] for d in range(self.num_demands))
            )

            cp_solver = cp_model.CpSolver()
            cp_solver.parameters.max_time_in_seconds = 10.0
            cp_status = cp_solver.solve(model)

            if cp_status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                pattern_cuts = [cp_solver.value(a[d]) for d in range(self.num_demands)]
                # 用原始（未缩放）对偶值计算真正的检验数
                dual_value = sum(
                    duals[d] * pattern_cuts[d] for d in range(self.num_demands)
                )
                reduced_cost = stock_price - dual_value

                if reduced_cost < best_rc:
                    best_rc = reduced_cost
                    best_pattern = CuttingPattern(s_idx, pattern_cuts)

        return best_pattern

    # ------------------------------------------------------------------ #
    #  最终整数规划
    # ------------------------------------------------------------------ #
    def _solve_master_ip(self) -> CuttingSolution:
        """
        使用列生成得到的所有模式，求解整数规划得到最终方案。

        Returns
        -------
        solution : CuttingSolution
        """
        solver = pywraplp.Solver.CreateSolver("SAT")   # 使用 CP-SAT 后端做 MIP
        if solver is None:
            # 退而求其次使用 CBC
            solver = pywraplp.Solver.CreateSolver("CBC")
        if solver is None:
            raise RuntimeError("无法创建整数规划求解器 (SAT/CBC)")

        # 整数变量
        x = [
            solver.IntVar(0, solver.infinity(), f"x_{p}")
            for p in range(len(self.patterns))
        ]

        # 目标
        objective = solver.Objective()
        for p_idx, pat in enumerate(self.patterns):
            cost = self.stocks[pat.stock_index][1]
            objective.SetCoefficient(x[p_idx], cost)
        objective.SetMinimization()

        # 需求约束
        for d_idx in range(self.num_demands):
            qty = self.demands[d_idx][1]
            ct = solver.Constraint(qty, solver.infinity(), f"demand_{d_idx}")
            for p_idx, pat in enumerate(self.patterns):
                ct.SetCoefficient(x[p_idx], pat.cuts[d_idx])

        status = solver.Solve()
        if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
            raise RuntimeError(f"整数规划求解失败，状态码: {status}")

        total_cost = solver.Objective().Value()
        patterns_used = []
        for p_idx, pat in enumerate(self.patterns):
            count = int(round(x[p_idx].solution_value()))
            if count > 0:
                patterns_used.append((pat, count))

        return CuttingSolution(
            total_cost=total_cost,
            patterns_used=patterns_used,
            lp_lower_bound=0.0,  # 稍后填入
        )

    # ------------------------------------------------------------------ #
    #  主入口
    # ------------------------------------------------------------------ #
    def solve(self, verbose: bool = True) -> CuttingSolution:
        """
        执行列生成算法并返回最终整数解。

        Parameters
        ----------
        verbose : bool
            是否打印迭代过程。

        Returns
        -------
        CuttingSolution
        """
        if verbose:
            print("=" * 60)
            print("  列生成算法求解下料问题 (Cutting Stock Problem)")
            print("=" * 60)
            print()
            print("原材料规格:")
            for i, (l, p) in enumerate(self.stocks):
                print(f"  [{i}] 长度 = {l}, 单价 = {p}")
            print()
            print("需求:")
            for i, (l, q) in enumerate(self.demands):
                print(f"  [{i}] 长度 = {l}, 数量 = {q}")
            print()

        # Step 1: 初始模式
        self._generate_initial_patterns()
        if verbose:
            print(f"初始模式数量: {len(self.patterns)}")
            print()

        # Step 2: 列生成迭代
        iteration = 0
        lp_obj = 0.0
        while True:
            iteration += 1
            lp_obj, duals, _ = self._solve_master_lp()

            if verbose:
                print(f"迭代 {iteration}: LP 目标值 = {lp_obj:.4f}, "
                      f"模式总数 = {len(self.patterns)}")

            new_pattern = self._solve_subproblem(duals)
            if new_pattern is None:
                if verbose:
                    print("  → 未找到改进模式，列生成收敛！")
                    print()
                break

            self.patterns.append(new_pattern)
            if verbose:
                s_idx = new_pattern.stock_index
                print(f"  → 新增模式: 原材料[{s_idx}] "
                      f"(长度={self.stocks[s_idx][0]}), "
                      f"切割方案 = {new_pattern.cuts}")

        # Step 3: 整数规划
        if verbose:
            print("-" * 60)
            print("求解最终整数规划 ...")
            print()

        solution = self._solve_master_ip()
        solution.lp_lower_bound = lp_obj

        if verbose:
            self._print_solution(solution)

        return solution

    # ------------------------------------------------------------------ #
    #  结果展示
    # ------------------------------------------------------------------ #
    def _print_solution(self, solution: CuttingSolution) -> None:
        """格式化打印求解结果。"""
        print("=" * 60)
        print("  最终求解结果")
        print("=" * 60)
        print()
        print(f"  LP 松弛下界 (最优下界):  {solution.lp_lower_bound:.4f}")
        print(f"  整数解总费用:            {solution.total_cost:.4f}")
        gap = solution.total_cost - solution.lp_lower_bound
        if solution.lp_lower_bound > 0:
            gap_pct = gap / solution.lp_lower_bound * 100
            print(f"  最优性间隙:              {gap:.4f} ({gap_pct:.2f}%)")
        print()

        total_stocks_used = 0
        total_waste = 0.0

        print("  使用的切割模式:")
        print("  " + "-" * 56)
        for idx, (pat, count) in enumerate(solution.patterns_used):
            s_len = self.stocks[pat.stock_index][0]
            s_price = self.stocks[pat.stock_index][1]
            used_len = sum(
                pat.cuts[d] * self.demands[d][0]
                for d in range(self.num_demands)
            )
            waste = s_len - used_len

            total_stocks_used += count
            total_waste += waste * count

            cuts_str = ", ".join(
                f"长度{self.demands[d][0]}×{pat.cuts[d]}"
                for d in range(self.num_demands)
                if pat.cuts[d] > 0
            )
            print(
                f"  模式 {idx + 1}: 原材料(长度={s_len}, 单价={s_price}) "
                f"× {count} 根"
            )
            print(f"           切割: [{cuts_str}]  余料: {waste}")

        print("  " + "-" * 56)
        print(f"  原材料总使用量: {total_stocks_used} 根")
        print(f"  总余料:        {total_waste:.1f}")
        print(f"  总费用:        {solution.total_cost:.4f}")
        print()

        # 验证需求满足情况
        print("  需求满足验证:")
        for d_idx, (piece_len, qty) in enumerate(self.demands):
            produced = sum(
                pat.cuts[d_idx] * count
                for pat, count in solution.patterns_used
            )
            status = "✓" if produced >= qty else "✗ 不足!"
            print(
                f"    长度 {piece_len}: 需要 {qty}, "
                f"实际切割 {produced}  {status}"
            )
        print()


# ---------------------------------------------------------------------------
# 便捷函数
# ---------------------------------------------------------------------------
def solve_cutting_stock(
    stocks: List[Tuple[float, float]],
    demands: List[Tuple[float, int]],
    verbose: bool = True,
) -> CuttingSolution:
    """
    列生成法求解下料问题的便捷入口。

    Parameters
    ----------
    stocks : list of (length, unit_price)
        原材料规格，如 [(100, 10), (120, 13)] 表示长100单价10 和 长120单价13。
    demands : list of (piece_length, quantity)
        需求规格，如 [(45, 97), (36, 610), (31, 395)] 表示需要 97 根 45 长的件等。
    verbose : bool
        是否打印详细过程。

    Returns
    -------
    CuttingSolution
        包含 total_cost, patterns_used, lp_lower_bound。
    """
    solver = CuttingStockSolver(stocks, demands)
    return solver.solve(verbose=verbose)


# ---------------------------------------------------------------------------
# 示例 / 主程序
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # ========== 示例 1: 经典单一原材料 ==========
    print("\n" + "█" * 60)
    print("  示例 1: 单一原材料规格")
    print("█" * 60 + "\n")

    stocks_1 = [
        (100, 1),     # 长度 100，单价 1（最小化使用根数）
    ]
    demands_1 = [
        (45, 97),     # 需要 97 根 长度 45 的件
        (36, 610),    # 需要 610 根 长度 36 的件
        (31, 395),    # 需要 395 根 长度 31 的件
        (14, 211),    # 需要 211 根 长度 14 的件
    ]

    sol1 = solve_cutting_stock(stocks_1, demands_1)

    # ========== 示例 2: 多种原材料规格 ==========
    print("\n" + "█" * 60)
    print("  示例 2: 多种原材料规格（不同长度和单价）")
    print("█" * 60 + "\n")

    stocks_2 = [
        (120, 15),    # 长度 120，单价 15
        (100, 10),    # 长度 100，单价 10
        (80, 7),      # 长度 80，单价 7
    ]
    demands_2 = [
        (50, 30),     # 需要 30 根 长度 50
        (40, 60),     # 需要 60 根 长度 40
        (30, 40),     # 需要 40 根 长度 30
        (20, 50),     # 需要 50 根 长度 20
    ]

    sol2 = solve_cutting_stock(stocks_2, demands_2)

    # ========== 示例 3: 用户自定义输入 ==========
    print("\n" + "█" * 60)
    print("  示例 3: 自定义调用方式")
    print("█" * 60 + "\n")

    # 直接调用 solver 类
    solver = CuttingStockSolver(
        stocks=[(200, 20), (150, 14)],
        demands=[(70, 100), (55, 80), (40, 120)],
    )
    sol3 = solver.solve(verbose=True)

    print(f"最终总费用: {sol3.total_cost}")
