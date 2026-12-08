# -*- coding: utf-8 -*-
"""CP-SAT 精确模型（对应文档 02 第 2、3 节）。

决策：每道工序选一个可行资源；确定各工序开始时间。
约束：唯一分配、优先关系、资源不重叠、共享区互斥、安全降速（在 duration 里）。
目标：最小化总工期（可选：把人工人因负荷作为第二目标上限）。
"""
from __future__ import annotations
from ortools.sat.python import cp_model
from schema import Case

SCALE = 10  # 1/10 分钟


def solve(case: Case, time_limit: float = 30.0, workers: int = 4,
          ergo_cap: int | None = None,
          fixed_assignment: dict[str, str] | None = None) -> dict:
    m = cp_model.CpModel()
    n = len(case.tasks)
    horizon = int(sum(max(case.duration(t, r) for r in case.feasible(t)) for t in case.task_ids) * SCALE) + 10

    x, start, end, iv = {}, {}, {}, {}
    for t in case.tasks:
        for r in case.feasible(t.id):
            d = int(round(case.duration(t.id, r) * SCALE))
            x[t.id, r] = m.NewBoolVar(f"x_{t.id}_{r}")
            start[t.id, r] = m.NewIntVar(0, horizon, f"s_{t.id}_{r}")
            end[t.id, r] = m.NewIntVar(0, horizon, f"e_{t.id}_{r}")
            iv[t.id, r] = m.NewOptionalIntervalVar(
                start[t.id, r], d, end[t.id, r], x[t.id, r], f"iv_{t.id}_{r}")

    # 约束1：每道工序恰好一个执行者
    for t in case.tasks:
        m.AddExactlyOne([x[t.id, r] for r in case.feasible(t.id)])
        if fixed_assignment is not None and t.id in fixed_assignment:
            chosen = fixed_assignment[t.id]
            if (t.id, chosen) not in x:
                raise ValueError(f"固定分配不可行：工序 {t.id} 不能由资源 {chosen} 执行")
            m.Add(x[t.id, chosen] == 1)

    # 约束2：优先关系
    for a, b in case.precedence:
        for ra in case.feasible(a):
            for rb in case.feasible(b):
                m.Add(end[a, ra] <= start[b, rb]).OnlyEnforceIf([x[a, ra], x[b, rb]])

    # 约束3：同一资源不重叠
    for r in case.resource_ids:
        ivs = [iv[t.id, r] for t in case.tasks if (t.id, r) in iv]
        if len(ivs) > 1:
            m.AddNoOverlap(ivs)

    # 约束4：共享工作区互斥（同一时刻只能有一个作业在该区域）
    for zone_id, z in case.zones.items():
        if not z.get("shared"):
            continue
        zivs = [iv[t.id, r] for t in case.tasks if t.zone == zone_id
                for r in case.feasible(t.id)]
        if len(zivs) > 1:
            m.AddNoOverlap(zivs)

    # 目标
    mk = m.NewIntVar(0, horizon, "makespan")
    for t in case.tasks:
        for r in case.feasible(t.id):
            m.Add(mk >= end[t.id, r]).OnlyEnforceIf(x[t.id, r])

    if ergo_cap is not None:
        human_ergo = sum(
            t.ergonomic_load * x[t.id, r]
            for t in case.tasks for r in case.feasible(t.id) if case.is_human(r)
        )
        m.Add(human_ergo <= ergo_cap)

    m.Minimize(mk)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = workers
    status = solver.Solve(m)
    status_name = solver.StatusName(status)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"case_id": case.case_id, "solver": "cpsat", "status": status_name,
                "assignments": [], "makespan": None, "ergonomic": None,
                "objective_value": None, "solve_time": round(solver.WallTime(), 3)}

    assignments = []
    for t in case.tasks:
        for r in case.feasible(t.id):
            if solver.Value(x[t.id, r]):
                assignments.append({
                    "task": t.id, "name": t.name, "resource": r,
                    "start": solver.Value(start[t.id, r]) / SCALE,
                    "end": solver.Value(end[t.id, r]) / SCALE,
                    "ergo": t.ergonomic_load,
                })
    assignments.sort(key=lambda a: a["start"])
    ergo = sum(a["ergo"] for a in assignments if case.is_human(a["resource"]))
    return {
        "case_id": case.case_id, "solver": "cpsat", "status": status_name,
        "assignments": assignments, "makespan": solver.Value(mk) / SCALE,
        "ergonomic": ergo, "objective_value": solver.ObjectiveValue() / SCALE,
        "solve_time": round(solver.WallTime(), 3),
    }
