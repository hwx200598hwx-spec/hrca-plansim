# -*- coding: utf-8 -*-
"""优先约束图：建图、判环、拓扑序、关键路径、下界（对应文档 02 第 5 节）。"""
from __future__ import annotations
import networkx as nx
from schema import Case


def build_graph(case: Case) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(case.task_ids)
    g.add_edges_from(case.precedence)
    return g


def check_dag(case: Case) -> tuple[bool, list]:
    g = build_graph(case)
    if nx.is_directed_acyclic_graph(g):
        return True, []
    cycles = list(nx.simple_cycles(g))
    return False, cycles


def topo_order(case: Case) -> list:
    ok, cycles = check_dag(case)
    if not ok:
        raise ValueError(f"优先约束存在环，无法排序：{cycles[:3]}")
    return list(nx.topological_sort(build_graph(case)))


def critical_path(case: Case) -> tuple[float, list]:
    """按"最快资源耗时"计算关键路径（工期下界的一部分）。"""
    g = build_graph(case)
    best = {}
    for tid in nx.topological_sort(g):
        d = min(case.duration(tid, r) for r in case.feasible(tid))
        preds = list(g.predecessors(tid))
        best[tid] = d + (max(best[p] for p in preds) if preds else 0.0)
    # 回溯一条最长路径
    cur = max(best, key=best.get)
    path = [cur]
    while True:
        preds = list(g.predecessors(cur))
        if not preds:
            break
        cur = max(preds, key=lambda p: best[p])
        path.append(cur)
    path.reverse()
    return max(best.values()), path


def lower_bound(case: Case) -> float:
    """LB = max(关键路径, Σ最快耗时 / 资源数)。若方案工期 < LB，说明数据或模型有错。"""
    cp, _ = critical_path(case)
    total = sum(min(case.duration(tid, r) for r in case.feasible(tid)) for tid in case.task_ids)
    return max(cp, total / max(len(case.resource_ids), 1))


def describe(case: Case) -> dict:
    cp, path = critical_path(case)
    return {
        "case": case.case_id,
        "n_tasks": len(case.tasks),
        "n_resources": len(case.resources),
        "critical_path": round(cp, 2),
        "critical_tasks": path,
        "lower_bound": round(lower_bound(case), 2),
    }
