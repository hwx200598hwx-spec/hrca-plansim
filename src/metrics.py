# -*- coding: utf-8 -*-
"""指标计算与方案校验（对应文档 03 第 3 节）。"""
from __future__ import annotations
from schema import Case


def evaluate(case: Case, plan: dict, sim: dict | None = None) -> dict:
    if not plan.get("assignments"):
        return {"feasible": False}
    T = plan["makespan"]
    busy = {r: 0.0 for r in case.resource_ids}
    ergo = 0.0
    for a in plan["assignments"]:
        busy[a["resource"]] += a["end"] - a["start"]
        if case.is_human(a["resource"]):
            ergo += a["ergo"]
    waits = {r: max(0.0, T - busy[r]) for r in case.resource_ids}
    utils = {r: (busy[r] / T if T else 0.0) for r in case.resource_ids}
    out = {
        "feasible": True,
        "makespan": round(T, 2),
        "wait": {r: round(v, 2) for r, v in waits.items()},
        "wait_total": round(sum(waits.values()), 2),
        "util": {r: round(v, 3) for r, v in utils.items()},
        "ergonomic": ergo,
        "balance": round(sum(busy.values()) / (len(busy) * T), 3) if T else 0.0,
        "zone_violations": zone_violations(case, plan),
    }
    if sim is not None and sim.get("makespan") is not None:
        out.update({
            "sim_makespan": round(sim["makespan"], 4),
            "sim_delta_pct": round(sim["delta_pct"], 4),
            "sim_reconciled": bool(sim["reconciled"]),
            "task_wait_total": round(sim.get("task_wait_total", 0.0), 4),
            "task_wait_zone_total": round(sim.get("task_wait_zone_total", 0.0), 4),
            "physics_ok": bool(sim.get("physics", {}).get("physics_ok", False)),
        })
    return out


def zone_violations(case: Case, plan: dict) -> int:
    """检查共享工作区是否出现"人机同时作业"（安全约束被违反的次数）。"""
    bad = 0
    rows = plan["assignments"]
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            za = case.task(a["task"]).zone
            zb = case.task(b["task"]).zone
            if za != zb or not case.is_shared(za):
                continue
            overlap = min(a["end"], b["end"]) - max(a["start"], b["start"])
            if overlap > 1e-9:
                bad += 1
    return bad


def gap(plan: dict, opt: float | None) -> float | None:
    if not opt or plan.get("makespan") is None:
        return None
    return (plan["makespan"] - opt) / opt * 100


def fmt_row(name: str, m: dict, opt: float | None = None) -> str:
    if not m.get("feasible"):
        return f"{name:<22} {'不可行':>8}"
    g = gap({"makespan": m["makespan"]}, opt)
    if g is not None and abs(g) < 0.5:
        g = 0.0
    gs = f"{g:+.1f}%" if g is not None else "—"
    viol = m["zone_violations"]
    flag = f"  ← 违反共享区约束 {viol} 次" if viol else ""
    return (f"{name:<22} {m['makespan']:>7.1f} {m['wait_total']:>7.1f} "
            f"{m['util'][list(m['util'])[0]]*100:>6.0f}% {m['ergonomic']:>7.0f} {gs:>8}{flag}")
