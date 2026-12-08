# -*- coding: utf-8 -*-
"""基线算法：贪心列表调度 + 随机采样 + 文献式基线（线平衡式分配、分离式求解）。

对应文档 03 第 2 节及 00_交接说明.md 待办 ⑤：
- greedy: 经验列表调度（LPT，可选是否遵守共享区互斥）
- random_search: 随机分配 + 拓扑序采样
- line_balance: 文献基线 1——装配线平衡式分配（RPW 位置权重 + 静态负载均衡分配 + 列表排程）
- decoupled: 文献基线 2——两阶段分离式求解（阶段 1 独立分配，阶段 2 固定分配下 CP-SAT 精确排序）
"""
from __future__ import annotations
import random
import time
from schema import Case
from task_graph import topo_order
import model_cpsat


def greedy(case: Case, priority: str = "longest", respect_zones: bool = True) -> dict:
    """按拓扑序逐道安排：每道工序选"最早能开工"的资源。

    respect_zones=True 时，共享工作区被当作"容量为 1 的资源"，
    人机不会同时进入同一共享区（安全排法）；
    respect_zones=False 时是工厂里"只看设备空不空"的经验排法，可能违规。
    """
    # 列表调度：每次从"前驱都已排完"的候选里挑一道（LPT：耗时长的先排）
    done: list = []
    finish = {}
    res_free = {r: 0.0 for r in case.resource_ids}
    zone_free = {z: 0.0 for z in case.zones if case.is_shared(z)}
    assignments = []
    preds_of = {tid: [a for a, b in case.precedence if b == tid] for tid in case.task_ids}
    while len(done) < len(case.task_ids):
        ready_tasks = [t for t in case.task_ids
                       if t not in finish and all(p in finish for p in preds_of[t])]
        if not ready_tasks:
            raise ValueError("优先约束存在环，无法调度")
        if priority == "longest":
            tid = max(ready_tasks, key=lambda t: max(case.duration(t, r) for r in case.feasible(t)))
        else:
            tid = ready_tasks[0]
        ready = max([finish[p] for p in preds_of[tid]], default=0.0)
        zone = case.task(tid).zone
        z_ready = zone_free.get(zone, 0.0) if respect_zones else 0.0
        best = None
        for r in case.feasible(tid):
            st = max(ready, res_free[r], z_ready)
            en = st + case.duration(tid, r)
            if best is None or en < best[2]:
                best = (r, st, en)
        r, st, en = best
        res_free[r] = en
        if respect_zones and zone in zone_free:
            zone_free[zone] = en
        finish[tid] = en
        done.append(tid)
        t = case.task(tid)
        assignments.append({"task": tid, "name": t.name, "resource": r,
                            "start": st, "end": en, "ergo": t.ergonomic_load})
    assignments.sort(key=lambda a: a["start"])
    ergo = sum(a["ergo"] for a in assignments if case.is_human(a["resource"]))
    return {"case_id": case.case_id, "solver": f"greedy-{priority}", "status": "HEURISTIC",
            "assignments": assignments, "makespan": max(finish.values()),
            "ergonomic": ergo, "objective_value": max(finish.values()), "solve_time": 0.0}


def random_search(case: Case, n_iter: int = 200, seed: int = 0,
                  respect_zones: bool = True) -> dict:
    """随机分配 + 拓扑序，取最好的一次。用来回答"问题是不是太简单"。"""
    rng = random.Random(seed)
    best = None
    order = topo_order(case)
    for _ in range(n_iter):
        res_free = {r: 0.0 for r in case.resource_ids}
        zone_free = {z: 0.0 for z in case.zones if case.is_shared(z)}
        finish, assignments = {}, []
        for tid in order:
            opts = case.feasible(tid)
            rng.shuffle(opts)
            preds = [a for a, b in case.precedence if b == tid]
            ready = max([finish[p] for p in preds], default=0.0)
            r = opts[0]
            zone = case.task(tid).zone
            z_ready = zone_free.get(zone, 0.0) if respect_zones else 0.0
            st = max(ready, res_free[r], z_ready)
            en = st + case.duration(tid, r)
            res_free[r] = en
            if respect_zones and zone in zone_free:
                zone_free[zone] = en
            finish[tid] = en
            t = case.task(tid)
            assignments.append({"task": tid, "name": t.name, "resource": r,
                                "start": st, "end": en, "ergo": t.ergonomic_load})
        mk = max(finish.values()) if finish else 0.0
        if best is None or mk < best["makespan"]:
            assignments.sort(key=lambda a: a["start"])
            ergo = sum(a["ergo"] for a in assignments if case.is_human(a["resource"]))
            best = {"case_id": case.case_id, "solver": f"random-{n_iter}", "status": "HEURISTIC",
                    "assignments": assignments, "makespan": mk, "ergonomic": ergo,
                    "objective_value": mk, "solve_time": 0.0}
    return best


def _positional_weights(case: Case) -> dict[str, float]:
    """计算经典装配线平衡的 Ranked Positional Weight (RPW) 位置权重。

    PW(i) = avg_d(i) + sum_{j in descendants(i)} avg_d(j)
    """
    succs: dict[str, list[str]] = {tid: [] for tid in case.task_ids}
    for a, b in case.precedence:
        succs[a].append(b)

    avg_d = {
        tid: sum(case.duration(tid, r) for r in case.feasible(tid)) / len(case.feasible(tid))
        for tid in case.task_ids
    }

    desc_cache: dict[str, set[str]] = {}

    def get_desc(tid: str) -> set[str]:
        if tid not in desc_cache:
            ds: set[str] = set()
            for nxt in succs[tid]:
                ds.add(nxt)
                ds.update(get_desc(nxt))
            desc_cache[tid] = ds
        return desc_cache[tid]

    return {
        tid: avg_d[tid] + sum(avg_d[d] for d in get_desc(tid))
        for tid in case.task_ids
    }


def _schedule_fixed(case: Case, fixed_map: dict[str, str],
                    priority_score: dict[str, float],
                    respect_zones: bool = True) -> tuple[list[dict], float]:
    """给定固定任务分配，按优先级（如 RPW 降序）执行拓扑列表排程。"""
    preds_of = {tid: [a for a, b in case.precedence if b == tid] for tid in case.task_ids}
    res_free = {r: 0.0 for r in case.resource_ids}
    zone_free = {z: 0.0 for z in case.zones if case.is_shared(z)}
    finish: dict[str, float] = {}
    assignments: list[dict] = []

    while len(finish) < len(case.task_ids):
        ready_tasks = [
            t for t in case.task_ids
            if t not in finish and all(p in finish for p in preds_of[t])
        ]
        if not ready_tasks:
            raise ValueError("优先约束存在环，无法调度")
        tid = max(ready_tasks, key=lambda t: (priority_score.get(t, 0.0), -case.task_ids.index(t)))
        r = fixed_map[tid]
        ready = max([finish[p] for p in preds_of[tid]], default=0.0)
        zone = case.task(tid).zone
        z_ready = zone_free.get(zone, 0.0) if respect_zones else 0.0
        st = max(ready, res_free[r], z_ready)
        en = st + case.duration(tid, r)
        res_free[r] = en
        if respect_zones and zone in zone_free:
            zone_free[zone] = en
        finish[tid] = en
        t = case.task(tid)
        assignments.append({
            "task": tid, "name": t.name, "resource": r,
            "start": st, "end": en, "ergo": t.ergonomic_load,
        })

    assignments.sort(key=lambda a: a["start"])
    return assignments, max(finish.values()) if finish else 0.0


def line_balance(case: Case, respect_zones: bool = True) -> dict:
    """文献基线 1：线平衡式分配（ALBP / RPW 静态负载均衡 + 拓扑排程）。

    思路（对应传统人机装配线平衡文献）：
    1. 计算每道工序的 RPW 位置权重；
    2. 按拓扑可行且 RPW 降序，将每道工序静态分配给“分配后累计工时最小”的可行资源
       （仅关注各主体静态总负荷均衡，忽略工序间优先等待与共享区动态阻塞）；
    3. 固定该分配，按 RPW 优先执行满足优先关系与共享区互斥的列表排程。
    """
    t0 = time.perf_counter()
    pw = _positional_weights(case)
    preds_of = {tid: [a for a, b in case.precedence if b == tid] for tid in case.task_ids}

    # 阶段 1：RPW 拓扑序 + 静态最小峰值负荷分配
    assigned: set[str] = set()
    fixed_map: dict[str, str] = {}
    static_load = {r: 0.0 for r in case.resource_ids}

    while len(assigned) < len(case.task_ids):
        ready = [
            t for t in case.task_ids
            if t not in assigned and all(p in assigned for p in preds_of[t])
        ]
        if not ready:
            raise ValueError("优先约束存在环，无法执行线平衡分配")
        tid = max(ready, key=lambda t: (pw[t], -case.task_ids.index(t)))
        # 选使“分配后累计静态工时”最小的可行资源；平局时选该工序耗时更短者
        r_best = min(
            case.feasible(tid),
            key=lambda r: (static_load[r] + case.duration(tid, r), case.duration(tid, r)),
        )
        fixed_map[tid] = r_best
        static_load[r_best] += case.duration(tid, r_best)
        assigned.add(tid)

    # 阶段 2：固定分配下的 RPW 列表排程
    assignments, mk = _schedule_fixed(case, fixed_map, pw, respect_zones=respect_zones)
    elapsed = round(time.perf_counter() - t0, 4)
    ergo = sum(a["ergo"] for a in assignments if case.is_human(a["resource"]))
    return {
        "case_id": case.case_id,
        "solver": "line-balance",
        "status": "HEURISTIC",
        "assignments": assignments,
        "makespan": mk,
        "ergonomic": ergo,
        "objective_value": mk,
        "solve_time": elapsed,
    }


def decoupled(case: Case, alloc_mode: str = "fastest",
              time_limit: float = 30.0, workers: int = 4) -> dict:
    """文献基线 2：两阶段分离式求解（先独立任务分配，后 CP-SAT 精确排序调度）。

    思路（对应“先分配、后排序”的解耦规划框架，直接消融验证“联合优化”的必要性）：
    - 阶段 1（独立任务分配，不考虑优先链等待与共享区耦合）：
        * alloc_mode="fastest"（默认）：按能力/单工序最短工时为每道工序独立选最优执行者
          （工时相同时优先选机器人以降低人工人因负荷）；
        * alloc_mode="balanced"：按 RPW 静态最小峰值负荷完成分配。
    - 阶段 2（固定分配精确排序）：
        将阶段 1 得到的分配方案固定，调用 CP-SAT 在完整优先关系、资源互斥与共享区互斥
        约束下精确求最小工期排序。即使排序阶段已达全局最优，因分配与排序解耦仍可能劣于联合优化。
    """
    t0 = time.perf_counter()
    fixed_map: dict[str, str] = {}

    if alloc_mode == "fastest":
        for tid in case.task_ids:
            # 选单工序耗时最短的可行资源；耗时相同优先选非人工资源（减轻人因）
            r_best = min(
                case.feasible(tid),
                key=lambda r: (round(case.duration(tid, r), 6), 1 if case.is_human(r) else 0),
            )
            fixed_map[tid] = r_best
    elif alloc_mode == "balanced":
        pw = _positional_weights(case)
        preds_of = {tid: [a for a, b in case.precedence if b == tid] for tid in case.task_ids}
        assigned: set[str] = set()
        static_load = {r: 0.0 for r in case.resource_ids}
        while len(assigned) < len(case.task_ids):
            ready = [
                t for t in case.task_ids
                if t not in assigned and all(p in assigned for p in preds_of[t])
            ]
            tid = max(ready, key=lambda t: (pw[t], -case.task_ids.index(t)))
            r_best = min(
                case.feasible(tid),
                key=lambda r: (static_load[r] + case.duration(tid, r), case.duration(tid, r)),
            )
            fixed_map[tid] = r_best
            static_load[r_best] += case.duration(tid, r_best)
            assigned.add(tid)
    else:
        raise ValueError(f"未知的 alloc_mode: {alloc_mode}")

    stage1_time = time.perf_counter() - t0
    res = model_cpsat.solve(
        case,
        time_limit=time_limit,
        workers=workers,
        fixed_assignment=fixed_map,
    )
    res["solver"] = f"decoupled-{alloc_mode}"
    res["solve_time"] = round(stage1_time + (res.get("solve_time") or 0.0), 3)
    return res
