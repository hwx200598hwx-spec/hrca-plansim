# -*- coding: utf-8 -*-
"""元启发式求解器：单目标遗传算法 (GA) 与“以人为本”双目标 NSGA-II。

对应项目技术主线第三段“任务分配与顺序联合优化（CP-SAT 精确 + 元启发式）”：
- 染色体编码：双段联合编码 = [可行资源分配向量 res_vec] + [优先权随机键向量 key_vec]
  * res_vec 仅在 case.feasible(tid) 内取值，天然 100% 满足能力掩码；
  * key_vec 通过左移串行调度生成机制（Active Left-Shift Serial SGS）解码，
    严格满足优先关系、单资源互斥、共享工作区互斥与机器人共享区降速。
- solve_ga(): 面向中大规模算例的单目标工期优化（可选人因负荷上限 ergo_cap 约束处理）。
- solve_nsga2(): 面向“以人为本”的（总工期 Cmax, 人工人因负荷 Ergo）双目标联合进化，
  一次运行输出完整非支配帕累托前沿及折中拐点方案（Knee Point）。
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

from schema import Case
import baseline


@dataclass
class _Individual:
    res_vec: list[str]
    key_vec: list[float]
    makespan: float = float("inf")
    ergonomic: int = 0
    penalty: float = 0.0        # 用于单目标 ergo_cap 约束违反惩罚
    rank: int = 0               # NSGA-II 非支配层级（0 为帕累托第一前沿）
    crowding: float = 0.0       # NSGA-II 拥挤度距离


def _decode(
    case: Case,
    res_vec: list[str],
    key_vec: list[float],
    respect_zones: bool = True,
    build_assignments: bool = False,
) -> tuple[float, int, list[dict]]:
    """左移串行调度生成机制（Active Left-Shift Serial SGS）解码器。

    返回 (makespan, human_ergonomic, assignments)。
    进化迭代期间设 build_assignments=False 可省去字典构造开销，收敛后再构造完整排班表。
    """
    n = len(case.tasks)
    tids = case.task_ids
    idx_of = {tid: i for i, tid in enumerate(tids)}
    preds_of = {tid: [a for a, b in case.precedence if b == tid] for tid in tids}

    res_ivs: dict[str, list[tuple[float, float]]] = {r: [] for r in case.resource_ids}
    zone_ivs: dict[str, list[tuple[float, float]]] = {
        z: [] for z in case.zones if case.is_shared(z)
    }

    finish: dict[str, float] = {}
    start_of: dict[str, float] = {}
    ergo_total = 0

    while len(finish) < n:
        # 挑所有前驱均已完工的就绪工序，按优先键 key_vec 降序决出下一个调度工序
        best_i = -1
        best_score = (-float("inf"), 0)
        for i, tid in enumerate(tids):
            if tid in finish:
                continue
            if all(p in finish for p in preds_of[tid]):
                sc = (key_vec[i], -i)
                if sc > best_score:
                    best_score = sc
                    best_i = i

        if best_i < 0:
            raise ValueError("优先约束存在环，无法解码染色体")

        tid = tids[best_i]
        r = res_vec[best_i]
        d = case.duration(tid, r)
        t_obj = case.task(tid)
        zone = t_obj.zone
        use_zone = respect_zones and (zone in zone_ivs)

        # 最早可开工时刻下界（前驱完工）
        s = max((finish[p] for p in preds_of[tid]), default=0.0)

        # 左移插空：寻找同时满足资源空闲与共享区空闲的最早区间 [s, s + d]
        r_list = res_ivs[r]
        z_list = zone_ivs[zone] if use_zone else []
        while True:
            moved = False
            for a, b in r_list:
                if s + d > a + 1e-9 and s < b - 1e-9:
                    s = b
                    moved = True
                    break
            if not moved and use_zone:
                for a, b in z_list:
                    if s + d > a + 1e-9 and s < b - 1e-9:
                        s = b
                        moved = True
                        break
            if not moved:
                break

        en = s + d
        r_list.append((s, en))
        r_list.sort(key=lambda iv: iv[0])
        if use_zone:
            z_list.append((s, en))
            z_list.sort(key=lambda iv: iv[0])

        start_of[tid] = s
        finish[tid] = en
        if case.is_human(r):
            ergo_total += t_obj.ergonomic_load

    mk = max(finish.values()) if finish else 0.0
    if not build_assignments:
        return mk, ergo_total, []

    assignments: list[dict] = []
    for i, tid in enumerate(tids):
        t_obj = case.task(tid)
        assignments.append({
            "task": tid,
            "name": t_obj.name,
            "resource": res_vec[idx_of[tid]],
            "start": round(start_of[tid], 4),
            "end": round(finish[tid], 4),
            "ergo": t_obj.ergonomic_load,
        })
    assignments.sort(key=lambda a: (a["start"], a["end"], a["task"]))
    return mk, ergo_total, assignments


def _plan_from_ind(case: Case, ind: _Individual, solver_name: str,
                   elapsed: float, respect_zones: bool = True) -> dict:
    mk, ergo, assignments = _decode(
        case, ind.res_vec, ind.key_vec, respect_zones=respect_zones, build_assignments=True
    )
    return {
        "case_id": case.case_id,
        "solver": solver_name,
        "status": "METAHEURISTIC",
        "assignments": assignments,
        "makespan": round(mk, 4),
        "ergonomic": ergo,
        "objective_value": round(mk, 4),
        "solve_time": round(elapsed, 3),
    }


def _build_seed_individuals(case: Case, rng: random.Random) -> list[tuple[list[str], list[float]]]:
    """构造高质量暖启动种子：覆盖贪心安全、RPW 线平衡、单工序最快、极致护人（最低人因）四个锚点。"""
    tids = case.task_ids
    n = len(tids)
    feas = [case.feasible(tid) for tid in tids]
    seeds: list[tuple[list[str], list[float]]] = []

    # 种子 1：从安全贪心解反推资源与开工顺序优先键
    g_plan = baseline.greedy(case, respect_zones=True)
    g_res_map = {a["task"]: a["resource"] for a in g_plan["assignments"]}
    # 按开工时刻越早优先键越大
    ordered = [a["task"] for a in sorted(g_plan["assignments"], key=lambda x: (x["start"], x["end"]))]
    rank_of = {tid: idx for idx, tid in enumerate(ordered)}
    seeds.append((
        [g_res_map[tid] for tid in tids],
        [1.0 - rank_of[tid] / max(n, 1) for tid in tids],
    ))

    # 种子 2：从 RPW 线平衡解反推
    lb_plan = baseline.line_balance(case, respect_zones=True)
    lb_res_map = {a["task"]: a["resource"] for a in lb_plan["assignments"]}
    ordered_lb = [a["task"] for a in sorted(lb_plan["assignments"], key=lambda x: (x["start"], x["end"]))]
    rank_lb = {tid: idx for idx, tid in enumerate(ordered_lb)}
    seeds.append((
        [lb_res_map[tid] for tid in tids],
        [1.0 - rank_lb[tid] / max(n, 1) for tid in tids],
    ))

    # 种子 3：单工序最快资源 + LPT 优先键
    fast_res = [
        min(opts, key=lambda r: (case.duration(tid, r), 1 if case.is_human(r) else 0))
        for tid, opts in zip(tids, feas)
    ]
    max_d = max((min(case.duration(tid, r) for r in opts) for tid, opts in zip(tids, feas)), default=1.0)
    lpt_keys = [min(case.duration(tid, r) for r in opts) / max(max_d, 1e-6) for tid, opts in zip(tids, feas)]
    seeds.append((fast_res, lpt_keys))

    # 种子 4：极致护人（最低人工人因负荷）——凡机器人可做的全部派给最快机器人
    low_ergo_res = []
    for tid, opts in zip(tids, feas):
        robots = [r for r in opts if not case.is_human(r)]
        if robots:
            low_ergo_res.append(min(robots, key=lambda r: case.duration(tid, r)))
        else:
            low_ergo_res.append(opts[0])
    seeds.append((low_ergo_res, [rng.random() for _ in range(n)]))

    return seeds


def _crossover_and_mutate(
    p1: _Individual,
    p2: _Individual,
    feas: list[list[str]],
    rng: random.Random,
    p_mut_res: float,
    p_mut_key: float,
) -> tuple[list[str], list[float]]:
    n = len(feas)
    c_res: list[str] = []
    c_key: list[float] = []

    for i in range(n):
        # 均匀交叉资源分配
        r = p1.res_vec[i] if rng.random() < 0.5 else p2.res_vec[i]
        if len(feas[i]) > 1 and rng.random() < p_mut_res:
            others = [x for x in feas[i] if x != r]
            r = rng.choice(others)
        c_res.append(r)

        # 混合/均匀交叉优先键
        if rng.random() < 0.5:
            alpha = rng.random()
            k = alpha * p1.key_vec[i] + (1.0 - alpha) * p2.key_vec[i]
        else:
            k = p1.key_vec[i] if rng.random() < 0.5 else p2.key_vec[i]
        if rng.random() < p_mut_key:
            k = min(1.0, max(0.0, k + rng.gauss(0.0, 0.22)))
        c_key.append(k)

    # 小概率交换两个工序的优先键以跳出局部拓扑序
    if n >= 2 and rng.random() < 0.25:
        i, j = rng.sample(range(n), 2)
        c_key[i], c_key[j] = c_key[j], c_key[i]

    return c_res, c_key


def solve_ga(
    case: Case,
    pop_size: int = 56,
    generations: int = 75,
    time_limit: float = 10.0,
    seed: int = 42,
    ergo_cap: int | None = None,
    respect_zones: bool = True,
) -> dict:
    """单目标精英遗传算法（最小化总工期 makespan，可选限制人工人因上限 ergo_cap）。"""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    tids = case.task_ids
    n = len(tids)
    feas = [case.feasible(tid) for tid in tids]
    p_mut_res = min(0.35, 1.6 / max(n, 1))
    p_mut_key = min(0.35, 1.6 / max(n, 1))

    def eval_ind(res_v: list[str], key_v: list[float]) -> _Individual:
        mk, ergo, _ = _decode(case, res_v, key_v, respect_zones=respect_zones, build_assignments=False)
        pen = 0.0
        if ergo_cap is not None and ergo > ergo_cap:
            pen = (ergo - ergo_cap) * 1000.0
        return _Individual(res_vec=res_v, key_vec=key_v, makespan=mk, ergonomic=ergo, penalty=pen)

    def fit_key(ind: _Individual) -> tuple[float, float, int]:
        return (round(ind.penalty, 4), round(ind.makespan, 4), ind.ergonomic)

    pop: list[_Individual] = []
    for s_res, s_key in _build_seed_individuals(case, rng):
        pop.append(eval_ind(s_res, s_key))
    while len(pop) < pop_size:
        rv = [rng.choice(opts) for opts in feas]
        kv = [rng.random() for _ in range(n)]
        pop.append(eval_ind(rv, kv))

    pop.sort(key=fit_key)
    best = pop[0]
    elite_k = max(4, pop_size // 8)
    multi_idx = [i for i, opts in enumerate(feas) if len(opts) > 1]

    for _ in range(generations):
        if time.perf_counter() - t0 >= time_limit:
            break
        next_pop: list[_Individual] = pop[:elite_k]

        # 对当前最优个体做 2 次轻量级单点资源翻转邻域搜索（Memetic 加速）
        if multi_idx:
            for idx in rng.sample(multi_idx, k=min(2, len(multi_idx))):
                cur_r = best.res_vec[idx]
                for alt_r in feas[idx]:
                    if alt_r == cur_r:
                        continue
                    cand_res = list(best.res_vec)
                    cand_res[idx] = alt_r
                    cand = eval_ind(cand_res, list(best.key_vec))
                    if fit_key(cand) < fit_key(best):
                        best = cand
                        next_pop[0] = best

        while len(next_pop) < pop_size:
            # 二元锦标赛选择
            a1, a2 = rng.sample(pop, 2)
            p1 = a1 if fit_key(a1) <= fit_key(a2) else a2
            b1, b2 = rng.sample(pop, 2)
            p2 = b1 if fit_key(b1) <= fit_key(b2) else b2
            cr, ck = _crossover_and_mutate(p1, p2, feas, rng, p_mut_res, p_mut_key)
            child = eval_ind(cr, ck)
            if fit_key(child) < fit_key(best):
                best = child
            next_pop.append(child)

        next_pop.sort(key=fit_key)
        pop = next_pop

    elapsed = time.perf_counter() - t0
    if ergo_cap is not None and best.penalty > 0:
        return {
            "case_id": case.case_id, "solver": "ga", "status": "INFEASIBLE",
            "assignments": [], "makespan": None, "ergonomic": None,
            "objective_value": None, "solve_time": round(elapsed, 3),
        }
    return _plan_from_ind(case, best, "ga", elapsed, respect_zones=respect_zones)


# =====================================================================
# 双目标 NSGA-II（面向“以人为本”：同时最小化 总工期 Cmax 与 人工人因负荷 Ergo）
# =====================================================================

def _dominates(a: _Individual, b: _Individual) -> bool:
    fa1, fa2 = round(a.makespan, 4), a.ergonomic
    fb1, fb2 = round(b.makespan, 4), b.ergonomic
    return (fa1 <= fb1 and fa2 <= fb2) and (fa1 < fb1 or fa2 < fb2)


def _fast_non_dominated_sort(pop: list[_Individual]) -> list[list[_Individual]]:
    S: dict[int, list[int]] = {i: [] for i in range(len(pop))}
    n_dom = [0] * len(pop)
    fronts: list[list[int]] = [[]]

    for p in range(len(pop)):
        for q in range(len(pop)):
            if p == q:
                continue
            if _dominates(pop[p], pop[q]):
                S[p].append(q)
            elif _dominates(pop[q], pop[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            pop[p].rank = 0
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    pop[q].rank = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)

    return [[pop[idx] for idx in f] for f in fronts if f]


def _assign_crowding_distance(front: list[_Individual]) -> None:
    m = len(front)
    if m == 0:
        return
    for ind in front:
        ind.crowding = 0.0

    # 对相同 (makespan, ergonomic) 的重复目标点去重计拥挤度，防止单一点挤占整条前沿
    seen: dict[tuple[float, int], _Individual] = {}
    unique: list[_Individual] = []
    for ind in front:
        key = (round(ind.makespan, 4), ind.ergonomic)
        if key not in seen:
            seen[key] = ind
            unique.append(ind)
        else:
            ind.crowding = -1.0  # 重复副本排在唯一点之后

    u = len(unique)
    if u <= 2:
        for ind in unique:
            ind.crowding = float("inf")
        return

    # 目标 1：makespan
    unique.sort(key=lambda x: round(x.makespan, 4))
    unique[0].crowding = float("inf")
    unique[-1].crowding = float("inf")
    rng1 = unique[-1].makespan - unique[0].makespan
    if rng1 > 1e-9:
        for i in range(1, u - 1):
            unique[i].crowding += (unique[i + 1].makespan - unique[i - 1].makespan) / rng1

    # 目标 2：ergonomic
    unique.sort(key=lambda x: x.ergonomic)
    unique[0].crowding = float("inf")
    unique[-1].crowding = float("inf")
    rng2 = unique[-1].ergonomic - unique[0].ergonomic
    if rng2 > 0:
        for i in range(1, u - 1):
            if not math.isinf(unique[i].crowding):
                unique[i].crowding += (unique[i + 1].ergonomic - unique[i - 1].ergonomic) / rng2


def _select_knee_plan(plans: list[dict]) -> dict:
    """从帕累托前沿中选出到理想点 (min_mk, min_ergo) 归一化距离最近的“以人为本”折中拐点方案。"""
    if len(plans) <= 2:
        return plans[0]
    mks = [p["makespan"] for p in plans]
    ergs = [p["ergonomic"] for p in plans]
    mk_lo, mk_hi = min(mks), max(mks)
    eg_lo, eg_hi = min(ergs), max(ergs)
    d_mk = max(mk_hi - mk_lo, 1e-6)
    d_eg = max(eg_hi - eg_lo, 1e-6)

    best_p = plans[0]
    best_dist = float("inf")
    for p in plans:
        u1 = (p["makespan"] - mk_lo) / d_mk
        u2 = (p["ergonomic"] - eg_lo) / d_eg
        dist = math.hypot(u1, u2)
        if dist < best_dist:
            best_dist = dist
            best_p = p
    return best_p


def solve_nsga2(
    case: Case,
    pop_size: int = 64,
    generations: int = 80,
    time_limit: float = 10.0,
    seed: int = 42,
    respect_zones: bool = True,
) -> dict:
    """双目标 NSGA-II 求解器：同时最小化 (总工期 makespan, 人工人因负荷 ergonomic)。

    返回字典包含：
    - pareto_front: 按工期升序（人因严格降序）排列的非支配方案列表 [plan_dict, ...]
    - points: [(makespan, ergonomic), ...]
    - best_makespan_plan: 工期最短方案
    - knee_plan: “以人为本”折中推荐方案（Knee Point）
    - min_ergo_plan: 人工疲劳最低方案
    - solve_time: 总进化耗时（秒）
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    tids = case.task_ids
    n = len(tids)
    feas = [case.feasible(tid) for tid in tids]
    p_mut_res = min(0.38, 1.8 / max(n, 1))
    p_mut_key = min(0.38, 1.8 / max(n, 1))

    def eval_ind(res_v: list[str], key_v: list[float]) -> _Individual:
        mk, ergo, _ = _decode(case, res_v, key_v, respect_zones=respect_zones, build_assignments=False)
        return _Individual(res_vec=res_v, key_vec=key_v, makespan=mk, ergonomic=ergo)

    pop: list[_Individual] = []
    for s_res, s_key in _build_seed_individuals(case, rng):
        pop.append(eval_ind(s_res, s_key))

    # 额外注入不同“机器人分配偏好概率”的梯度初始个体，铺开整条工期—人因前沿
    while len(pop) < pop_size:
        p_robot = rng.random()
        rv = []
        for opts in feas:
            robots = [r for r in opts if not case.is_human(r)]
            humans = [r for r in opts if case.is_human(r)]
            if robots and humans:
                rv.append(rng.choice(robots) if rng.random() < p_robot else rng.choice(humans))
            else:
                rv.append(rng.choice(opts))
        kv = [rng.random() for _ in range(n)]
        pop.append(eval_ind(rv, kv))

    fronts = _fast_non_dominated_sort(pop)
    for f in fronts:
        _assign_crowding_distance(f)

    def nsga_better(a: _Individual, b: _Individual) -> bool:
        if a.rank != b.rank:
            return a.rank < b.rank
        return a.crowding > b.crowding

    for _ in range(generations):
        if time.perf_counter() - t0 >= time_limit:
            break
        offspring: list[_Individual] = []
        while len(offspring) < pop_size:
            a1, a2 = rng.sample(pop, 2)
            p1 = a1 if nsga_better(a1, a2) else a2
            b1, b2 = rng.sample(pop, 2)
            p2 = b1 if nsga_better(b1, b2) else b2
            cr, ck = _crossover_and_mutate(p1, p2, feas, rng, p_mut_res, p_mut_key)
            offspring.append(eval_ind(cr, ck))

        combined = pop + offspring
        fronts = _fast_non_dominated_sort(combined)
        new_pop: list[_Individual] = []
        for f in fronts:
            _assign_crowding_distance(f)
            if len(new_pop) + len(f) <= pop_size:
                new_pop.extend(f)
            else:
                f.sort(key=lambda x: x.crowding, reverse=True)
                new_pop.extend(f[: pop_size - len(new_pop)])
                break
        pop = new_pop

    elapsed = time.perf_counter() - t0
    final_fronts = _fast_non_dominated_sort(pop)
    f0 = final_fronts[0]

    # 按 (makespan, ergonomic) 去重并严格过滤出非支配前沿点
    unique_map: dict[tuple[float, int], _Individual] = {}
    for ind in f0:
        key = (round(ind.makespan, 2), ind.ergonomic)
        if key not in unique_map or ind.makespan < unique_map[key].makespan:
            unique_map[key] = ind

    sorted_inds = sorted(unique_map.values(), key=lambda x: (round(x.makespan, 2), x.ergonomic))
    pareto_plans: list[dict] = []
    min_ergo_seen = float("inf")
    for ind in sorted_inds:
        if ind.ergonomic < min_ergo_seen:
            pareto_plans.append(_plan_from_ind(case, ind, "nsga2", elapsed, respect_zones=respect_zones))
            min_ergo_seen = ind.ergonomic

    points = [(round(p["makespan"], 2), int(p["ergonomic"])) for p in pareto_plans]
    knee = _select_knee_plan(pareto_plans)
    return {
        "case_id": case.case_id,
        "solver": "nsga2",
        "status": "METAHEURISTIC",
        "pareto_front": pareto_plans,
        "points": points,
        "best_makespan_plan": pareto_plans[0],
        "knee_plan": knee,
        "min_ergo_plan": pareto_plans[-1],
        "solve_time": round(elapsed, 3),
    }
