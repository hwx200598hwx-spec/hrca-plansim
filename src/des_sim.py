# -*- coding: utf-8 -*-
"""SimPy 离散事件仿真内核（对应文档 02 第 4.1 节与文档 03 E5）。

核心职责：
1. 读取 Case 与调度方案 plan（CP-SAT / 贪心 / 随机等），在 SimPy 事件循环中真实回放装配过程；
2. 物理执行四类约束：优先关系、单资源容量互斥、共享工作区安全锁互斥、共享区机器人降速；
3. 记录完整离散事件流（events.csv）与逐工序等待分解（等资源 / 等共享区 / 换工具与换区）；
4. 与规划器 makespan 自动对账：默认确定性模式下以 δ = |C_sim - C_plan| / C_plan < 1% 为硬校验；
5. 支持可选的工时随机扰动（duration_cv）与换工具/换区隐性开销，用于 E5 仿真闭环与鲁棒性分析。
"""
from __future__ import annotations

import csv
import math
import random
import statistics as st
from pathlib import Path

import simpy

from schema import Case


def _sample_duration(base_dur: float, cv: float, rng: random.Random) -> float:
    """按变异系数 cv 采样实际工序耗时（对数正态，均值严格等于 base_dur）。"""
    if cv <= 0.0 or base_dur <= 0.0:
        return base_dur
    # 对数正态参数：若 X ~ LogNormal(mu, sigma)，E[X] = base_dur 且 std/mean = cv
    sigma2 = math.log(1.0 + cv * cv)
    sigma = math.sqrt(sigma2)
    mu = math.log(base_dur) - 0.5 * sigma2
    val = rng.lognormvariate(mu, sigma)
    # 限幅在 [0.5*base, 2.0*base]，避免极端离群样本失真
    return max(base_dur * 0.5, min(base_dur * 2.0, val))


def _build_plan_order_preds(
    case: Case,
    assignments: list[dict],
    respect_zones: bool,
) -> tuple[dict[str, str | None], dict[str, str | None]]:
    """从计划方案中提取同资源/同共享区的串行前驱关系（仅对计划中不重叠的相邻工序连边）。"""
    key_of = {
        a["task"]: (float(a["start"]), float(a["end"]), str(a["task"]))
        for a in assignments
    }

    # 1) 同资源计划顺序
    by_res: dict[str, list[dict]] = {}
    for a in assignments:
        by_res.setdefault(a["resource"], []).append(a)
    prev_on_res: dict[str, str | None] = {a["task"]: None for a in assignments}
    for rows in by_res.values():
        rows.sort(key=lambda a: key_of[a["task"]])
        for prev, cur in zip(rows, rows[1:]):
            if float(prev["end"]) <= float(cur["start"]) + 1e-9 and key_of[prev["task"]] < key_of[cur["task"]]:
                prev_on_res[cur["task"]] = prev["task"]

    # 2) 同共享工作区计划顺序（若原方案违规重叠，则不强加硬边，交由 SimPy 共享区安全锁动态仲裁）
    prev_on_zone: dict[str, str | None] = {a["task"]: None for a in assignments}
    if respect_zones:
        by_zone: dict[str, list[dict]] = {}
        for a in assignments:
            z = case.task(a["task"]).zone
            if case.is_shared(z):
                by_zone.setdefault(z, []).append(a)
        for rows in by_zone.values():
            rows.sort(key=lambda a: key_of[a["task"]])
            for i, cur in enumerate(rows):
                # 找最近的、在计划中严格先于 cur 结束的同区工序
                for j in range(i - 1, -1, -1):
                    prev = rows[j]
                    if float(prev["end"]) <= float(cur["start"]) + 1e-9 and key_of[prev["task"]] < key_of[cur["task"]]:
                        prev_on_zone[cur["task"]] = prev["task"]
                        break

    return prev_on_res, prev_on_zone


def _check_physics(case: Case, sim_assignments: list[dict], respect_zones: bool) -> dict:
    """独立复核仿真轨迹是否满足全部物理约束（优先关系、单资源互斥、共享区互斥）。"""
    by_tid = {a["task"]: a for a in sim_assignments}
    eps = 1e-7

    # 1) 优先关系
    prec_viol = 0
    for a, b in case.precedence:
        if by_tid[a]["end"] > by_tid[b]["start"] + eps:
            prec_viol += 1

    # 2) 同资源重叠
    res_viol = 0
    by_res: dict[str, list[dict]] = {}
    for a in sim_assignments:
        by_res.setdefault(a["resource"], []).append(a)
    for rows in by_res.values():
        rows.sort(key=lambda x: (x["start"], x["end"]))
        for u, v in zip(rows, rows[1:]):
            if u["end"] > v["start"] + eps:
                res_viol += 1

    # 3) 共享工作区重叠
    zone_viol = 0
    for i in range(len(sim_assignments)):
        for j in range(i + 1, len(sim_assignments)):
            u, v = sim_assignments[i], sim_assignments[j]
            zu = case.task(u["task"]).zone
            zv = case.task(v["task"]).zone
            if zu != zv or not case.is_shared(zu):
                continue
            if min(u["end"], v["end"]) - max(u["start"], v["start"]) > eps:
                zone_viol += 1

    ok = (prec_viol == 0) and (res_viol == 0) and (zone_viol == 0 if respect_zones else True)
    return {
        "physics_ok": ok,
        "precedence_violations": prec_viol,
        "resource_overlaps": res_viol,
        "zone_violations": zone_viol,
    }


def simulate(
    case: Case,
    plan: dict,
    *,
    seed: int = 0,
    respect_zones: bool = True,
    follow_plan_order: bool = True,
    duration_cv: float = 0.0,
    tool_change_time: float = 0.0,
    zone_transfer_time: float = 0.0,
    quantize_scale: int | None = None,
) -> dict:
    """使用 SimPy 离散事件引擎执行调度方案，返回完整仿真结果与对账信息。

    参数：
        case: 装配案例对象
        plan: 规划器输出的方案字典（需含 assignments、makespan）
        seed: 随机种子（用于 duration_cv > 0 时的工时扰动复现）
        respect_zones: 是否启用物理共享区互斥锁（默认 True）
        follow_plan_order: 是否按原计划的资源/共享区顺序排队（默认 True）
        duration_cv: 工序实际耗时随机波动变异系数（0.0 = 确定性对账模式）
        tool_change_time: 同一资源切换不同工具时的换刀/换夹具时间（min）
        zone_transfer_time: 同一资源切换不同工作区时的移动/搬运时间（min）
        quantize_scale: 可选时间刻度（如 10 表示与 CP-SAT 的 1/10 min 取整同步，用于诊断刻度误差）
    """
    plan_assignments = plan.get("assignments") or []
    if not plan_assignments:
        return {
            "case_id": case.case_id,
            "solver": f"simpy({plan.get('solver', 'unknown')})",
            "status": "NO_PLAN",
            "assignments": [],
            "events": [],
            "makespan": None,
            "plan_makespan": plan.get("makespan"),
            "delta_abs": None,
            "delta_pct": None,
            "reconciled": False,
        }

    plan_by_tid = {a["task"]: a for a in plan_assignments}
    missing = [tid for tid in case.task_ids if tid not in plan_by_tid]
    if missing:
        raise ValueError(f"调度方案缺少工序：{missing}")

    rng = random.Random(seed)
    env = simpy.Environment()

    # 资源与共享区安全锁（严格遵循"先资源、后共享区"两级锁序，杜绝死锁）
    res_locks = {r: simpy.PriorityResource(env, capacity=1) for r in case.resource_ids}
    zone_locks = {
        z: simpy.PriorityResource(env, capacity=1)
        for z in case.zones
        if case.is_shared(z)
    }

    preds_of = {tid: [a for a, b in case.precedence if b == tid] for tid in case.task_ids}
    if follow_plan_order:
        prev_on_res, prev_on_zone = _build_plan_order_preds(case, plan_assignments, respect_zones)
    else:
        prev_on_res = {tid: None for tid in case.task_ids}
        prev_on_zone = {tid: None for tid in case.task_ids}

    done_ev = {tid: env.event() for tid in case.task_ids}
    last_state = {r: {"tool": None, "zone": None} for r in case.resource_ids}

    events: list[dict] = []
    sim_rows: list[dict] = []
    event_seq = 0

    # 共享区占用统计
    zone_busy: dict[str, float] = {z: 0.0 for z in zone_locks}
    zone_wait_sum: dict[str, float] = {z: 0.0 for z in zone_locks}
    zone_active: dict[str, int] = {z: 0 for z in zone_locks}
    zone_max_active: dict[str, int] = {z: 0 for z in zone_locks}

    # 资源占用统计
    res_busy: dict[str, float] = {r: 0.0 for r in case.resource_ids}
    res_setup: dict[str, float] = {r: 0.0 for r in case.resource_ids}
    res_count: dict[str, int] = {r: 0 for r in case.resource_ids}

    def log_event(event_type: str, tid: str, rid: str, dur: float = 0.0, detail: str = "") -> None:
        nonlocal event_seq
        event_seq += 1
        t_obj = case.task(tid)
        pa = plan_by_tid[tid]
        events.append({
            "event_id": event_seq,
            "time": round(env.now, 6),
            "event_type": event_type,
            "task_id": tid,
            "task_name": t_obj.name,
            "resource_id": rid,
            "zone_id": t_obj.zone,
            "is_shared_zone": case.is_shared(t_obj.zone),
            "tool": t_obj.tool,
            "planned_start": round(float(pa["start"]), 4),
            "planned_end": round(float(pa["end"]), 4),
            "duration": round(dur, 6),
            "detail": detail,
        })

    # 预先按确定顺序采样每道工序耗时，保证相同 seed 下结果完全可复现
    sampled_dur: dict[str, float] = {}
    for tid in case.task_ids:
        rid = plan_by_tid[tid]["resource"]
        base_d = case.duration(tid, rid)
        if quantize_scale is not None:
            base_d = round(base_d * quantize_scale) / quantize_scale
        sampled_dur[tid] = _sample_duration(base_d, duration_cv, rng)

    def task_process(tid: str):
        pa = plan_by_tid[tid]
        t_obj = case.task(tid)
        rid = pa["resource"]
        zone = t_obj.zone
        is_shared = respect_zones and (zone in zone_locks)
        priority = (float(pa["start"]), float(pa["end"]), tid)

        # 1) 等待全部工艺前驱完工
        preds = preds_of[tid]
        if preds:
            yield simpy.AllOf(env, [done_ev[p] for p in preds])
        ready_time = env.now
        log_event("TASK_READY", tid, rid, detail=f"前驱完成({','.join(preds) if preds else '无'})")

        # 2) 按计划顺序等待同资源前序任务，再请求资源锁
        pr = prev_on_res[tid]
        if pr is not None and not done_ev[pr].triggered:
            yield done_ev[pr]
        with res_locks[rid].request(priority=priority) as res_req:
            yield res_req
            got_res_time = env.now
            wait_res = got_res_time - ready_time
            log_event("RES_ACQUIRED", tid, rid, detail=f"等资源 {wait_res:.4f} min")

            # 3) 可选：换工具 / 换工作区准备时间
            setup_d = 0.0
            setup_reasons: list[str] = []
            prev_tool = last_state[rid]["tool"]
            prev_zone = last_state[rid]["zone"]
            if tool_change_time > 0.0 and prev_tool is not None and t_obj.tool and t_obj.tool != prev_tool:
                setup_d += tool_change_time
                setup_reasons.append(f"换工具:{prev_tool}->{t_obj.tool}")
            if zone_transfer_time > 0.0 and prev_zone is not None and zone and zone != prev_zone:
                setup_d += zone_transfer_time
                setup_reasons.append(f"换区:{prev_zone}->{zone}")

            if setup_d > 0.0:
                log_event("SETUP_START", tid, rid, dur=setup_d, detail="; ".join(setup_reasons))
                yield env.timeout(setup_d)
                res_setup[rid] += setup_d
                log_event("SETUP_END", tid, rid, dur=setup_d, detail="; ".join(setup_reasons))

            after_setup_time = env.now
            dur = sampled_dur[tid]

            # 4) 若为共享工作区，则等待同区前序任务并获取安全锁
            if is_shared:
                pz = prev_on_zone[tid]
                if pz is not None and not done_ev[pz].triggered:
                    yield done_ev[pz]
                with zone_locks[zone].request(priority=priority) as zone_req:
                    yield zone_req
                    start_time = env.now
                    wait_zone = start_time - after_setup_time
                    zone_wait_sum[zone] += wait_zone
                    zone_active[zone] += 1
                    zone_max_active[zone] = max(zone_max_active[zone], zone_active[zone])
                    log_event("ZONE_ACQUIRED", tid, rid, detail=f"等共享区 {wait_zone:.4f} min")

                    log_event("TASK_START", tid, rid, dur=dur, detail=f"共享区作业({zone})")
                    yield env.timeout(dur)
                    end_time = env.now
                    zone_busy[zone] += dur
                    zone_active[zone] -= 1
                    log_event("TASK_END", tid, rid, dur=dur, detail=f"释放资源{rid}与共享区{zone}")
            else:
                start_time = env.now
                wait_zone = 0.0
                log_event("TASK_START", tid, rid, dur=dur, detail=f"独立区作业({zone})")
                yield env.timeout(dur)
                end_time = env.now
                log_event("TASK_END", tid, rid, dur=dur, detail=f"释放资源{rid}")

            res_busy[rid] += dur
            res_count[rid] += 1
            last_state[rid]["tool"] = t_obj.tool or prev_tool
            last_state[rid]["zone"] = zone or prev_zone

        sim_rows.append({
            "task": tid,
            "name": t_obj.name,
            "resource": rid,
            "zone": zone,
            "tool": t_obj.tool,
            "ready": round(ready_time, 6),
            "start": round(start_time, 6),
            "end": round(end_time, 6),
            "duration": round(dur, 6),
            "setup": round(setup_d, 6),
            "wait_res": round(wait_res, 6),
            "wait_zone": round(wait_zone, 6),
            "wait_total": round(wait_res + wait_zone, 6),
            "planned_start": round(float(pa["start"]), 4),
            "planned_end": round(float(pa["end"]), 4),
            "start_diff": round(start_time - float(pa["start"]), 6),
            "end_diff": round(end_time - float(pa["end"]), 6),
            "ergo": t_obj.ergonomic_load,
        })
        done_ev[tid].succeed()

    # 按计划开始时间启动各工序协程
    for a in sorted(plan_assignments, key=lambda x: (float(x["start"]), float(x["end"]), x["task"])):
        env.process(task_process(a["task"]))

    env.run()

    sim_rows.sort(key=lambda x: (x["start"], x["end"], x["task"]))
    sim_makespan = max((r["end"] for r in sim_rows), default=0.0)
    plan_makespan = float(plan["makespan"])
    delta_abs = abs(sim_makespan - plan_makespan)
    delta_pct = (delta_abs / plan_makespan * 100.0) if plan_makespan > 0 else 0.0
    physics = _check_physics(case, sim_rows, respect_zones)

    ergo = sum(r["ergo"] for r in sim_rows if case.is_human(r["resource"]))
    resource_stats = {}
    for r in case.resource_ids:
        busy = res_busy[r]
        setup = res_setup[r]
        idle = max(0.0, sim_makespan - busy - setup)
        resource_stats[r] = {
            "busy": round(busy, 4),
            "setup": round(setup, 4),
            "idle": round(idle, 4),
            "util": round(busy / sim_makespan, 4) if sim_makespan > 0 else 0.0,
            "tasks": res_count[r],
        }

    zone_stats = {}
    for z in zone_locks:
        zone_stats[z] = {
            "busy": round(zone_busy[z], 4),
            "util": round(zone_busy[z] / sim_makespan, 4) if sim_makespan > 0 else 0.0,
            "wait_total": round(zone_wait_sum[z], 4),
            "max_concurrent": zone_max_active[z],
        }

    reconciled = (delta_pct < 1.0) and physics["physics_ok"]
    return {
        "case_id": case.case_id,
        "solver": f"simpy({plan.get('solver', 'unknown')})",
        "source_solver": plan.get("solver", "unknown"),
        "status": "RECONCILED" if reconciled else "DEVIATED",
        "assignments": sim_rows,
        "events": events,
        "makespan": round(sim_makespan, 4),
        "plan_makespan": round(plan_makespan, 4),
        "delta_abs": round(delta_abs, 4),
        "delta_pct": round(delta_pct, 4),
        "reconciled": reconciled,
        "max_task_end_diff": round(max(abs(r["end_diff"]) for r in sim_rows), 4),
        "task_wait_res_total": round(sum(r["wait_res"] for r in sim_rows), 4),
        "task_wait_zone_total": round(sum(r["wait_zone"] for r in sim_rows), 4),
        "task_wait_total": round(sum(r["wait_total"] for r in sim_rows), 4),
        "setup_total": round(sum(r["setup"] for r in sim_rows), 4),
        "ergonomic": ergo,
        "objective_value": round(sim_makespan, 4),
        "solve_time": 0.0,
        "resource_stats": resource_stats,
        "zone_stats": zone_stats,
        "physics": physics,
        "config": {
            "seed": seed,
            "respect_zones": respect_zones,
            "follow_plan_order": follow_plan_order,
            "duration_cv": duration_cv,
            "tool_change_time": tool_change_time,
            "zone_transfer_time": zone_transfer_time,
            "quantize_scale": quantize_scale,
        },
    }


def simulate_monte_carlo(
    case: Case,
    plan: dict,
    *,
    n_runs: int = 50,
    duration_cv: float = 0.10,
    tool_change_time: float = 0.0,
    zone_transfer_time: float = 0.0,
    seed: int = 42,
    respect_zones: bool = True,
    follow_plan_order: bool = True,
) -> dict:
    """蒙特卡洛扰动仿真：评估方案在工时波动与换装开销下的鲁棒性。"""
    makespans: list[float] = []
    deltas: list[float] = []
    waits: list[float] = []
    zone_waits: list[float] = []
    all_ok = True

    for i in range(n_runs):
        res = simulate(
            case,
            plan,
            seed=seed + i,
            respect_zones=respect_zones,
            follow_plan_order=follow_plan_order,
            duration_cv=duration_cv,
            tool_change_time=tool_change_time,
            zone_transfer_time=zone_transfer_time,
        )
        makespans.append(res["makespan"])
        deltas.append(res["delta_pct"])
        waits.append(res["task_wait_total"])
        zone_waits.append(res["task_wait_zone_total"])
        all_ok = all_ok and res["physics"]["physics_ok"]

    makespans_sorted = sorted(makespans)
    p95_idx = min(len(makespans_sorted) - 1, int(math.ceil(0.95 * len(makespans_sorted))) - 1)
    plan_mk = float(plan["makespan"])
    on_time_5pct = sum(1 for x in makespans if x <= plan_mk * 1.05) / len(makespans) * 100.0

    return {
        "case_id": case.case_id,
        "source_solver": plan.get("solver", "unknown"),
        "n_runs": n_runs,
        "duration_cv": duration_cv,
        "tool_change_time": tool_change_time,
        "zone_transfer_time": zone_transfer_time,
        "plan_makespan": round(plan_mk, 4),
        "mean_makespan": round(st.mean(makespans), 4),
        "std_makespan": round(st.stdev(makespans), 4) if len(makespans) > 1 else 0.0,
        "min_makespan": round(makespans_sorted[0], 4),
        "p95_makespan": round(makespans_sorted[p95_idx], 4),
        "max_makespan": round(makespans_sorted[-1], 4),
        "mean_delta_pct": round(st.mean(deltas), 2),
        "mean_wait_total": round(st.mean(waits), 4),
        "mean_zone_wait": round(st.mean(zone_waits), 4),
        "on_time_within_5pct": round(on_time_5pct, 1),
        "all_physics_ok": all_ok,
        "samples": makespans,
    }


def export_events_csv(sim_result: dict, path: str | Path) -> Path:
    """导出离散事件日志 events.csv（UTF-8-SIG 编码，Windows Excel 可直接打开不乱码）。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    events = sim_result.get("events", [])
    fieldnames = [
        "event_id", "time", "event_type", "task_id", "task_name",
        "resource_id", "zone_id", "is_shared_zone", "tool",
        "planned_start", "planned_end", "duration", "detail",
    ]
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(events)
    return out


def export_tasks_csv(sim_result: dict, path: str | Path) -> Path:
    """导出逐工序对账与等待分解表 sim_tasks.csv。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = sim_result.get("assignments", [])
    fieldnames = [
        "task", "name", "resource", "zone", "tool",
        "ready", "start", "end", "duration", "setup",
        "wait_res", "wait_zone", "wait_total",
        "planned_start", "planned_end", "start_diff", "end_diff", "ergo",
    ]
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return out
