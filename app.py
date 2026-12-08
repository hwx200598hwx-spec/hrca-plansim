# -*- coding: utf-8 -*-
"""HRCA-PlanSim 可视化交互网页系统（Streamlit Web 平台 V1.0）。

功能模块（完全离线运行，适配现场断网答辩演示与软件著作权登记截图）：
1. 2D 虚拟工位动态过程回放（60fps 交互播放器 + 共享区安全锁实时状态 + PPT 用 GIF 导出）
2. 智能任务规划与 7 种方案同台对比（CP-SAT 精确 / GA 元启发式 / 分离式 / 线平衡 / 贪心 / 随机）
3. “以人为本”双目标帕累托决策菜单（CP-SAT ε-约束 + NSGA-II 一次进化 + 人机分工边界识别）
4. SimPy 离散事件仿真对账、隐性换装开销与蒙特卡洛扰动分析（含完整事件流 CSV 下载）
5. 产品 BOM 零件树、算例防呆体检与分层装配优先约束图（DAG）

启动方式：
    cd 02_代码
    streamlit run app.py
"""
from __future__ import annotations

import copy
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

from schema import Case, load_case          # noqa: E402
import task_graph                           # noqa: E402
import model_cpsat                          # noqa: E402
import heur_ga                              # noqa: E402
import baseline                             # noqa: E402
import des_sim                              # noqa: E402
import metrics                              # noqa: E402
import gantt                                # noqa: E402
import station_anim                         # noqa: E402
from src import validate as case_validator  # noqa: E402


st.set_page_config(
    page_title="HRCA-PlanSim 人机协作装配智能规划与仿真平台",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 1.5rem; }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
        color: white; padding: 16px 22px; border-radius: 12px; margin-bottom: 14px;
    }
    .hero-banner h2 { margin: 0 0 4px 0; font-size: 21px; color: #FFFFFF; }
    .hero-banner p { margin: 0; font-size: 13px; color: #CBD5E1; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _discover_cases() -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    presets = [
        ("GB_single_stage.json", "单级圆柱齿轮减速器（18 工序 · 主线案例）"),
        ("GB_two_stage.json", "展开式二级圆柱齿轮减速器（28 工序 · 复杂案例）"),
        ("C1_motor_endcap.json", "电机端盖组件（5 工序 · 快速演示）"),
    ]
    for fname, label in presets:
        p = ROOT / "cases" / fname
        if p.exists():
            mapping[label] = p
    gen_dir = ROOT / "cases" / "generated"
    if gen_dir.exists():
        for gp in sorted(gen_dir.glob("*.json")):
            mapping[f"规模测试算例 · {gp.stem}"] = gp
    return mapping


def _apply_zone_speed(base_case: Case, alpha: float) -> Case:
    z_copy = copy.deepcopy(base_case.zones)
    for z in z_copy.values():
        if z.get("shared"):
            z["robot_speed_factor"] = alpha
    return Case(
        case_id=base_case.case_id,
        name=base_case.name,
        resources=copy.deepcopy(base_case.resources),
        zones=z_copy,
        tasks=copy.deepcopy(base_case.tasks),
        precedence=list(base_case.precedence),
        source=base_case.source,
        unit=base_case.unit,
        components=copy.deepcopy(base_case.components),
    )


def _dicts_to_csv_bytes(rows: list[dict]) -> bytes:
    if not rows:
        return b""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


# ========================= 侧边栏控制面板 =========================
with st.sidebar:
    st.markdown("### ⚙️ 规划与仿真控制台")
    case_map = _discover_cases()
    selected_label = st.selectbox("1. 选择装配产品案例", list(case_map.keys()), index=0)
    uploaded = st.file_uploader("或上传自定义案例 (.json)", type=["json"])

    if uploaded is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".json", mode="wb") as tf:
            tf.write(uploaded.getvalue())
            active_case_path = Path(tf.name)
    else:
        active_case_path = case_map[selected_label]

    raw_case = load_case(active_case_path)

    st.markdown("---")
    st.markdown("### ❤️ 以人为本与安全约束")
    default_alpha = 0.75
    for z in raw_case.zones.values():
        if z.get("shared"):
            default_alpha = float(z.get("robot_speed_factor", 0.75))
            break

    alpha_val = st.slider(
        "共享区机器人安全降速系数 α",
        min_value=0.40, max_value=1.00, value=float(default_alpha), step=0.05,
        help="机器人在人机共享协作区作业时的速度折扣系数（越小越安全，耗时按 1/α 折算）",
    )
    case = _apply_zone_speed(raw_case, alpha_val)

    total_ergo_max = sum(t.ergonomic_load for t in case.tasks)
    min_possible_ergo = sum(
        t.ergonomic_load for t in case.tasks
        if all(case.is_human(r) for r in case.feasible(t.id))
    )
    use_ergo_cap = st.checkbox("启用工人最大疲劳负荷上限", value=False)
    ergo_cap_val: int | None = None
    if use_ergo_cap:
        ergo_cap_val = st.slider(
            "工人累计人因负荷上限（分）",
            min_value=int(min_possible_ergo),
            max_value=int(max(total_ergo_max, min_possible_ergo + 1)),
            value=int((min_possible_ergo + total_ergo_max) // 2),
            step=1,
        )

    primary_solver = st.radio(
        "主展示方案求解器",
        ["CP-SAT 精确联合求解", "GA 元启发式求解", "NSGA-II 以人为本折中拐点"],
        index=0,
    )
    time_limit = st.slider("CP-SAT 求解时限 (s)", 2.0, 30.0, 10.0, 1.0)

    st.markdown("---")
    st.markdown("### ⏱️ SimPy 仿真环境参数")
    tool_chg = st.slider("换工具准备时间 (min)", 0.00, 0.40, 0.00, 0.05)
    zone_trf = st.slider("跨工作区移动时间 (min)", 0.00, 0.40, 0.00, 0.05)
    mc_cv = st.slider("蒙特卡洛工时波动 CV", 0.00, 0.25, 0.10, 0.05)


# ========================= 核心规划与仿真计算 =========================
info = task_graph.describe(case)

greedy_naive = baseline.greedy(case, respect_zones=False)
greedy_safe = baseline.greedy(case, respect_zones=True)
rand_plan = baseline.random_search(case, n_iter=300, seed=7, respect_zones=True)
lb_plan = baseline.line_balance(case, respect_zones=True)
dec_plan = baseline.decoupled(case, alloc_mode="fastest", time_limit=time_limit)
ga_plan = heur_ga.solve_ga(case, time_limit=min(time_limit, 10.0), ergo_cap=ergo_cap_val)
cpsat_plan = model_cpsat.solve(case, time_limit=time_limit, ergo_cap=ergo_cap_val)
nsga_quick = heur_ga.solve_nsga2(case, pop_size=64, generations=75, time_limit=6.0)

if primary_solver == "CP-SAT 精确联合求解":
    main_plan = cpsat_plan if cpsat_plan.get("makespan") is not None else ga_plan
    main_label = "CP-SAT 精确联合优化"
elif primary_solver == "GA 元启发式求解":
    main_plan = ga_plan if ga_plan.get("makespan") is not None else cpsat_plan
    main_label = "GA 元启发式联合优化"
else:
    main_plan = nsga_quick["knee_plan"]
    main_label = "NSGA-II 以人为本推荐拐点"

# 顶栏横幅
st.markdown(
    f"""
    <div class="hero-banner">
      <h2>🤖 面向人机协作装配的智能任务规划与仿真系统 V1.0（HRCA-PlanSim）</h2>
      <p>当前案例：<b>{case.name}（{case.case_id}）</b> ｜ 工序 {info['n_tasks']} 道 ｜ 资源 {info['n_resources']} 个 ｜ 
      理论下界 LB = {info['lower_bound']:.2f} min ｜ 数据口径：{case.source or '公开定额与文献量级（待实测标定）'}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not main_plan.get("assignments"):
    st.error("当前人因负荷上限过低，不存在可行排班方案！请调高左侧“工人累计人因负荷上限”。")
    st.stop()

main_sim = des_sim.simulate(
    case, main_plan, respect_zones=True, follow_plan_order=True,
    tool_change_time=tool_chg, zone_transfer_time=zone_trf,
)
main_eval = metrics.evaluate(case, main_plan, sim=main_sim)

# 顶部 4 张核心指标卡
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    label=f"🏆 主方案总工期（{main_label}）",
    value=f"{main_plan['makespan']:.2f} min",
    delta=f"距理论下界 +{main_plan['makespan'] - info['lower_bound']:.2f} min",
    delta_color="off",
)
k2.metric(
    label="❤️ 工人累计人因疲劳负荷",
    value=f"{int(main_plan['ergonomic'])} 分 / {total_ergo_max} 分",
    delta=f"机器替劳减负 {(1 - main_plan['ergonomic']/max(total_ergo_max,1))*100:.0f}%",
)
reconcile_tag = "PASS (<1%)" if (tool_chg == 0 and zone_trf == 0 and main_sim["reconciled"]) else (
    f"含换装 +{main_sim['makespan'] - main_plan['makespan']:.2f}m"
)
k3.metric(
    label="⏱️ SimPy 连续仿真工期",
    value=f"{main_sim['makespan']:.2f} min",
    delta=f"对账偏差 δ={main_sim['delta_pct']:.3f}% [{reconcile_tag}]",
    delta_color="normal" if main_sim["delta_pct"] < 1.0 else "off",
)
k4.metric(
    label="🛡️ 物理与共享区安全校验",
    value="0 违规 (安全通过)" if main_sim["physics"]["physics_ok"] else "存在冲突",
    delta=f"离散事件流 {len(main_sim['events'])} 条",
)

# ========================= 五大功能标签页 =========================
tab_anim, tab_cmp, tab_pareto, tab_sim, tab_bom = st.tabs([
    "🎬 2D 虚拟工位动态回放",
    "📊 多算法排班对比与甘特图",
    "❤️ 以人为本双目标帕累托菜单",
    "⚙️ SimPy 仿真对账与鲁棒性",
    "🧩 产品 BOM 与工艺拓扑图",
])

# ------------------------- Tab 1: 2D 工位动态回放 -------------------------
with tab_anim:
    c_sel, c_btn = st.columns([2.6, 1.4])
    replay_candidates = {
        f"当前主方案：{main_label} ({main_plan['makespan']:.2f} min)": (main_plan, True),
        f"传统线平衡式分配 ({lb_plan['makespan']:.2f} min)": (lb_plan, True),
        f"两阶段分离式求解 ({dec_plan['makespan']:.2f} min)": (dec_plan, True),
        f"贪心·安全版 ({greedy_safe['makespan']:.2f} min)": (greedy_safe, True),
        f"贪心·只看设备（演示 SimPy 安全锁现场拦截！）": (greedy_naive, False),
    }
    with c_sel:
        replay_choice = st.selectbox("选择要放入 2D 虚拟工位动态彩排的排班方案：", list(replay_candidates.keys()))

    chosen_plan, follow_ord = replay_candidates[replay_choice]
    replay_sim = des_sim.simulate(
        case, chosen_plan, respect_zones=True, follow_plan_order=follow_ord,
        tool_change_time=tool_chg, zone_transfer_time=zone_trf,
    )

    with c_btn:
        st.write("")
        gif_key = f"gif_{case.case_id}_{replay_choice}"
        if st.button("🎞️ 生成答辩 PPT 离线 GIF 动画", width="stretch"):
            with st.spinner("正在渲染 2D 工位过程动画 GIF..."):
                with tempfile.TemporaryDirectory() as tmp_d:
                    tmp_gif = Path(tmp_d) / f"{case.case_id}_station_replay.gif"
                    station_anim.export_station_gif(case, replay_sim, tmp_gif, n_frames=60, fps=8)
                    st.session_state[gif_key] = tmp_gif.read_bytes()
            st.success("GIF 动画已生成，点击下方按钮下载！")
        if gif_key in st.session_state:
            st.download_button(
                "⬇️ 下载 .gif 动画文件",
                data=st.session_state[gif_key],
                file_name=f"{case.case_id}_station_replay.gif",
                mime="image/gif",
                width="stretch",
            )

    player_html = station_anim.build_interactive_player_html(
        case, replay_sim, title=f"{case.name}｜{replay_choice}"
    )
    if hasattr(st, "iframe"):
        st.iframe(player_html, height=705)
    else:
        components.html(player_html, height=705, scrolling=False)

# ------------------------- Tab 2: 多算法排班对比 -------------------------
with tab_cmp:
    st.subheader("7 种任务规划方案同口径对比（本机实测）")
    all_plans = [
        ("贪心·只看设备（违规经验）", greedy_naive),
        ("贪心·安全版（列表调度）", greedy_safe),
        ("随机搜索 300 次", rand_plan),
        ("线平衡式分配（文献基线 1）", lb_plan),
        ("分离式求解（文献基线 2）", dec_plan),
        ("GA 元启发式（本文）", ga_plan),
        ("CP-SAT 精确联合（本文）", cpsat_plan),
    ]
    opt_ref = cpsat_plan["makespan"] if cpsat_plan.get("makespan") else main_plan["makespan"]

    cmp_table = []
    valid_for_gantt = []
    for lbl, pl in all_plans:
        if not pl.get("assignments"):
            continue
        ev = metrics.evaluate(case, pl)
        gp = (pl["makespan"] - opt_ref) / opt_ref * 100.0 if opt_ref else 0.0
        u_h = ev["util"].get(case.resource_ids[0], 0.0) * 100.0
        u_r = ev["util"].get(case.resource_ids[1], 0.0) * 100.0 if len(case.resource_ids) > 1 else 0.0
        cmp_table.append({
            "规划方法": lbl,
            "总工期 (min)": f"{pl['makespan']:.2f}",
            "相对最优 gap": f"{gp:+.2f}%",
            "总空闲等待 (min)": f"{ev['wait_total']:.2f}",
            "工人利用率": f"{u_h:.1f}%",
            "机器人利用率": f"{u_r:.1f}%",
            "工人人因负荷 (分)": int(ev["ergonomic"]),
            "负荷均衡率": f"{ev['balance']:.3f}",
            "共享区违规次数": int(ev["zone_violations"]),
            "求解耗时 (s)": f"{pl.get('solve_time', 0.0):.3f}",
        })
        valid_for_gantt.append((lbl, pl))

    st.dataframe(cmp_table, width="stretch", hide_index=True)

    with tempfile.TemporaryDirectory() as tmp_d:
        gantt_tmp = Path(tmp_d) / "web_gantt.png"
        gantt.draw(case, valid_for_gantt, str(gantt_tmp), title=f"{case.name}｜多算法排班甘特图对比")
        st.image(gantt_tmp.read_bytes(), width="stretch")

    with st.expander("📋 查看当前主方案逐工序排班明细表 & 下载 CSV", expanded=False):
        st.dataframe(main_plan["assignments"], width="stretch", hide_index=True)
        st.download_button(
            "⬇️ 导出当前主方案排班表 (.csv)",
            data=_dicts_to_csv_bytes(main_plan["assignments"]),
            file_name=f"{case.case_id}_{main_plan['solver']}_schedule.csv",
            mime="text/csv",
        )

# ------------------------- Tab 3: 以人为本帕累托决策 -------------------------
with tab_pareto:
    st.subheader("❤️ “以人为本”工期—人因负荷双目标帕累托决策菜单")
    st.caption("践行以人为本智能制造理念：把重体力、高重复工序交由协作机器人承担，为现场管理者提供“效率—工人健康”透明权衡菜单。")

    # 扫描精确前沿（点数 ≤ 35，秒级完成）与 NSGA-II 前沿
    raw_plans = []
    cap_cur = sum(t.ergonomic_load for t in case.tasks)
    while cap_cur >= 0:
        p_tmp = model_cpsat.solve(case, time_limit=min(time_limit, 6.0), ergo_cap=cap_cur)
        if p_tmp["makespan"] is None:
            break
        raw_plans.append(p_tmp)
        cap_cur = int(p_tmp["ergonomic"]) - 1

    raw_plans.sort(key=lambda x: (round(float(x["makespan"]), 2), int(x["ergonomic"])))
    exact_nd: list[dict] = []
    min_e_seen = float("inf")
    for p_tmp in raw_plans:
        if p_tmp["ergonomic"] < min_e_seen:
            exact_nd.append(p_tmp)
            min_e_seen = p_tmp["ergonomic"]

    exact_pts = [(round(float(p["makespan"]), 2), int(p["ergonomic"])) for p in exact_nd]
    knee_exact = heur_ga._select_knee_plan(exact_nd) if exact_nd else nsga_quick["knee_plan"]
    p_fast = exact_nd[0] if exact_nd else main_plan
    p_care = exact_nd[-1] if exact_nd else nsga_quick["min_ergo_plan"]

    m1, m2, m3 = st.columns(3)
    m1.info(
        f"**⚡ 档位 A：效率优先方案**\n\n"
        f"- 总工期：**{p_fast['makespan']:.2f} min**\n"
        f"- 工人疲劳：**{int(p_fast['ergonomic'])} 分**\n"
        f"- 适用：紧急订单赶工节拍"
    )
    m2.success(
        f"**⚖️ 档位 B：以人为本推荐拐点（Knee）**\n\n"
        f"- 总工期：**{knee_exact['makespan']:.2f} min**\n"
        f"- 工人疲劳：**{int(knee_exact['ergonomic'])} 分**（减负 **{(1 - knee_exact['ergonomic']/max(p_fast['ergonomic'],1))*100:.0f}%**）\n"
        f"- 适用：常态化人机协同均衡生产"
    )
    m3.warning(
        f"**🛡️ 档位 C：极致护人减负方案**\n\n"
        f"- 总工期：**{p_care['makespan']:.2f} min**\n"
        f"- 工人疲劳：**{int(p_care['ergonomic'])} 分**（仅保留刚性人本工序）\n"
        f"- 适用：高强度班次末段保护工人"
    )

    col_p1, col_p2 = st.columns([1.35, 1.0])
    with col_p1:
        with tempfile.TemporaryDirectory() as tmp_d:
            pareto_png = Path(tmp_d) / "web_pareto.png"
            gantt.draw_pareto(
                exact_pts, str(pareto_png),
                title=f"{case.name}｜工期—人因双目标帕累托前沿",
                nsga_points=nsga_quick["points"],
                knee_point=(round(float(knee_exact["makespan"]), 2), int(knee_exact["ergonomic"])),
            )
            st.image(pareto_png.read_bytes(), width="stretch")

    with col_p2:
        st.markdown("#### 🔍 跨整条帕累托前沿的人机分工边界")
        boundary_rows = []
        for t_obj in case.tasks:
            h_cnt = sum(
                1 for pl in exact_nd
                if any(a["task"] == t_obj.id and case.is_human(a["resource"]) for a in pl["assignments"])
            )
            ratio = h_cnt / max(len(exact_nd), 1) * 100.0
            if ratio >= 99.9:
                cat = "🔵 刚性留人（发挥人的判断/灵巧）"
            elif ratio <= 0.1:
                cat = "🟠 刚性归机（机器替劳重累活）"
            else:
                cat = "🟢 弹性调节（随疲劳上限切换）"
            boundary_rows.append({
                "工序": f"{t_obj.id} {t_obj.name}",
                "人因分": t_obj.ergonomic_load,
                "人工承担频次": f"{ratio:.0f}%",
                "分工边界属性": cat,
            })
        st.dataframe(boundary_rows, width="stretch", hide_index=True, height=360)

# ------------------------- Tab 4: SimPy 仿真对账与鲁棒性 -------------------------
with tab_sim:
    st.subheader("⚙️ SimPy 离散事件仿真对账与蒙特卡洛扰动检验")
    mc_list = None
    if mc_cv > 0:
        mc_main = des_sim.simulate_monte_carlo(
            case, main_plan, n_runs=40, duration_cv=mc_cv,
            tool_change_time=tool_chg, zone_transfer_time=zone_trf,
        )
        mc_gr = des_sim.simulate_monte_carlo(
            case, greedy_safe, n_runs=40, duration_cv=mc_cv,
            tool_change_time=tool_chg, zone_transfer_time=zone_trf,
        )
        mc_list = [(main_label, mc_main), ("贪心·安全版", mc_gr)]
        s1, s2, s3 = st.columns(3)
        s1.metric(f"{main_label} 扰动均值±标准差", f"{mc_main['mean_makespan']:.2f} ± {mc_main['std_makespan']:.2f} min")
        s2.metric(f"{main_label} P95 完工工期", f"{mc_main['p95_makespan']:.2f} min")
        s3.metric("贪心·安全版 P95 完工工期", f"{mc_gr['p95_makespan']:.2f} min")

    with tempfile.TemporaryDirectory() as tmp_d:
        sim_cmp_png = Path(tmp_d) / "web_sim_cmp.png"
        gantt.draw_sim_compare(case, main_plan, main_sim, str(sim_cmp_png), mc_results=mc_list)
        st.image(sim_cmp_png.read_bytes(), width="stretch")

    st.markdown("#### 📜 离散事件流完整追踪日志（`events.csv`）")
    ev_types = sorted({e["event_type"] for e in main_sim["events"]})
    picked_types = st.multiselect("按事件类型筛选：", ev_types, default=ev_types)
    filtered_events = [e for e in main_sim["events"] if e["event_type"] in picked_types]
    st.dataframe(filtered_events, width="stretch", hide_index=True, height=280)
    st.download_button(
        "⬇️ 下载完整离散事件流日志 (events.csv)",
        data=_dicts_to_csv_bytes(main_sim["events"]),
        file_name=f"{case.case_id}_events.csv",
        mime="text/csv",
    )

# ------------------------- Tab 5: 产品 BOM 与工艺图谱 -------------------------
with tab_bom:
    st.subheader("🧩 产品结构（BOM）、算例防呆体检与优先约束图（DAG）")
    ok_chk, chk_msgs = case_validator.check(str(active_case_path))
    if ok_chk:
        st.success("算例体检结果：PASS ｜ " + " ｜ ".join(chk_msgs))
    else:
        st.error("算例体检发现异常：" + " ｜ ".join(chk_msgs))

    dag_fig = station_anim.make_dag_figure(case)
    st.pyplot(dag_fig, width="stretch")
    plt.close(dag_fig)

    b1, b2 = st.columns([1.0, 1.5])
    with b1:
        st.markdown("#### 📦 产品零件清单（BOM）")
        if case.components:
            st.dataframe(case.components, width="stretch", hide_index=True)
        else:
            st.info("当前算例未附带独立 BOM 零件表（向后兼容模式）。")
    with b2:
        st.markdown("#### 🛠️ 工序能力、工时与人因参数表")
        task_rows = []
        for t_obj in case.tasks:
            row_t = {
                "工序ID": t_obj.id,
                "工序名称": t_obj.name,
                "工作区": t_obj.zone,
                "共享区": "是" if case.is_shared(t_obj.zone) else "否",
                "人因分": t_obj.ergonomic_load,
                "关联零件": ",".join(t_obj.parts) if t_obj.parts else "—",
            }
            for rid in case.resource_ids:
                if rid in case.feasible(t_obj.id):
                    row_t[f"{rid}耗时(min)"] = f"{case.duration(t_obj.id, rid):.2f}"
                else:
                    row_t[f"{rid}耗时(min)"] = "不可行"
            task_rows.append(row_t)
        st.dataframe(task_rows, width="stretch", hide_index=True)
