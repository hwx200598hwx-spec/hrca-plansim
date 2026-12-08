# -*- coding: utf-8 -*-
"""甘特图（matplotlib，含中文字体设置）。"""
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from schema import Case


def configure_chinese_font() -> str:
    """自动识别 Windows / Linux(Streamlit Cloud) / macOS 可用中文字体，防止云端方块乱码。"""
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Micro Hei",
        "WenQuanYi Zen Hei",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "PingFang SC",
        "Droid Sans Fallback",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [c for c in candidates if c in available]
    plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen[0] if chosen else "DejaVu Sans"


ACTIVE_FONT = configure_chinese_font()

COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"]


def draw(case: Case, plans: list, path: str, title: str | None = None) -> str:
    """plans: [(label, plan_dict), ...]，每个方案一行子图。"""
    plans = [(lbl, p) for lbl, p in plans if p.get("assignments")]
    n = len(plans)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.2 * n + 0.8), squeeze=False)
    res_idx = {r: i for i, r in enumerate(case.resource_ids)}
    color_of = {r: COLORS[i % len(COLORS)] for i, r in enumerate(case.resource_ids)}

    for ax, (label, plan) in zip(axes[:, 0], plans):
        for a in plan["assignments"]:
            y = res_idx[a["resource"]]
            ax.barh(y, a["end"] - a["start"], left=a["start"], height=0.55,
                    color=color_of[a["resource"]], edgecolor="white", linewidth=1)
            ax.text((a["start"] + a["end"]) / 2, y, f"{a['task']}\n{a['end']-a['start']:.1f}",
                    ha="center", va="center", fontsize=7.5, color="white")
        ax.set_yticks(range(len(case.resource_ids)))
        ax.set_yticklabels(case.resource_ids, fontsize=9)
        ax.set_xlim(0, plan["makespan"] * 1.08)
        ax.set_title(f"{label}   总工期 {plan['makespan']:.1f} min", fontsize=10, loc="left")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)
        ax.axvline(plan["makespan"], color="red", linestyle="--", linewidth=0.8, alpha=0.7)

    axes[-1, 0].set_xlabel("时间（min）", fontsize=9)
    fig.suptitle(title or f"{case.case_id}｜{case.name}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def draw_pareto(
    points: list,
    path: str,
    title: str = "人机分工边界（以人为本帕累托前沿）",
    nsga_points: list | None = None,
    knee_point: tuple | None = None,
) -> str:
    """points: [(makespan, ergonomic), ...]，可选叠加 NSGA-II 前沿与折中拐点。"""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    lbl_main = "CP-SAT ε-约束精确前沿" if nsga_points is not None else "帕累托非支配前沿"
    ax.plot(xs, ys, "-o", color="#4C78A8", lw=2.0, markersize=6, label=lbl_main)
    for x, y in points:
        ax.annotate(f"({x:.1f}, {y})", (x, y), textcoords="offset points",
                    xytext=(5, 6), fontsize=7.5, color="#2B4C7E")

    if nsga_points:
        nxs = [p[0] for p in nsga_points]
        nys = [p[1] for p in nsga_points]
        ax.plot(nxs, nys, "--s", color="#F58518", lw=1.6, markersize=5.5,
                alpha=0.9, label="NSGA-II 一次进化前沿")

    if knee_point is not None:
        kx, ky = knee_point
        ax.scatter([kx], [ky], s=130, facecolors="none", edgecolors="#E45756",
                   linewidths=2.2, zorder=5, label=f"以人为本推荐拐点 ({kx:.1f} min, {ky} 分)")

    ax.set_xlabel("总工期 Cmax（min）")
    ax.set_ylabel("人工累计人因负荷（分）")
    ax.set_title(title)
    ax.grid(linestyle=":", alpha=0.5)
    if nsga_points is not None or knee_point is not None:
        ax.legend(fontsize=8.3, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def draw_sim_compare(
    case: Case,
    plan: dict,
    sim_result: dict,
    path: str,
    title: str | None = None,
    mc_results: list[tuple[str, dict]] | None = None,
) -> str:
    """绘制 CP-SAT 规划甘特图 vs SimPy 离散事件仿真回放对账图（可选附带蒙特卡洛分布）。"""
    n_rows = 3 if mc_results else 2
    height_ratios = [1.0, 1.0, 1.15] if mc_results else [1.0, 1.0]
    fig, axes = plt.subplots(
        n_rows, 1,
        figsize=(11.5, 2.5 * n_rows + 1.0),
        gridspec_kw={"height_ratios": height_ratios},
    )
    res_idx = {r: i for i, r in enumerate(case.resource_ids)}
    color_of = {r: COLORS[i % len(COLORS)] for i, r in enumerate(case.resource_ids)}
    xmax = max(float(plan["makespan"]), float(sim_result["makespan"])) * 1.08

    panels = [
        (axes[0], f"CP-SAT 规划排程   总工期 {plan['makespan']:.2f} min", plan),
        (
            axes[1],
            f"SimPy 离散事件仿真回放   总工期 {sim_result['makespan']:.2f} min"
            f"   |   对账偏差 δ = {sim_result['delta_pct']:.2f}% "
            f"({'PASS <1%' if sim_result['reconciled'] else 'FAIL'})",
            sim_result,
        ),
    ]
    for ax, sub_title, sch in panels:
        for a in sch["assignments"]:
            y = res_idx[a["resource"]]
            dur = float(a["end"]) - float(a["start"])
            t_obj = case.task(a["task"])
            is_sh = case.is_shared(t_obj.zone)
            ax.barh(
                y, dur, left=float(a["start"]), height=0.55,
                color=color_of[a["resource"]],
                edgecolor="#222222" if is_sh else "white",
                linewidth=1.5 if is_sh else 1.0,
                hatch="///" if is_sh else None,
                alpha=0.92,
            )
            if dur >= xmax * 0.03:
                txt_kw = (
                    {"bbox": {"boxstyle": "round,pad=0.14", "facecolor": "#1F1F1F", "alpha": 0.68, "edgecolor": "none"}}
                    if is_sh else {}
                )
                ax.text(
                    float(a["start"]) + dur / 2.0, y,
                    f"{a['task']}\n{dur:.1f}",
                    ha="center", va="center", fontsize=7.4, color="white",
                    fontweight="bold" if is_sh else "normal",
                    **txt_kw,
                )
        ax.set_yticks(range(len(case.resource_ids)))
        ax.set_yticklabels(case.resource_ids, fontsize=9)
        ax.set_xlim(0, xmax)
        ax.set_title(sub_title, fontsize=10, loc="left")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)
        ax.axvline(float(sch["makespan"]), color="#D62728", linestyle="--", linewidth=1.0, alpha=0.8)

    legend_handles = [
        Patch(facecolor=color_of[r], edgecolor="white", label=f"{r}（{case._res(r).get('name', r)}）")
        for r in case.resource_ids
    ]
    legend_handles.append(
        Patch(facecolor="#BBBBBB", edgecolor="#222222", hatch="///", label="共享工作区工序（安全互斥+降速）")
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        fontsize=8.5,
        framealpha=0.95,
        ncol=len(legend_handles),
    )
    axes[1].set_xlabel("时间（min）", fontsize=9)

    if mc_results:
        ax_mc = axes[2]
        palette = ["#54A24B", "#4C78A8", "#E45756", "#F58518"]
        for idx, (lbl, mc) in enumerate(mc_results):
            c = palette[idx % len(palette)]
            ax_mc.hist(
                mc["samples"], bins=14, alpha=0.45, color=c, edgecolor="white",
                label=(f"{lbl}: 均值 {mc['mean_makespan']:.2f}±{mc['std_makespan']:.2f} min"
                       f" (P95={mc['p95_makespan']:.2f})"),
            )
            ax_mc.axvline(mc["mean_makespan"], color=c, linestyle="-", linewidth=1.6)
        ax_mc.axvline(float(plan["makespan"]), color="#222222", linestyle="--", linewidth=1.2,
                      label=f"CP-SAT 标称工期 {plan['makespan']:.2f} min")
        ax_mc.set_xlabel("蒙特卡洛仿真总工期（min）", fontsize=9)
        ax_mc.set_ylabel("仿真次数", fontsize=9)
        cv_pct = int(round(mc_results[0][1]["duration_cv"] * 100))
        n_runs = mc_results[0][1]["n_runs"]
        ax_mc.set_title(f"工时随机波动（CV={cv_pct}%，{n_runs} 次蒙特卡洛仿真）工期分布对比", fontsize=10, loc="left")
        ax_mc.grid(linestyle=":", alpha=0.5)
        ax_mc.legend(fontsize=8, framealpha=0.9)

    fig.suptitle(title or f"{case.case_id}｜规划—仿真对账验证", fontsize=12, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
