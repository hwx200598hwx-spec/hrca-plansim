# -*- coding: utf-8 -*-
"""2D 虚拟工位动态过程回放、工艺拓扑图与 GIF 动画导出模块。

提供三项核心可视化能力（完全离线运行，零外网 CDN 依赖，适配断网答辩与软著截图）：
1. build_interactive_player_html(case, sim_res):
   生成内嵌 HTML5 Canvas 的 60fps 交互式 2D 俯视工位播放器（支持播放/暂停/倍速/时间轴拖拽、
   共享区安全锁状态灯、机械臂关节连杆动画、工人实时疲劳累计与同步游标甘特图）。
2. export_station_gif(case, sim_res, out_path):
   基于 matplotlib + Pillow 导出离线循环播放的 .gif 过程动画（可直接插入答辩 PPT）。
3. make_dag_figure(case):
   绘制分层装配优先约束有向无环图（DAG），高亮关键路径、共享区工序与刚性人工工序。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import FancyBboxPatch, Circle
import networkx as nx

from schema import Case
import task_graph
from gantt import configure_chinese_font

ACTIVE_FONT = configure_chinese_font()


def _prepare_timeline_payload(case: Case, sim_res: dict, title: str = "") -> dict:
    """将 Case 与 SimPy 仿真轨迹整理为前端播放器所需的紧凑 JSON 数据。"""
    zones_list = []
    for zid, z in case.zones.items():
        zones_list.append({
            "id": zid,
            "name": z.get("name", zid),
            "shared": bool(z.get("shared", False)),
            "speed_factor": float(z.get("robot_speed_factor", 1.0)),
        })
    if not zones_list:
        zones_list.append({"id": "Z_default", "name": "主装配工位", "shared": False, "speed_factor": 1.0})

    resources_list = [
        {"id": r["id"], "name": r.get("name", r["id"]), "type": r.get("type", "robot")}
        for r in case.resources
    ]

    comp_map = {c["id"]: c.get("name", c["id"]) for c in getattr(case, "components", [])}
    tasks_data = []
    for row in sim_res.get("assignments", []):
        tid = row["task"]
        t_obj = case.task(tid)
        part_names = [comp_map.get(p, p) for p in getattr(t_obj, "parts", [])]
        tasks_data.append({
            "task": tid,
            "name": row.get("name", t_obj.name),
            "resource": row["resource"],
            "is_human": case.is_human(row["resource"]),
            "zone": row.get("zone", t_obj.zone) or zones_list[0]["id"],
            "is_shared": case.is_shared(row.get("zone", t_obj.zone)),
            "tool": row.get("tool", t_obj.tool) or "标准工装",
            "parts": "、".join(part_names) if part_names else "整机/组件",
            "ready": round(float(row.get("ready", row["start"])), 4),
            "start": round(float(row["start"]), 4),
            "end": round(float(row["end"]), 4),
            "wait_zone": round(float(row.get("wait_zone", 0.0)), 4),
            "wait_res": round(float(row.get("wait_res", 0.0)), 4),
            "ergo": int(row.get("ergo", t_obj.ergonomic_load)),
        })

    return {
        "case_id": case.case_id,
        "case_name": case.name,
        "title": title or f"{case.name}｜2D 虚拟工位动态回放",
        "makespan": round(float(sim_res.get("makespan") or 1.0), 4),
        "plan_makespan": round(float(sim_res.get("plan_makespan") or sim_res.get("makespan") or 1.0), 4),
        "delta_pct": round(float(sim_res.get("delta_pct") or 0.0), 4),
        "zones": zones_list,
        "resources": resources_list,
        "tasks": tasks_data,
    }


def build_interactive_player_html(case: Case, sim_res: dict, title: str = "") -> str:
    """生成纯离线 HTML5 Canvas 2D 工位动态过程播放器字符串（供 st.components.v1.html 渲染）。"""
    payload_json = json.dumps(_prepare_timeline_payload(case, sim_res, title), ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: "Microsoft YaHei", "PingFang SC", sans-serif; }}
  body {{ margin: 0; padding: 10px; background: #F8FAFC; color: #1E293B; }}
  .card {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
    padding: 14px 16px; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
  }}
  .topbar {{
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    justify-content: space-between; margin-bottom: 10px;
  }}
  .kpi-group {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .kpi {{
    background: #F1F5F9; border-radius: 8px; padding: 6px 12px; font-size: 13px;
    border-left: 4px solid #3B82F6;
  }}
  .kpi.ergo {{ border-left-color: #10B981; }}
  .kpi.safety {{ border-left-color: #F59E0B; }}
  .kpi b {{ font-size: 15px; color: #0F172A; }}
  .controls {{
    display: flex; align-items: center; gap: 8px; margin: 10px 0;
    background: #F8FAFC; padding: 8px 12px; border-radius: 8px; border: 1px solid #E2E8F0;
  }}
  button {{
    background: #2563EB; color: white; border: none; border-radius: 6px;
    padding: 6px 14px; font-size: 13px; cursor: pointer; font-weight: 600;
  }}
  button:hover {{ background: #1D4ED8; }}
  button.secondary {{ background: #64748B; }}
  button.secondary:hover {{ background: #475569; }}
  select {{
    padding: 5px 8px; border-radius: 6px; border: 1px solid #CBD5E1;
    font-size: 13px; background: white;
  }}
  input[type=range] {{ flex: 1; accent-color: #2563EB; cursor: pointer; }}
  canvas {{
    width: 100%; height: auto; display: block; border-radius: 8px;
    border: 1px solid #E2E8F0; background: #FFFFFF;
  }}
  .status-strip {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 8px; margin-top: 10px; font-size: 12.5px;
  }}
  .agent-box {{
    padding: 8px 10px; border-radius: 8px; background: #F8FAFC; border: 1px solid #E2E8F0;
  }}
</style>
</head>
<body>
<div class="card">
  <div class="topbar">
    <div style="font-weight:700;font-size:16px;" id="titleTxt"></div>
    <div class="kpi-group">
      <div class="kpi">仿真时钟：<b id="clockTxt">0.00</b> min</div>
      <div class="kpi">完工进度：<b id="progTxt">0 / 0</b></div>
      <div class="kpi ergo">工人累计疲劳：<b id="ergoTxt">0</b> 分</div>
      <div class="kpi safety">共享区安全锁：<b id="lockTxt">空闲安全</b></div>
    </div>
  </div>

  <div class="controls">
    <button id="playBtn">⏸ 暂停</button>
    <button id="resetBtn" class="secondary">⏮ 重播</button>
    <label style="font-size:12.5px;color:#475569;">倍速：</label>
    <select id="speedSel">
      <option value="0.5">0.5× 慢放</option>
      <option value="1" selected>1.0× 标准</option>
      <option value="2">2.0× 快进</option>
      <option value="4">4.0× 极速</option>
    </select>
    <input type="range" id="timeSlider" min="0" max="1000" value="0" />
    <span style="font-size:12px;color:#64748B;min-width:75px;text-align:right;" id="pctTxt">0%</span>
  </div>

  <canvas id="stageCanvas" width="1060" height="540"></canvas>
  <div class="status-strip" id="agentStrip"></div>
</div>

<script>
const DATA = {payload_json};
const canvas = document.getElementById("stageCanvas");
const ctx = canvas.getContext("2d");
const playBtn = document.getElementById("playBtn");
const resetBtn = document.getElementById("resetBtn");
const speedSel = document.getElementById("speedSel");
const slider = document.getElementById("timeSlider");

document.getElementById("titleTxt").textContent = DATA.title;
const TMAX = Math.max(DATA.makespan, 0.1);
let simTime = 0.0;
let playing = true;
let lastWall = performance.now();

// 计算各工位在 2D 俯视图中的坐标框（上半区 350px 为俯视工位，下半区 190px 为实时游标甘特图）
const ZONES = DATA.zones;
const zoneRects = {{}};
const marginX = 140, topY = 48, areaW = 780, areaH = 265;
const cols = ZONES.length <= 2 ? ZONES.length : Math.ceil(ZONES.length / 2);
const rows = ZONES.length <= 2 ? 1 : 2;
const cellW = (areaW - (cols - 1) * 22) / cols;
const cellH = (areaH - (rows - 1) * 18) / rows;

ZONES.forEach((z, idx) => {{
  const c = idx % cols;
  const r = Math.floor(idx / cols);
  const x = marginX + c * (cellW + 22);
  const y = topY + r * (cellH + 18);
  zoneRects[z.id] = {{ x, y, w: cellW, h: cellH, cx: x + cellW / 2, cy: y + cellH / 2, meta: z }};
}});

// 人与机器人的待命驻留坐标与平滑当前位置
const homePos = {{}};
const curPos = {{}};
DATA.resources.forEach((res, i) => {{
  const isH = res.type === "human";
  const hx = isH ? 68 : 992;
  const hy = 115 + i * 110;
  homePos[res.id] = {{ x: hx, y: hy }};
  curPos[res.id] = {{ x: hx, y: hy }};
}});

const COLORS = ["#2563EB", "#EA580C", "#059669", "#9333EA"];

function getAgentState(rid, t) {{
  let active = null, waitingZone = null, nextTask = null;
  for (const tk of DATA.tasks) {{
    if (tk.resource !== rid) continue;
    if (t >= tk.start && t < tk.end) {{
      active = tk;
      break;
    }}
    if (tk.wait_zone > 0.001 && t >= (tk.start - tk.wait_zone) && t < tk.start) {{
      waitingZone = tk;
    }}
    if (tk.start > t && (!nextTask || tk.start < nextTask.start)) {{
      nextTask = tk;
    }}
  }}
  return {{ active, waitingZone, nextTask }};
}}

function drawHazardBorder(x, y, w, h) {{
  ctx.save();
  ctx.strokeStyle = "#F59E0B";
  ctx.lineWidth = 3;
  ctx.setLineDash([10, 6]);
  ctx.strokeRect(x, y, w, h);
  ctx.restore();
}}

function renderFrame() {{
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // 背景车间网格
  ctx.fillStyle = "#F8FAFC";
  ctx.fillRect(0, 0, canvas.width, 340);
  ctx.strokeStyle = "#E2E8F0";
  ctx.lineWidth = 1;
  for (let gx = 0; gx < canvas.width; gx += 40) {{
    ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, 340); ctx.stroke();
  }}
  for (let gy = 0; gy < 340; gy += 40) {{
    ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(canvas.width, gy); ctx.stroke();
  }}

  // 统计当前完工数、实时人因负荷、共享区占用
  let doneCnt = 0;
  let curErgo = 0;
  let sharedHolder = null;
  let sharedWaiter = null;

  for (const tk of DATA.tasks) {{
    if (simTime >= tk.end - 1e-5) {{
      doneCnt++;
      if (tk.is_human) curErgo += tk.ergo;
    }} else if (simTime > tk.start && tk.is_human) {{
      const ratio = (simTime - tk.start) / Math.max(tk.end - tk.start, 0.001);
      curErgo += tk.ergo * ratio;
    }}
    if (tk.is_shared && simTime >= tk.start && simTime < tk.end) {{
      sharedHolder = tk;
    }}
    if (tk.is_shared && tk.wait_zone > 0.001 && simTime >= tk.start - tk.wait_zone && simTime < tk.start) {{
      sharedWaiter = tk;
    }}
  }}

  // 绘制待命基座标题
  ctx.fillStyle = "#334155";
  ctx.font = "bold 12px 'Microsoft YaHei'";
  ctx.textAlign = "center";
  ctx.fillText("👷 工人驻留侧", 68, 30);
  ctx.fillText("🤖 协作臂基座侧", 992, 30);

  // 绘制各工位区域框
  ZONES.forEach(z => {{
    const r = zoneRects[z.id];
    const isOccupiedShared = z.shared && sharedHolder && sharedHolder.zone === z.id;
    ctx.fillStyle = z.shared
      ? (isOccupiedShared ? "#FEF3C7" : "#FFFBEB")
      : "#FFFFFF";
    ctx.strokeStyle = z.shared ? "#F59E0B" : "#94A3B8";
    ctx.lineWidth = z.shared ? 2.2 : 1.5;
    ctx.beginPath();
    ctx.roundRect(r.x, r.y, r.w, r.h, 10);
    ctx.fill();
    ctx.stroke();
    if (z.shared) drawHazardBorder(r.x + 3, r.y + 3, r.w - 6, r.h - 6);

    // 工位标题栏
    ctx.fillStyle = z.shared ? "#B45309" : "#1E293B";
    ctx.font = "bold 13px 'Microsoft YaHei'";
    ctx.textAlign = "left";
    const tag = z.shared ? `⚠ ${{z.name}} (共享互斥 · 机速${{Math.round(z.speed_factor*100)}}%)` : `🏭 ${{z.name}}`;
    ctx.fillText(tag, r.x + 12, r.y + 22);
    ctx.fillStyle = "#64748B";
    ctx.font = "11px 'Microsoft YaHei'";
    ctx.fillText(`ID: ${{z.id}}`, r.x + 12, r.y + 39);
  }});

  // 绘制每个资源（人 & 机器人连杆/化身）
  const stripHtml = [];
  DATA.resources.forEach((res, idx) => {{
    const col = COLORS[idx % COLORS.length];
    const st = getAgentState(res.id, simTime);
    const home = homePos[res.id];
    let tx = home.x, ty = home.y;

    if (st.active) {{
      const zr = zoneRects[st.active.zone];
      if (zr) {{
        tx = zr.cx + (res.type === "human" ? -38 : 38);
        ty = zr.cy + 14;
      }}
    }} else if (st.waitingZone) {{
      const zr = zoneRects[st.waitingZone.zone];
      if (zr) {{
        tx = res.type === "human" ? zr.x - 24 : zr.x + zr.w + 24;
        ty = zr.cy + 14;
      }}
    }}

    // 平滑插值移动
    curPos[res.id].x += (tx - curPos[res.id].x) * 0.22;
    curPos[res.id].y += (ty - curPos[res.id].y) * 0.22;
    const px = curPos[res.id].x, py = curPos[res.id].y;

    // 驻留底座圆环
    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    ctx.fillStyle = "#F1F5F9";
    ctx.beginPath(); ctx.arc(home.x, home.y, 18, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

    // 若为机器人，画出从基座到当前末端的双节机械臂连杆
    if (res.type !== "human") {{
      const mx = (home.x + px) / 2;
      const my = Math.min(home.y, py) - 28;
      ctx.save();
      ctx.strokeStyle = "#94A3B8";
      ctx.lineWidth = 7;
      ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(home.x, home.y); ctx.lineTo(mx, my); ctx.lineTo(px, py); ctx.stroke();
      ctx.strokeStyle = col;
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(home.x, home.y); ctx.lineTo(mx, my); ctx.lineTo(px, py); ctx.stroke();
      ctx.fillStyle = "#334155";
      ctx.beginPath(); ctx.arc(mx, my, 5, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }}

    // 主体化身圆盘
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(px, py, 20, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#FFFFFF";
    ctx.font = "bold 12px 'Microsoft YaHei'";
    ctx.textAlign = "center";
    ctx.fillText(res.id, px, py + 4);

    // 作业进度圆弧与工序标签气泡
    if (st.active) {{
      const prog = (simTime - st.active.start) / Math.max(st.active.end - st.active.start, 0.001);
      ctx.strokeStyle = "#10B981";
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.arc(px, py, 25, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * prog);
      ctx.stroke();

      const lbl = `${{st.active.task}} ${{st.active.name}} (${{Math.round(prog*100)}}%)`;
      ctx.font = "bold 11.5px 'Microsoft YaHei'";
      const bw = ctx.measureText(lbl).width + 16;
      ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
      ctx.beginPath(); ctx.roundRect(px - bw / 2, py - 50, bw, 22, 6); ctx.fill();
      ctx.fillStyle = "#FFFFFF";
      ctx.fillText(lbl, px, py - 35);

      stripHtml.push(
        `<div class="agent-box" style="border-left:4px solid ${{col}}">` +
        `<b>${{res.id}} (${{res.name}})</b>：正在 <b style="color:${{col}}">${{st.active.zone}}</b> 执行 ` +
        `<b>${{st.active.task}}「${{st.active.name}}」</b>｜工装：${{st.active.tool}}｜零件：${{st.active.parts}}</div>`
      );
    }} else if (st.waitingZone) {{
      ctx.fillStyle = "#DC2626";
      ctx.font = "bold 11.5px 'Microsoft YaHei'";
      ctx.fillText(`🔒 等共享区锁 (${{st.waitingZone.task}})`, px, py - 30);
      stripHtml.push(
        `<div class="agent-box" style="border-left:4px solid #DC2626">` +
        `<b>${{res.id}} (${{res.name}})</b>：<span style="color:#DC2626;font-weight:700">共享区安全锁拦截等待中</span>（待执行 ${{st.waitingZone.task}}）</div>`
      );
    }} else {{
      const nxt = st.nextTask ? `待命（下道工序 ${{st.nextTask.task}} @ ${{st.nextTask.start.toFixed(1)}}m）` : "全部指派工序已完工";
      stripHtml.push(
        `<div class="agent-box" style="border-left:4px solid #94A3B8"><b>${{res.id}} (${{res.name}})</b>：${{nxt}}</div>`
      );
    }}
  }});

  // ================= 下半区：同步实时游标甘特图 (y: 352 ~ 530) =================
  const gx0 = 95, gx1 = 1030, gw = gx1 - gx0, gy0 = 376;
  ctx.fillStyle = "#FFFFFF";
  ctx.fillRect(0, 342, canvas.width, 198);
  ctx.strokeStyle = "#CBD5E1";
  ctx.beginPath(); ctx.moveTo(0, 342); ctx.lineTo(canvas.width, 342); ctx.stroke();

  ctx.fillStyle = "#334155";
  ctx.font = "bold 12px 'Microsoft YaHei'";
  ctx.textAlign = "left";
  ctx.fillText("同步排程与仿真时间轴（点击甘特图也可跳转时刻）", 16, 362);

  const rowH = Math.min(46, 110 / Math.max(DATA.resources.length, 1));
  DATA.resources.forEach((res, idx) => {{
    const ry = gy0 + idx * (rowH + 12);
    ctx.fillStyle = "#1E293B";
    ctx.font = "bold 12px 'Microsoft YaHei'";
    ctx.textAlign = "right";
    ctx.fillText(`${{res.id}} ${{res.name}}`, gx0 - 10, ry + rowH / 2 + 4);

    ctx.fillStyle = "#F1F5F9";
    ctx.fillRect(gx0, ry, gw, rowH);
  }});

  // 绘制工序甘特块
  const rIdxMap = {{}};
  DATA.resources.forEach((r, i) => rIdxMap[r.id] = i);
  DATA.tasks.forEach(tk => {{
    const idx = rIdxMap[tk.resource] || 0;
    const ry = gy0 + idx * (rowH + 12);
    const bx = gx0 + (tk.start / TMAX) * gw;
    const bw = Math.max(3, ((tk.end - tk.start) / TMAX) * gw);
    const done = simTime >= tk.end;
    const running = simTime >= tk.start && simTime < tk.end;

    ctx.fillStyle = COLORS[idx % COLORS.length];
    ctx.globalAlpha = done ? 0.95 : (running ? 1.0 : 0.32);
    ctx.beginPath(); ctx.roundRect(bx, ry + 3, bw, rowH - 6, 4); ctx.fill();
    ctx.globalAlpha = 1.0;

    if (tk.is_shared) {{
      ctx.strokeStyle = "#F59E0B";
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, ry + 3, bw, rowH - 6);
    }}
    if (bw >= 24) {{
      ctx.fillStyle = (done || running) ? "#FFFFFF" : "#1E293B";
      ctx.font = "bold 10.5px 'Microsoft YaHei'";
      ctx.textAlign = "center";
      ctx.fillText(tk.task, bx + bw / 2, ry + rowH / 2 + 4);
    }}
  }});

  // 时间刻度轴
  const axisY = gy0 + DATA.resources.length * (rowH + 12) + 4;
  ctx.strokeStyle = "#94A3B8";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(gx0, axisY); ctx.lineTo(gx1, axisY); ctx.stroke();
  for (let s = 0; s <= 10; s++) {{
    const tx = gx0 + (s / 10) * gw;
    const tv = (s / 10) * TMAX;
    ctx.beginPath(); ctx.moveTo(tx, axisY); ctx.lineTo(tx, axisY + 5); ctx.stroke();
    ctx.fillStyle = "#64748B";
    ctx.font = "11px 'Microsoft YaHei'";
    ctx.textAlign = "center";
    ctx.fillText(`${{tv.toFixed(1)}}m`, tx, axisY + 18);
  }}

  // 红色当前时刻扫描线
  const curX = gx0 + Math.min(1.0, simTime / TMAX) * gw;
  ctx.strokeStyle = "#DC2626";
  ctx.lineWidth = 2.2;
  ctx.beginPath(); ctx.moveTo(curX, gy0 - 6); ctx.lineTo(curX, axisY + 4); ctx.stroke();
  ctx.fillStyle = "#DC2626";
  ctx.beginPath(); ctx.arc(curX, gy0 - 6, 4.5, 0, Math.PI * 2); ctx.fill();

  // 更新顶部 KPI 数字
  document.getElementById("clockTxt").textContent = simTime.toFixed(2) + " / " + TMAX.toFixed(2);
  document.getElementById("progTxt").textContent = `${{doneCnt}} / ${{DATA.tasks.length}}`;
  document.getElementById("ergoTxt").textContent = curErgo.toFixed(1);

  const lockEl = document.getElementById("lockTxt");
  if (sharedWaiter) {{
    lockEl.textContent = `🔴 互斥拦截中 (${{sharedWaiter.resource}} 等待)`;
    lockEl.style.color = "#DC2626";
  }} else if (sharedHolder) {{
    const modeTxt = sharedHolder.is_human ? "🔵 工人独占作业" : "🟠 机器人0.75×降速独占";
    lockEl.textContent = `${{modeTxt}} (${{sharedHolder.task}})`;
    lockEl.style.color = "#D97706";
  }} else {{
    lockEl.textContent = "🟢 空闲安全";
    lockEl.style.color = "#059669";
  }}

  document.getElementById("agentStrip").innerHTML = stripHtml.join("");
  slider.value = Math.round((simTime / TMAX) * 1000);
  document.getElementById("pctTxt").textContent = Math.round((simTime / TMAX) * 100) + "%";
}}

function loop(now) {{
  const dt = (now - lastWall) / 1000.0;
  lastWall = now;
  if (playing) {{
    const spd = parseFloat(speedSel.value || "1");
    // 标准 1x 倍速下约 16 秒播完全程
    simTime += dt * (TMAX / 16.0) * spd;
    if (simTime >= TMAX) {{
      simTime = TMAX;
      playing = false;
      playBtn.textContent = "▶ 播放";
    }}
  }}
  renderFrame();
  requestAnimationFrame(loop);
}}

playBtn.onclick = () => {{
  if (simTime >= TMAX) simTime = 0.0;
  playing = !playing;
  playBtn.textContent = playing ? "⏸ 暂停" : "▶ 播放";
}};
resetBtn.onclick = () => {{
  simTime = 0.0;
  playing = true;
  playBtn.textContent = "⏸ 暂停";
}};
slider.oninput = () => {{
  simTime = (parseInt(slider.value, 10) / 1000.0) * TMAX;
  renderFrame();
}};
canvas.addEventListener("click", (ev) => {{
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const cx = (ev.clientX - rect.left) * scaleX;
  const cy = (ev.clientY - rect.top) * scaleY;
  if (cy >= 360 && cx >= 95 && cx <= 1030) {{
    simTime = ((cx - 95) / (1030 - 95)) * TMAX;
    renderFrame();
  }}
}});

requestAnimationFrame(loop);
</script>
</body>
</html>"""
    return html


def make_dag_figure(case: Case) -> plt.Figure:
    """绘制分层装配优先约束 DAG 图（高亮关键路径、共享区工序与刚性人工工序）。"""
    g = task_graph.build_graph(case)
    _, crit_tasks = task_graph.critical_path(case)
    crit_set = set(crit_tasks)
    crit_edges = set(zip(crit_tasks, crit_tasks[1:]))

    # 计算每个节点的拓扑深度层 layer，构造自左向右分层坐标
    layers: dict[str, int] = {}
    for u in nx.topological_sort(g):
        preds = list(g.predecessors(u))
        layers[u] = (max(layers[p] for p in preds) + 1) if preds else 0

    by_layer: dict[int, list[str]] = {}
    for tid in case.task_ids:
        by_layer.setdefault(layers[tid], []).append(tid)

    pos: dict[str, tuple[float, float]] = {}
    max_layer = max(by_layer.keys(), default=0)
    for lyr, nodes in by_layer.items():
        k = len(nodes)
        for idx, tid in enumerate(nodes):
            y = (k - 1) / 2.0 - idx
            pos[tid] = (lyr * 1.65, y * 1.25)

    fig_w = max(10.5, min(16.0, (max_layer + 1) * 1.15))
    fig, ax = plt.subplots(figsize=(fig_w, 4.8))

    # 绘制普通边与关键路径边
    normal_edges = [e for e in g.edges() if e not in crit_edges]
    nx.draw_networkx_edges(
        g, pos, edgelist=normal_edges, ax=ax,
        edge_color="#94A3B8", width=1.4, arrows=True, arrowsize=13, node_size=1150,
    )
    if crit_edges:
        nx.draw_networkx_edges(
            g, pos, edgelist=list(crit_edges), ax=ax,
            edge_color="#DC2626", width=2.5, arrows=True, arrowsize=15, node_size=1150,
        )

    # 节点按属性着色：仅人工(深蓝)、共享区(琥珀橙)、普通协同(浅蓝灰)
    node_colors = []
    edge_colors = []
    for tid in g.nodes():
        t_obj = case.task(tid)
        feas = case.feasible(tid)
        only_human = all(case.is_human(r) for r in feas)
        if only_human:
            node_colors.append("#DBEAFE")
        elif case.is_shared(t_obj.zone):
            node_colors.append("#FEF3C7")
        else:
            node_colors.append("#F1F5F9")
        edge_colors.append("#DC2626" if tid in crit_set else "#475569")

    nx.draw_networkx_nodes(
        g, pos, ax=ax, node_color=node_colors, edgecolors=edge_colors,
        linewidths=2.0, node_size=1150,
    )
    labels = {tid: f"{tid}\n{case.task(tid).name[:4]}" for tid in g.nodes()}
    nx.draw_networkx_labels(g, pos, labels=labels, ax=ax, font_size=7.6, font_family=ACTIVE_FONT)

    # 图例说明
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend_els = [
        Patch(facecolor="#DBEAFE", edgecolor="#475569", label="刚性人本工序（仅人工可行）"),
        Patch(facecolor="#FEF3C7", edgecolor="#475569", label="共享协作区工序（互斥+机降速）"),
        Patch(facecolor="#F1F5F9", edgecolor="#475569", label="常规人机可选工序"),
        Line2D([0], [0], color="#DC2626", lw=2.4, label="关键路径（决定理论下界 LB）"),
    ]
    ax.legend(handles=legend_els, loc="upper right", fontsize=8.2, ncol=2)
    ax.set_title(f"{case.name}｜装配优先约束图（DAG，共 {len(case.tasks)} 道工序）", fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    return fig


def export_station_gif(
    case: Case,
    sim_res: dict,
    out_path: str | Path,
    n_frames: int = 64,
    fps: int = 8,
) -> Path:
    """使用 matplotlib FuncAnimation + PillowWriter 导出离线 2D 工位动态回放 GIF（供 PPT 嵌入）。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = _prepare_timeline_payload(case, sim_res)
    tmax = max(float(payload["makespan"]), 0.1)
    zones = payload["zones"]
    resources = payload["resources"]
    tasks = payload["tasks"]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.5, 5.8), gridspec_kw={"height_ratios": [1.45, 1.0]}
    )

    # 计算工位框布局
    n_z = len(zones)
    cols = n_z if n_z <= 2 else (n_z + 1) // 2
    rows = 1 if n_z <= 2 else 2
    z_centers: dict[str, tuple[float, float]] = {}
    z_boxes: list[tuple[dict, float, float, float, float]] = []
    for idx, z in enumerate(zones):
        c = idx % cols
        r = idx // cols
        w = 6.4 / cols - 0.25
        h = (2.8 / rows) - 0.22
        x = 1.8 + c * (w + 0.3)
        y = (1.65 if rows == 2 and r == 0 else 0.25) if rows == 2 else 0.55
        z_boxes.append((z, x, y, w, h))
        z_centers[z["id"]] = (x + w / 2.0, y + h / 2.0)

    homes = {}
    for i, res in enumerate(resources):
        hx = 0.75 if res["type"] == "human" else 9.25
        hy = 2.2 - i * 1.1
        homes[res["id"]] = (hx, hy)

    palette = ["#2563EB", "#EA580C", "#059669", "#9333EA"]
    times = [tmax * k / (n_frames - 1) for k in range(n_frames)]

    def update(frame_idx: int):
        t = times[frame_idx]
        ax_top.clear()
        ax_bot.clear()

        # 上图：2D 俯视工位
        ax_top.set_xlim(0, 10)
        ax_top.set_ylim(0, 3.3)
        ax_top.axis("off")

        done_cnt = sum(1 for tk in tasks if t >= tk["end"] - 1e-5)
        cur_ergo = sum(
            tk["ergo"] * (1.0 if t >= tk["end"] else max(0.0, (t - tk["start"]) / max(tk["end"] - tk["start"], 1e-4)))
            for tk in tasks if tk["is_human"] and t > tk["start"]
        )
        shared_holder = next((tk for tk in tasks if tk["is_shared"] and tk["start"] <= t < tk["end"]), None)

        lock_txt = (
            f"共享区占用: {shared_holder['resource']} 执行 {shared_holder['task']}"
            if shared_holder else "共享区安全锁: 空闲安全"
        )
        ax_top.set_title(
            f"{case.name}｜2D 虚拟工位动态回放   t = {t:.2f}/{tmax:.2f} min  |  "
            f"完工 {done_cnt}/{len(tasks)}  |  工人累计疲劳 {cur_ergo:.1f} 分  |  {lock_txt}",
            fontsize=9.8, fontweight="bold",
        )

        for z, x, y, w, h in z_boxes:
            occ = z["shared"] and shared_holder and shared_holder["zone"] == z["id"]
            fc = "#FEF3C7" if occ else ("#FFFBEB" if z["shared"] else "#F8FAFC")
            ec = "#D97706" if z["shared"] else "#64748B"
            ls = "--" if z["shared"] else "-"
            patch = FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.06",
                facecolor=fc, edgecolor=ec, linewidth=2.0 if z["shared"] else 1.3, linestyle=ls,
            )
            ax_top.add_patch(patch)
            tag = f"{z['name']} (共享互斥)" if z["shared"] else z["name"]
            ax_top.text(x + 0.12, y + h - 0.22, tag, fontsize=8.5, fontweight="bold",
                        color="#B45309" if z["shared"] else "#1E293B")

        for idx, res in enumerate(resources):
            rid = res["id"]
            col = palette[idx % len(palette)]
            hx, hy = homes[rid]
            ax_top.add_patch(Circle((hx, hy), 0.22, facecolor="#F1F5F9", edgecolor=col, lw=1.5))
            ax_top.text(hx, hy - 0.38, f"{rid}驻留点", ha="center", fontsize=7.5, color="#475569")

            act = next((tk for tk in tasks if tk["resource"] == rid and tk["start"] <= t < tk["end"]), None)
            if act and act["zone"] in z_centers:
                zx, zy = z_centers[act["zone"]]
                px = zx + (-0.42 if res["type"] == "human" else 0.42)
                py = zy - 0.08
            else:
                px, py = hx, hy

            if res["type"] != "human":
                mx, my = (hx + px) / 2.0, max(hy, py) + 0.45
                ax_top.plot([hx, mx, px], [hy, my, py], "-o", color=col, lw=3.0, markersize=4, alpha=0.8)

            ax_top.add_patch(Circle((px, py), 0.24, facecolor=col, edgecolor="white", lw=1.5, zorder=5))
            ax_top.text(px, py, rid, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold", zorder=6)
            if act:
                ax_top.text(
                    px, py + 0.34, f"{act['task']}:{act['name'][:5]}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "#0F172A", "alpha": 0.85, "edgecolor": "none"},
                    color="white", zorder=7,
                )

        # 下图：同步游标甘特图
        r_idx = {r["id"]: i for i, r in enumerate(resources)}
        for tk in tasks:
            y = r_idx[tk["resource"]]
            col = palette[y % len(palette)]
            alpha = 0.95 if t >= tk["start"] else 0.28
            ax_bot.barh(
                y, tk["end"] - tk["start"], left=tk["start"], height=0.55,
                color=col, alpha=alpha, edgecolor="#F59E0B" if tk["is_shared"] else "white",
                linewidth=1.6 if tk["is_shared"] else 0.8,
            )
            if tk["end"] - tk["start"] >= tmax * 0.035:
                ax_bot.text(
                    (tk["start"] + tk["end"]) / 2.0, y, tk["task"],
                    ha="center", va="center", fontsize=7.2,
                    color="white" if t >= tk["start"] else "#334155",
                )

        ax_bot.axvline(t, color="#DC2626", lw=2.0, linestyle="-")
        ax_bot.set_yticks(range(len(resources)))
        ax_bot.set_yticklabels([f"{r['id']} {r['name']}" for r in resources], fontsize=8.5)
        ax_bot.set_xlim(0, tmax * 1.03)
        ax_bot.set_xlabel("仿真时间 (min)", fontsize=8.5)
        ax_bot.grid(axis="x", linestyle=":", alpha=0.5)

    anim = FuncAnimation(fig, update, frames=n_frames, interval=int(1000 / fps))
    anim.save(str(out_path), writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out_path
