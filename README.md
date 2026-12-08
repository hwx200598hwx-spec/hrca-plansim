# HRCA-PlanSim：面向人机协作装配的智能任务规划与仿真系统

> 规划—仿真联合验证平台 V1.0｜约束规划（CP-SAT）+ 元启发式（GA / NSGA-II）+ SimPy 离散事件仿真

## 1. 功能概览
- **产品结构与任务能力建模**：支持零件清单（BOM）与工序绑定、优先约束有向无环图（DAG）防呆体检、人机能力异构掩码、人因疲劳评分及共享工作区机器人安全降速。
- **分配与顺序联合优化**：
  - 中小规模精确求解：基于 OR-Tools CP-SAT 可选区间模型（`SCALE = 10`）；
  - 中大规模与“以人为本”双目标进化：单目标遗传算法（GA）与工期—人因双目标 NSGA-II，输出帕累托前沿与折中推荐拐点；
  - 内置对比基线：贪心列表调度（只看设备 / 安全版）、随机搜索、RPW 线平衡式分配、两阶段分离式求解。
- **SimPy 离散事件仿真与 2D 虚拟工位回放**：
  - 两级物理互斥锁（资源锁 + 共享区安全锁）事件驱动回放，规划—仿真工期对账偏差 `< 1%`；
  - 内嵌 60fps 交互式 2D 俯视工位动态回放播放器，支持导出 `.gif` 动画与 `.csv` 离散事件流。

## 2. 本地运行
```bash
pip install -r requirements.txt
streamlit run app.py
```

命令行批测：
```bash
python run.py --case cases/GB_single_stage.json --pareto
python tools/sim_verify.py
python tools/baseline_bench.py
python tools/sensitivity.py
python tools/ga_human_centric_exp.py
```

## 3. Streamlit Community Cloud 公网部署
本目录已内置 `requirements.txt`、`packages.txt`（Linux 中文字体包）与 `.streamlit/config.toml`：
1. 将本目录推送至 GitHub 仓库；
2. 访问 https://share.streamlit.io ，点击 **Create app**；
3. 选择该仓库，分支选 `main`，**Main file path** 填 `app.py`，点击 **Deploy** 即可生成永久公网链接。

> 数据说明：内置单级/二级圆柱齿轮减速器案例工时参数为自设 / 公开 MOD 法定额与文献量级（待实测标定）；算法求解耗时与仿真对账结果均为实测值。
