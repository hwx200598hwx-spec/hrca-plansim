"""算例体检：录入前先跑一遍，别等求解器返回 INFEASIBLE 再猜。

检查四件事：
1) 先后约束图是不是 DAG（有环 = 这个产品物理上装不出来）
2) 每道工序至少有一个能干的资源（capable 里有 true，且工时给了）
3) 引用的区域 / 前置工序是否存在
4) 只存直接前驱（发现传递闭包冗余会提示，不阻断）

用法：
    python -m src.validate cases/GB_single_stage.json
    python -m src.validate cases/*.json          # 批量
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.schema import load_case  # noqa: E402


def toposort(prec: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    """Kahn 算法。返回 (拓扑序, 剩余节点)。剩余非空即有环。"""
    indeg = {n: 0 for n in prec}
    succ: dict[str, list[str]] = collections.defaultdict(list)
    for n, preds in prec.items():
        for p in preds:
            succ[p].append(n)
            indeg[n] += 1
    q = collections.deque([n for n, d in indeg.items() if d == 0])
    order: list[str] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order, [n for n in indeg if n not in set(order)]


def transitive_redundant(prec: dict[str, list[str]]) -> list[tuple[str, str, str]]:
    """找出 A→B、B→C 又显式写了 A→C 的冗余边。"""
    closure: dict[str, set[str]] = {}
    for n in prec:
        seen: set[str] = set()
        stack = list(prec[n])
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            stack.extend(prec.get(u, []))
        closure[n] = seen
    out = []
    for n, preds in prec.items():
        for p in preds:
            # p 的其它前驱里，若存在 q 使得 p 在 q 的闭包里，则 n→p 可能冗余
            for q in preds:
                if q != p and p in closure.get(q, set()):
                    out.append((n, p, q))
    return out


def check(path: str) -> tuple[bool, list[str]]:
    msgs: list[str] = []
    ok = True
    try:
        case = load_case(path)
    except Exception as e:  # noqa: BLE001
        return False, [f"加载失败：{e}"]

    ids = [t.id for t in case.tasks]
    if len(set(ids)) != len(ids):
        ok = False
        msgs.append("✗ 工序编号重复")

    # 1) DAG
    prec: dict[str, list[str]] = {t.id: [] for t in case.tasks}
    for a, b in case.precedence:
        if a not in prec or b not in prec:
            ok = False
            msgs.append(f"✗ 先后约束引用了不存在的工序：{a}→{b}")
            continue
        prec[b].append(a)
    order, rest = toposort(prec)
    if rest:
        ok = False
        msgs.append(f"✗ 先后约束成环，产品装不出来：{'、'.join(sorted(rest))}")
    else:
        msgs.append(f"✓ 约束图是 DAG，合法拓扑序之一：{'→'.join(order[:8])}{'…' if len(order) > 8 else ''}")

    redundant = transitive_redundant(prec)
    if redundant:
        sample = "、".join(f"{a}→{b}（已由 {a}→{c}→{b} 隐含）" for a, b, c in redundant[:3])
        msgs.append(f"! 发现 {len(redundant)} 条传递闭包冗余，建议只存直接前驱：{sample}")

    # 2) 能力与工时
    for t in case.tasks:
        feasible = case.feasible(t.id)
        if not feasible:
            ok = False
            msgs.append(f"✗ 工序 {t.id}「{t.name}」没有任何资源能做（capable 全 false 或工时缺失）")
        for r in feasible:
            if t.duration.get(r) is None:
                ok = False
                msgs.append(f"✗ 工序 {t.id} 声明 {r} 可做，但没给工时")

    # 3) 区域
    zone_ids = set(case.zones)
    for t in case.tasks:
        if t.zone and t.zone not in zone_ids:
            ok = False
            msgs.append(f"✗ 工序 {t.id} 引用了不存在的区域 {t.zone}")

    # 4) 零件 BOM 与工序关联校验（若算例提供了 components）
    if case.components:
        comp_ids = set(case.component_ids)
        used_parts: set[str] = set()
        for t in case.tasks:
            for pid in t.parts:
                if pid not in comp_ids:
                    ok = False
                    msgs.append(f"✗ 工序 {t.id} 引用了 BOM 中不存在的零件 {pid}")
                else:
                    used_parts.add(pid)
        unused = comp_ids - used_parts
        if unused:
            msgs.append(f"! BOM 中有未在任何工序引用的零件：{sorted(unused)}")
        else:
            msgs.append(f"✓ 零件 BOM 完整覆盖：{len(comp_ids)} 类零件均已绑定至装配工序")

    shared = [z for z, v in case.zones.items() if v.get("shared")]
    msgs.append(f"· 区域 {len(zone_ids)} 个，共享区 {shared or '无'}；工序 {len(case.tasks)} 道，资源 {len(case.resource_ids)} 个")
    return ok, msgs


def main(argv: list[str]) -> int:
    paths = argv[1:]
    if not paths:
        paths = [str(p) for p in (ROOT / "cases").glob("*.json")]
    bad = 0
    for p in paths:
        ok, msgs = check(p)
        head = "PASS" if ok else "FAIL"
        print(f"\n[{head}] {Path(p).name}")
        for m in msgs:
            print("   " + m)
        bad += 0 if ok else 1
    print(f"\n合计 {len(paths)} 个算例，失败 {bad} 个。")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
