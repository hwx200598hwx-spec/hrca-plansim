# -*- coding: utf-8 -*-
"""案例数据结构与加载（对应文档 02 第 1 节）。"""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Task:
    id: str
    name: str
    zone: str
    duration: dict          # {resource_id: minutes}
    capable: dict           # {resource_id: bool}
    ergonomic_load: int = 0
    tool: str = ""
    pose: list | None = None
    parts: list = field(default_factory=list)   # 关联零件 ID 列表（BOM 映射）


@dataclass
class Case:
    case_id: str
    name: str
    resources: list
    zones: dict
    tasks: list
    precedence: list
    source: str = ""
    unit: str = "min"
    components: list = field(default_factory=list)  # 产品 BOM 零件清单（向后兼容）
    _idx: dict = field(default_factory=dict, repr=False)
    _comp_idx: dict = field(default_factory=dict, repr=False)

    # ---------------------------------------------------------- 查询辅助
    def __post_init__(self):
        self._idx = {t.id: t for t in self.tasks}
        self._comp_idx = {c["id"]: c for c in self.components if "id" in c}

    @property
    def component_ids(self) -> list[str]:
        return [c["id"] for c in self.components if "id" in c]

    def component(self, cid: str) -> dict:
        return self._comp_idx[cid]

    @property
    def task_ids(self):
        return [t.id for t in self.tasks]

    @property
    def resource_ids(self):
        return [r["id"] for r in self.resources]

    def task(self, tid: str) -> Task:
        return self._idx[tid]

    def is_human(self, rid: str) -> bool:
        return self._res(rid)["type"] == "human"

    def _res(self, rid: str) -> dict:
        for r in self.resources:
            if r["id"] == rid:
                return r
        raise KeyError(rid)

    def feasible(self, tid: str) -> list:
        t = self.task(tid)
        return [r for r in self.resource_ids
                if t.capable.get(r, False) and r in t.duration]

    def is_shared(self, zone_id: str) -> bool:
        return bool(self.zones.get(zone_id, {}).get("shared", False))

    def duration(self, tid: str, rid: str) -> float:
        """实际耗时（分钟）：共享区里的机器人作业要按安全系数降速。"""
        t = self.task(tid)
        if rid not in t.duration:
            return float("inf")
        d = float(t.duration[rid])
        if not self.is_human(rid) and self.is_shared(t.zone):
            f = float(self.zones[t.zone].get("robot_speed_factor", 1.0))
            d = d / max(f, 0.1)
        return d


def load_case(path: str | Path) -> Case:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    zones = {z["id"]: z for z in data.get("zones", [])}
    tasks = [
        Task(id=t["id"], name=t.get("name", t["id"]), zone=t.get("zone", ""),
             duration=t.get("duration", {}), capable=t.get("capable", {}),
             ergonomic_load=int(t.get("ergonomic_load", 0)),
             tool=t.get("tool", ""), pose=t.get("pose"),
             parts=list(t.get("parts", [])))
        for t in data["tasks"]
    ]
    case = Case(
        case_id=data["case_id"], name=data.get("name", data["case_id"]),
        resources=data["resources"], zones=zones, tasks=tasks,
        precedence=[tuple(p) for p in data.get("precedence", [])],
        source=data.get("source", ""), unit=data.get("unit", "min"),
        components=list(data.get("components", [])),
    )
    _validate(case)
    return case


def _validate(case: Case) -> None:
    ids = set(case.task_ids)
    for a, b in case.precedence:
        if a not in ids or b not in ids:
            raise ValueError(f"优先约束引用了不存在的工序: {a}->{b}")
    for t in case.tasks:
        if not case.feasible(t.id):
            raise ValueError(f"工序 {t.id} 没有任何可行资源（检查 capable/duration）")
    if case.components:
        comp_ids = set(case.component_ids)
        for t in case.tasks:
            for pid in t.parts:
                if pid not in comp_ids:
                    raise ValueError(f"工序 {t.id} 引用了 BOM 中不存在的零件: {pid}")
