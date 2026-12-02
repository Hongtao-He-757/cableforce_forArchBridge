# -*- coding: utf-8 -*-
"""模型三维显示（PyVista）。

本模块是 ``CableStayedArchBridge`` 的配套渲染器：它**不直接读 OpenSees 域**，
而是消费 ``bridge._data_for_PyvistaView()`` 已经整理好的三样东西——

``points``
    节点坐标字典：``all_nodes`` / ``fixed_nodes`` / ``unfixed_nodes``，
    可选 ``node_tags``（用于显示节点号）。
``all_data_for_model``
    按单元类型分组的连接表 ``{类型名: [[2, i, j], ...]}``，外加两个保留键：
    ``变形缩放后的节点坐标``（变形后坐标）与 ``颜色缩放（全局）``（位移幅值）。
``colors``
    ``{类型名: 颜色}``。

渲染规则
--------
- 支座节点用浅蓝加粗点、自由节点用红点、其余按单元类型着色；
- 杆系单元以管状线绘制，桁架线宽减半；
- 面/体单元显示边线，半透明；
- 右下角显示缩放系数与节点/单元数量。

快捷键：``a`` 保存视角　``b`` 恢复视角　``m`` 截图
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    import pyvista as pv
except Exception as exc:  # pragma: no cover - 取决于运行环境
    raise ImportError(
        "本模块需要 PyVista 渲染引擎：\n"
        "    pip install pyvista vtk"
    ) from exc

__all__ = ["PyvistaModelDisplay", "RESERVED_KEYS"]


#: ``all_data_for_model`` 中不对应单元连接表的保留键
KEY_DEFORMED = "变形缩放后的节点坐标"
KEY_SCALAR = "颜色缩放（全局）"
RESERVED_KEYS = frozenset({KEY_DEFORMED, KEY_SCALAR})

#: 默认按单元类型覆盖的颜色（桁架醒目、梁统一）
DEFAULT_COLOR_OVERRIDES = {
    "Truss": "#FFD400",
    "ElasticBeam3d": "#2E6BE6",
    "ElasticTimoshenkoBeam3d": "#2E6BE6",
    "Beam3d": "#2E6BE6",
}

COLOR_FIXED = "#CCECFF"
COLOR_UNFIXED = "#E03030"
COLOR_UNDEFORMED = "#C9C9C9"


class PyvistaModelDisplay:
    """把一个已经提取好的模型画出来。

    参数
    ----
    points : dict
        节点坐标字典（见模块说明）。
    all_data_for_model : dict
        单元连接表 + 保留键。
    colors : dict
        单元类型 → 颜色。**本类不会修改传入的字典**。
    alpha : float
        变形缩放系数，仅用于右下角文字。
    point_size, line_width : float
        节点半径与线宽（像素）。
    theme : str
        PyVista 主题。
    show_outline : bool
        是否显示外包框与网格。
    show_text : bool
        是否显示右下角统计文字。
    show_undeformed : bool
        变形视图下是否叠加未变形轮廓。
    node_label : bool
        是否标注节点号（需要 ``points['node_tags']``）。
    color_overrides : dict, optional
        覆盖 ``DEFAULT_COLOR_OVERRIDES``。
    background : tuple
        ``(底部颜色, 顶部颜色)`` 渐变背景。
    save_dir : str, optional
        截图目录；**首次截图时**才创建。默认 ``./for_save_OutputData``。
    """

    def __init__(self, points: Dict[str, object],
                 all_data_for_model: Dict[str, object],
                 colors: Dict[str, str], alpha: float,
                 point_size: float = 8, line_width: float = 3,
                 theme: str = "document", show_outline: bool = False,
                 show_text: bool = True, show_undeformed: bool = False,
                 node_label: bool = False,
                 color_overrides: Optional[Dict[str, str]] = None,
                 background: Sequence[str] = ("#00133A", "white"),
                 save_dir: Optional[str] = None):
        self.points = points
        self.data = all_data_for_model
        self.colors = dict(colors)                     # 不改调用方的字典
        self.alpha = float(alpha)
        self.point_size = point_size
        self.line_width = line_width
        self.show_outline = show_outline
        self.show_text = show_text
        self.show_undeformed = show_undeformed
        self.node_label = node_label

        self._save_dir = Path(save_dir) if save_dir else Path.cwd() / "for_save_OutputData"
        self._using_deformed = KEY_DEFORMED in self.data

        # 调用方给的颜色优先，其次才是默认覆盖
        self._overrides = dict(DEFAULT_COLOR_OVERRIDES)
        if color_overrides:
            self._overrides.update(color_overrides)

        pv.set_plot_theme(theme)
        self.plotter = pv.Plotter(notebook=False)
        self.plotter.set_background(background[0], top=background[1])

        self._original = np.asarray(points.get("all_nodes", []), dtype=float)
        self._current = (np.asarray(self.data[KEY_DEFORMED], dtype=float)
                         if self._using_deformed else self._original)

        self._bind_shortcuts()
        self._add_model()

    # ------------------------------------------------------------------
    # 数据辅助
    # ------------------------------------------------------------------

    def _point_index(self) -> Dict[tuple, int]:
        """坐标 → 在 all_nodes 中的下标（O(n)，替代原来的逐点线性查找）。"""
        return {tuple(c): i for i, c in enumerate(self._original)}

    def _subset(self, key: str) -> np.ndarray:
        """取支座/自由节点在**当前坐标系**下的坐标。"""
        coords = self.points.get(key)
        if coords is None:
            return np.zeros((0, 3))
        coords = np.asarray(coords, dtype=float)
        if not self._using_deformed or coords.size == 0:
            return coords
        index = self._point_index()
        return np.asarray([self._current[index[tuple(c)]]
                           for c in coords if tuple(c) in index])

    def _line_cells(self, cells: Sequence[Sequence[int]]) -> List[List[int]]:
        """筛出「2 节点杆系」连接。"""
        return [list(c) for c in cells
                if len(c) == 3 and int(c[0]) == 2]

    def _face_cells(self, cells: Sequence[Sequence[int]]) -> List[List[int]]:
        """筛出面/体连接，并统一成 PyVista 的 ``[n, i0, i1, ...]`` 格式。

        兼容两种输入：已带节点数前缀（``[3, i, j, k]``）或纯索引列表（``[i, j, k]``）。
        """
        faces = []
        for c in cells:
            c = list(c)
            if len(c) > 2 and int(c[0]) != 2:
                if int(c[0]) == len(c) - 1:      # 已带前缀
                    faces.append(c)
                else:                            # 纯索引
                    faces.append([len(c)] + c)
        return faces

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------

    def _add_model(self) -> None:
        if self.show_undeformed and self._using_deformed:
            self._add_undeformed()
        self._add_nodes()
        self._add_elements()
        if self.show_outline:
            self.plotter.show_bounds(show_zlabels=True, grid="front", all_edges=True)
            self.plotter.show_grid(grid="front", color="lightgray")
        if self.show_text:
            self._add_info_text()
        if self.node_label:
            self._add_node_labels()

    def _add_undeformed(self) -> None:
        """灰色叠加未变形轮廓（只在变形视图下有意义）。"""
        self.plotter.add_mesh(
            pv.PolyData(self._original), color=COLOR_UNDEFORMED,
            point_size=5, opacity=0.8, render_points_as_spheres=True,
            name="undeformed_nodes")
        for name, cells in self.data.items():
            if name in RESERVED_KEYS:
                continue
            lines = self._line_cells(cells)
            if not lines:
                continue
            self.plotter.add_mesh(
                pv.PolyData(self._original, lines=lines),
                color=COLOR_UNDEFORMED, line_width=1, opacity=0.8,
                render_lines_as_tubes=True, name=f"undeformed_{name}")

    def _add_nodes(self) -> None:
        fixed = self._subset("fixed_nodes")
        if fixed.size:
            self.plotter.add_mesh(
                pv.PolyData(fixed), color=COLOR_FIXED,
                point_size=self.point_size + 4, render_points_as_spheres=True)

        unfixed = self._subset("unfixed_nodes")
        if unfixed.size:
            self.plotter.add_mesh(
                pv.PolyData(unfixed), color=COLOR_UNFIXED,
                point_size=self.point_size, render_points_as_spheres=True)

    def _color_of(self, name: str) -> str:
        return self._overrides.get(name, self.colors.get(name, "#888888"))

    def _add_elements(self) -> None:
        for name, cells in self.data.items():
            if name in RESERVED_KEYS or not len(cells):
                continue

            lines = self._line_cells(cells)
            if lines:
                width = self.line_width / 2 if name == "Truss" else self.line_width
                self.plotter.add_mesh(
                    pv.PolyData(self._current, lines=lines),
                    color=self._color_of(name), line_width=width,
                    opacity=0.75, render_lines_as_tubes=True)
                continue

            faces = self._face_cells(cells)
            if faces:
                self.plotter.add_mesh(
                    pv.PolyData(self._current, faces=faces),
                    color=self._color_of(name), opacity=0.75, show_edges=True)

    def _add_info_text(self) -> None:
        num_node = int(self._current.shape[0])
        num_ele = sum(len(v) for k, v in self.data.items() if k not in RESERVED_KEYS)
        text = (f"Scale Factor: {self.alpha:.2f}\n"
                f"Element Number: {num_ele}\n"
                f"Node Number: {num_node}")
        self.plotter.add_text(text, position="lower_right", font_size=11,
                              color="white", font="courier")

    def _add_node_labels(self) -> None:
        tags = self.points.get("node_tags")
        labels = [str(t) for t in tags] if tags is not None else \
                 [str(i) for i in range(self._current.shape[0])]
        if len(labels) != self._current.shape[0]:
            labels = [str(i) for i in range(self._current.shape[0])]
        self.plotter.add_point_labels(self._current, labels, text_color="white",
                                      font_size=10, always_visible=True)

    # ------------------------------------------------------------------
    # 交互
    # ------------------------------------------------------------------

    def _camera_file(self) -> Path:
        return Path.cwd() / "saved_camera.json"

    def _bind_shortcuts(self) -> None:
        self.plotter.add_key_event("a", self.save_camera)
        self.plotter.add_key_event("b", self.restore_camera)
        self.plotter.add_key_event("m", self.save_screenshot)

    def save_camera(self) -> None:
        cam = self.plotter.camera
        state = {
            "position": list(cam.GetPosition()),
            "focal_point": list(cam.GetFocalPoint()),
            "view_up": list(cam.GetViewUp()),
            "distance": cam.GetDistance(),
            "view_angle": cam.GetViewAngle(),
        }
        path = self._camera_file()
        path.write_text(json.dumps(state, indent=4), encoding="utf-8")
        print(f"当前视角已保存：{path}")

    def restore_camera(self) -> None:
        path = self._camera_file()
        if not path.exists():
            print(f"未找到视角文件：{path}")
            return
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"视角文件不是合法 JSON：{path}")
            return
        cam = self.plotter.camera
        cam.SetPosition(state["position"])
        cam.SetFocalPoint(state["focal_point"])
        cam.SetViewUp(state["view_up"])
        cam.SetDistance(state["distance"])
        cam.SetViewAngle(state["view_angle"])
        self.plotter.render()

    def save_screenshot(self) -> Path:
        self._save_dir.mkdir(parents=True, exist_ok=True)
        pattern = re.compile(r"screenshot_(\d+)\.png")
        used = [int(m.group(1)) for f in os.listdir(self._save_dir)
                if (m := pattern.match(f))]
        path = self._save_dir / f"screenshot_{max(used) + 1 if used else 0}.png"
        self.plotter.screenshot(str(path))
        print(f"渲染图已保存到 {path}")
        return path

    # ------------------------------------------------------------------

    def show(self) -> None:
        """打开渲染窗口。"""
        self.plotter.show()

    def close(self) -> None:
        """释放窗口资源。"""
        self.plotter.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
