"""
PyQt5 desktop UI for exploring UFM-inspired fracture interactions.

Launch with ``python -m src.ufm_ui``. The interface allows engineers to
configure hydraulic fracturing parameters, generate synthetic natural fracture
sets, and evaluate probable interaction modes (activation, crossing, turning,
attenuation) using the simplified model in ``ufm_model``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import List

import matplotlib
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5 import QtCore, QtGui, QtWidgets

from .ufm_model import (
    NaturalFracture,
    SimulationParameters,
    generate_fracture_set,
    simulate_fracturing,
)

matplotlib.use("Agg")


@dataclass
class FractureGenerationConfig:
    count: int
    spacing: float
    orientation: float
    orientation_std: float
    min_length: float
    max_length: float
    aperture: float


class FractureCanvas(FigureCanvas):
    """Matplotlib canvas to visualize fractures and interaction modes."""

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(5, 4), tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self.ax = self.fig.add_subplot(111)

    def plot_fractures(self, fractures: List[NaturalFracture], interactions=None, stage_length: float = 300.0):
        self.ax.clear()
        self.ax.axhline(0, color="black", linestyle="--", linewidth=1.0, label="Hydraulic fracture")
        colors = {
            "activate": "tab:green",
            "cross": "tab:blue",
            "turn": "tab:orange",
            "damped": "tab:red",
        }
        for idx, frac in enumerate(fractures):
            half_len = frac.length * 0.5
            dx = half_len * QtCore.qCos(QtCore.qDegreesToRadians(frac.orientation))
            dy = half_len * QtCore.qSin(QtCore.qDegreesToRadians(frac.orientation))
            color = "gray"
            label = None
            if interactions:
                mode = interactions[idx].mode
                color = colors.get(mode, "gray")
                label = f"F{idx+1} ({mode})"
            x0, x1 = frac.center - dx, frac.center + dx
            y0, y1 = -dy, dy
            self.ax.plot([x0, x1], [y0, y1], color=color, linewidth=2.0, label=label)
        self.ax.set_xlim(0, max(stage_length, 1))
        self.ax.set_ylim(-max(50, stage_length * 0.1), max(50, stage_length * 0.1))
        self.ax.set_xlabel("Distance along stage (m)")
        self.ax.set_ylabel("Offset (m)")
        self.ax.legend(loc="upper right", fontsize="small")
        self.ax.grid(True, linestyle=":", alpha=0.6)
        self.draw_idle()


class UFMWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("UFM 压裂模拟桌面工具")
        self.fractures: List[NaturalFracture] = []
        self._build_ui()

    # UI construction helpers
    def _build_ui(self):
        container = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout()
        container.setLayout(layout)

        layout.addLayout(self._build_parameter_form())
        layout.addLayout(self._build_generation_controls())
        layout.addLayout(self._build_actions())

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["位置 (m)", "走向 (°)", "长度 (m)", "缝宽 (mm)", "模式", "激活指数", "转向 (°)"]
        )
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)

        self.canvas = FractureCanvas()
        splitter.addWidget(self.table)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 5)
        layout.addWidget(splitter)

        self.status = QtWidgets.QStatusBar()
        self.setStatusBar(self.status)
        self.setCentralWidget(container)

    def _build_parameter_form(self):
        form = QtWidgets.QFormLayout()
        self.stage_length = self._spinbox(10, 1200, 300, 10)
        self.injection_rate = self._spinbox(1, 40, 12, 0.5)
        self.viscosity = self._spinbox(0.1, 50, 2.5, 0.1)
        self.net_pressure = self._spinbox(0.5, 25, 8, 0.5)
        self.toughness = self._spinbox(0.1, 10, 1.0, 0.1)
        self.stress_anisotropy = self._spinbox(0.1, 15, 3.0, 0.2)
        self.fluid_efficiency = self._double_spinbox(0.05, 0.9, 0.35, 0.01)

        form.addRow("段长 (m)", self.stage_length)
        form.addRow("排量 (m³/min)", self.injection_rate)
        form.addRow("黏度 (cP)", self.viscosity)
        form.addRow("净压 (MPa)", self.net_pressure)
        form.addRow("断裂韧性 (MPa·m^0.5)", self.toughness)
        form.addRow("应力差 (MPa)", self.stress_anisotropy)
        form.addRow("液体效率", self.fluid_efficiency)
        return form

    def _build_generation_controls(self):
        group = QtWidgets.QGroupBox("天然裂缝生成")
        layout = QtWidgets.QGridLayout()
        self.frac_count = self._spinbox(1, 50, 8, 1)
        self.frac_spacing = self._spinbox(5, 200, 50, 5)
        self.frac_orientation = self._spinbox(-90, 90, 60, 1)
        self.frac_orientation_std = self._spinbox(0, 60, 8, 0.5)
        self.frac_min_length = self._spinbox(5, 200, 30, 1)
        self.frac_max_length = self._spinbox(5, 300, 70, 1)
        self.frac_aperture = self._spinbox(0.1, 10, 2.0, 0.1)

        layout.addWidget(QtWidgets.QLabel("数量"), 0, 0)
        layout.addWidget(self.frac_count, 0, 1)
        layout.addWidget(QtWidgets.QLabel("间距 (m)"), 0, 2)
        layout.addWidget(self.frac_spacing, 0, 3)

        layout.addWidget(QtWidgets.QLabel("平均走向 (°)"), 1, 0)
        layout.addWidget(self.frac_orientation, 1, 1)
        layout.addWidget(QtWidgets.QLabel("走向标准差"), 1, 2)
        layout.addWidget(self.frac_orientation_std, 1, 3)

        layout.addWidget(QtWidgets.QLabel("最小长度 (m)"), 2, 0)
        layout.addWidget(self.frac_min_length, 2, 1)
        layout.addWidget(QtWidgets.QLabel("最大长度 (m)"), 2, 2)
        layout.addWidget(self.frac_max_length, 2, 3)

        layout.addWidget(QtWidgets.QLabel("裂缝缝宽 (mm)"), 3, 0)
        layout.addWidget(self.frac_aperture, 3, 1)

        group.setLayout(layout)
        return group

    def _build_actions(self):
        layout = QtWidgets.QHBoxLayout()
        self.generate_btn = QtWidgets.QPushButton("生成天然裂缝")
        self.simulate_btn = QtWidgets.QPushButton("运行模拟")
        self.generate_btn.clicked.connect(self._handle_generate)
        self.simulate_btn.clicked.connect(self._handle_simulate)
        layout.addWidget(self.generate_btn)
        layout.addWidget(self.simulate_btn)
        layout.addStretch()
        return layout

    def _spinbox(self, minimum, maximum, value, step):
        box = QtWidgets.QDoubleSpinBox()
        box.setRange(minimum, maximum)
        box.setValue(value)
        box.setSingleStep(step)
        box.setDecimals(2)
        return box

    def _double_spinbox(self, minimum, maximum, value, step):
        box = QtWidgets.QDoubleSpinBox()
        box.setRange(minimum, maximum)
        box.setValue(value)
        box.setSingleStep(step)
        box.setDecimals(2)
        return box

    # Event handlers
    def _handle_generate(self):
        config = FractureGenerationConfig(
            count=int(self.frac_count.value()),
            spacing=float(self.frac_spacing.value()),
            orientation=float(self.frac_orientation.value()),
            orientation_std=float(self.frac_orientation_std.value()),
            min_length=float(self.frac_min_length.value()),
            max_length=float(self.frac_max_length.value()),
            aperture=float(self.frac_aperture.value()),
        )
        self.fractures = generate_fracture_set(
            count=config.count,
            spacing=config.spacing,
            stage_length=float(self.stage_length.value()),
            orientation_deg=config.orientation,
            orientation_std=config.orientation_std,
            min_length=config.min_length,
            max_length=config.max_length,
            aperture=config.aperture,
        )
        self._populate_table()
        self.canvas.plot_fractures(self.fractures, stage_length=float(self.stage_length.value()))
        self.status.showMessage(f"生成 {len(self.fractures)} 条天然裂缝", 4000)

    def _handle_simulate(self):
        if not self.fractures:
            QtWidgets.QMessageBox.warning(self, "缺少裂缝", "请先生成天然裂缝。")
            return
        params = SimulationParameters(
            stage_length=float(self.stage_length.value()),
            injection_rate=float(self.injection_rate.value()),
            viscosity=float(self.viscosity.value()),
            net_pressure=float(self.net_pressure.value()),
            toughness=float(self.toughness.value()),
            stress_anisotropy=float(self.stress_anisotropy.value()),
            fluid_efficiency=float(self.fluid_efficiency.value()),
        )
        result = simulate_fracturing(params, self.fractures)
        self._populate_table(result.interactions)
        self.canvas.plot_fractures(
            self.fractures,
            interactions=result.interactions,
            stage_length=params.stage_length,
        )
        self.status.showMessage(
            f"模拟完成，段长推进到 {result.propagated_length:.1f} m", 5000
        )

    # Table helpers
    def _populate_table(self, interactions: List = None):
        self.table.setRowCount(len(self.fractures))
        for row, fracture in enumerate(self.fractures):
            self.table.setItem(row, 0, QtWidgets.QTableWidgetItem(f"{fracture.center:.1f}"))
            self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(f"{fracture.orientation:.1f}"))
            self.table.setItem(row, 2, QtWidgets.QTableWidgetItem(f"{fracture.length:.1f}"))
            self.table.setItem(row, 3, QtWidgets.QTableWidgetItem(f"{fracture.aperture:.2f}"))
            if interactions:
                interaction = interactions[row]
                self.table.setItem(row, 4, QtWidgets.QTableWidgetItem(interaction.mode))
                self.table.setItem(row, 5, QtWidgets.QTableWidgetItem(f"{interaction.activation_index:.2f}"))
                self.table.setItem(row, 6, QtWidgets.QTableWidgetItem(f"{interaction.turning_angle:.1f}"))
            else:
                self.table.setItem(row, 4, QtWidgets.QTableWidgetItem("-"))
                self.table.setItem(row, 5, QtWidgets.QTableWidgetItem("-"))
                self.table.setItem(row, 6, QtWidgets.QTableWidgetItem("-"))
        self.table.resizeRowsToContents()


def main():
    app = QtWidgets.QApplication(sys.argv)
    font = QtGui.QFont("Microsoft YaHei", 9)
    app.setFont(font)
    window = UFMWindow()
    window.resize(1200, 700)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
