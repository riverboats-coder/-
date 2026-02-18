import math

import numpy as np
import matplotlib.pyplot as plt


E0 = 3.812638
K = 0.017892
A = 0.405524
B = 3.973008


def voltage_u(soc: float) -> float:
	"""U(SOC) (V)

	按你给的公式：U = E0 - K/SOC + A*exp(B*(SOC-1))
	注意：SOC→0 会发散，所以这里对 SOC 和 U 都做一个“物理截断”。
	"""
	soc = max(1e-4, min(1.0, soc))
	u = E0 - K / soc + A * math.exp(B * (soc - 1.0))
	# 电压不可能无限小/无限大：按你表格大致范围截断到 3.0~4.2
	return max(3.0, min(4.2, u))


def plot_voltage_vs_soc(
	*,
	out_png: str = "voltage_vs_soc.png",
	n_points: int = 1001,
) -> None:
	"""绘制电压随 SOC 变化曲线，纵轴固定 0~5V。"""
	# 兼顾中文显示（不同机器字体不同，按可用性回退）
	plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
	plt.rcParams["axes.unicode_minus"] = False

	soc = np.linspace(0.0, 1.0, int(n_points), dtype=float)
	u = np.array([voltage_u(float(s)) for s in soc], dtype=float)

	fig, ax = plt.subplots(figsize=(9.0, 5.0), dpi=140)
	ax.plot(soc * 100.0, u, linewidth=2.0)
	ax.set_xlabel("SOC (%)")
	ax.set_ylabel("电压 U (V)")
	ax.set_title("电压-SoC 曲线")
	ax.set_xlim(0.0, 100.0)
	ax.set_ylim(0.0, 5.0)
	ax.grid(True, linestyle="--", alpha=0.35)

	fig.savefig(out_png, bbox_inches="tight")
	plt.show()


if __name__ == "__main__":
	plot_voltage_vs_soc()