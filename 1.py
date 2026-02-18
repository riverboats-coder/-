import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt


def battery_voltage_model(soc: np.ndarray, E0: float, K: float, A: float, B: float) -> np.ndarray:
	"""半经验电压-SOC模型：U = E0 - K/SOC + A * exp(B*(SOC-1))

	注意：SOC=0 时存在奇异项，这里用 clip 避免除零。
	"""

	soc = np.asarray(soc, dtype=float)
	soc_safe = np.clip(soc, 1e-6, 1.0)
	return E0 - K / soc_safe + A * np.exp(B * (soc_safe - 1.0))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
	y_true = np.asarray(y_true, dtype=float)
	y_pred = np.asarray(y_pred, dtype=float)
	ss_res = np.sum((y_true - y_pred) ** 2)
	ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
	return 1.0 - ss_res / ss_tot if ss_tot != 0 else float("nan")


def fit_one_dataset(name: str, soc_percent: list[float], voltage: list[float]) -> tuple[np.ndarray, np.ndarray, float]:
	soc = np.array(soc_percent, dtype=float) / 100.0
	u = np.array(voltage, dtype=float)

	# 由于模型含 -K/SOC 项，SOC=0 不适合直接参与拟合（会把 K 推向 0 或导致不稳定）
	mask = soc > 0.0
	soc_fit = soc[mask]
	u_fit = u[mask]

	p0 = np.array([3.7, 0.08, 0.6, 10.0], dtype=float)  # E0, K, A, B
	bounds = (
		[2.5, 0.0, 0.0, 0.0],   # 下界
		[5.0, 2.0, 2.0, 60.0],  # 上界
	)

	popt, pcov = curve_fit(
		battery_voltage_model,
		soc_fit,
		u_fit,
		p0=p0,
		bounds=bounds,
		maxfev=200000,
	)

	u_pred_fit = battery_voltage_model(soc_fit, *popt)
	r2 = r2_score(u_fit, u_pred_fit)

	print(f"\n[{name}] 拟合结果")
	print(f"E0 = {popt[0]:.6f} V")
	print(f"K  = {popt[1]:.6f}")
	print(f"A  = {popt[2]:.6f} V")
	print(f"B  = {popt[3]:.6f}")
	print(f"R² = {r2:.6f}  (拟合点数={soc_fit.size}, 未包含SOC=0点)")

	return soc, u, popt


def plot_dataset(ax, name: str, soc: np.ndarray, u: np.ndarray, popt: np.ndarray):
	ax.scatter(soc, u, label=f"{name} 数据", s=28)
	soc_line = np.linspace(1e-4, 1.0, 400)
	u_line = battery_voltage_model(soc_line, *popt)
	ax.plot(soc_line, u_line, label=f"{name} 拟合")

	ax.set_title(name)
	ax.set_xlabel("SOC (0~1)")
	ax.set_ylabel("U (V)")
	ax.set_ylim(0, 5)
	ax.grid(True, alpha=0.3)
	ax.legend()


def main():
	# 你的表格数据
	soc_percent = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 5, 0]

	ocv_u = [4.20, 4.06, 3.98, 3.92, 3.87, 3.82, 3.79, 3.77, 3.74, 3.68, 3.45, 3.00]
	dis_u = [4.20, 3.97, 3.87, 3.79, 3.73, 3.68, 3.65, 3.62, 3.58, 3.51, 3.42, 3.00]

	soc_ocv, u_ocv, popt_ocv = fit_one_dataset("OCV(开路电压)", soc_percent, ocv_u)
	soc_dis, u_dis, popt_dis = fit_one_dataset("550mA恒流放电", soc_percent, dis_u)

	fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=120)
	plot_dataset(axes[0], "OCV(开路电压)", soc_ocv, u_ocv, popt_ocv)
	plot_dataset(axes[1], "550mA恒流放电", soc_dis, u_dis, popt_dis)

	fig.tight_layout()
	plt.show()


if __name__ == "__main__":
	main()