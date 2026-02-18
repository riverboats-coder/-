import math

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


# =======================
# 3. SOC 时间连续模型（模型主体）
# =======================
# 核心方程：dSOC/dt = - I(t) / C(T)
# 其中 I(t) = P_total(t) / U(SOC)


SCENARIOS_TABLE_MW: dict[str, dict[str, float]] = {
	# Table categories (mW): Screen / Processor(CPU/GPU) / Cellular or Wi-Fi / Audio processing / Base system & misc
	"Scenario 1: Voice Call": {
		"Screen": 0.0,
		"Processor": 46.0,
		"Cellular/Wi-Fi": 488.0,
		"Audio": 58.0,
		"Base+Misc": 0.0,
	},
	"Scenario 2: Heavy Gaming": {
		"Screen": 1545.0,
		"Processor": 1258.0,
		"Cellular/Wi-Fi": 309.0,
		"Audio": 77.0,
		"Base+Misc": 0.0,
	},
	"Scenario 3: Online Video": {
		"Screen": 695.0,
		"Processor": 153.0,
		"Cellular/Wi-Fi": 7.0,
		"Audio": 58.0,
		"Base+Misc": 0.0,
	},
	"Scenario 4: Online Audio": {
		"Screen": 0.0,  # Set to 232.0 if you want “occasional screen-on”
		"Processor": 200.5,
		"Cellular/Wi-Fi": 236.0,
		"Audio": 97.0,
		"Base+Misc": 0.0,
	},
}

# Table total (mW). If sum(categories) differs, we'll put the remainder into P_else (misc).
SCENARIO_TOTAL_MW: dict[str, float] = {
	"Scenario 1: Voice Call": 592.0,
	"Scenario 2: Heavy Gaming": 3189.0,
	"Scenario 3: Online Video": 913.32,
	"Scenario 4: Online Audio": 497.0,
}


def scenario_p_terms_w(scenario_name: str) -> dict[str, float]:
	"""Map table values into the paper's power model terms.

	Paper model:
	P_total = P_scr + P_cpu + P_net + P_GPS + P_BT + P_av + P_else

	Mapping ("reasonable assignment"):
	- Screen -> P_scr
	- Processor -> P_cpu
	- Cellular/Wi-Fi -> P_net
	- Audio -> P_av (we treat audio processing as part of AV block)
	- Base+Misc -> P_else
	- P_GPS/P_BT: not provided by the table, set to 0 here

	If the table total is larger than mapped sum, the remainder is added into P_else
	("misc" bucket), so that P_total matches the stated total.
	"""
	t = SCENARIOS_TABLE_MW[scenario_name]
	P_scr = float(t.get("Screen", 0.0)) * 1e-3
	P_cpu = float(t.get("Processor", 0.0)) * 1e-3
	P_net = float(t.get("Cellular/Wi-Fi", 0.0)) * 1e-3
	P_av = float(t.get("Audio", 0.0)) * 1e-3
	P_else = float(t.get("Base+Misc", 0.0)) * 1e-3
	P_GPS = 0.0
	P_BT = 0.0

	parts_w = {
		"P_scr": P_scr,
		"P_cpu": P_cpu,
		"P_net": P_net,
		"P_GPS": P_GPS,
		"P_BT": P_BT,
		"P_av": P_av,
		"P_else": P_else,
	}

	# Ensure we "use all the power": match stated total by putting remainder into P_else.
	sum_w = float(sum(parts_w.values()))
	total_w = float(SCENARIO_TOTAL_MW.get(scenario_name, sum_w * 1e3)) * 1e-3
	if total_w - sum_w > 1e-9:
		parts_w["P_else"] += (total_w - sum_w)

	return parts_w


def scenario_p_terms_w_table_only(scenario_name: str) -> dict[str, float]:
	"""Same mapping as scenario_p_terms_w, but uses ONLY the 5 table categories.

	This does NOT force the mapped sum to match SCENARIO_TOTAL_MW.
	Useful for plots where you want the five provided parameters to be compared
	without treating the unaccounted remainder as "Base + Misc".
	"""
	t = SCENARIOS_TABLE_MW[scenario_name]
	P_scr = float(t.get("Screen", 0.0)) * 1e-3
	P_cpu = float(t.get("Processor", 0.0)) * 1e-3
	P_net = float(t.get("Cellular/Wi-Fi", 0.0)) * 1e-3
	P_av = float(t.get("Audio", 0.0)) * 1e-3
	P_else = float(t.get("Base+Misc", 0.0)) * 1e-3
	P_GPS = 0.0
	P_BT = 0.0

	return {
		"P_scr": P_scr,
		"P_cpu": P_cpu,
		"P_net": P_net,
		"P_GPS": P_GPS,
		"P_BT": P_BT,
		"P_av": P_av,
		"P_else": P_else,
	}


def power_parts_w(scenario_name: str) -> dict[str, float]:
	"""Return the paper-term power breakdown (W), constant over time."""
	return scenario_p_terms_w(scenario_name)


def power_total_w(scenario_name: str) -> float:
	"""返回某场景整机总功耗(W)。"""
	return float(sum(power_parts_w(scenario_name).values()))


# 你给定的电压模型参数（OCV拟合）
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


def capacity_coulomb(T_k: float) -> float:
	"""C(T) (库仑)

	先写简单版：容量当常数（5Ah）。
	如果你后面要加温度模型，再在这里替换成 C(T) 公式。
	"""
	# 电池总电量：3367 mAh
	C0_ah = 3.367
	return C0_ah * 3600.0


def temperature_k(t_s: float) -> float:
	"""T(t) (K)

	简单版：温度常数 25°C。
	"""
	return 25.0 + 273.15


def simulate_one_scenario(
	scenario_name: str,
	*,
	soc0: float = 1.0,
	dt_s: float = 1.0,
	t_max_s: float = 72 * 3600,
) -> tuple[np.ndarray, np.ndarray, float]:
	"""单个场景独立放电，返回 (t_hours, soc_percent, t_end_s)。"""
	P = power_total_w(scenario_name)  # 常量功耗
	C = capacity_coulomb(temperature_k(0.0))  # 这里温度不变，所以容量常量

	t_list: list[float] = []
	soc_list: list[float] = []

	soc = float(soc0)
	step = 0
	while True:
		t = step * dt_s
		if t > t_max_s:
			return np.array(t_list) / 3600.0, np.array(soc_list) * 100.0, t

		U = voltage_u(soc)
		I = P / U
		dsoc = (I / C) * dt_s

		t_list.append(t)
		soc_list.append(max(0.0, soc))

		soc -= dsoc
		if soc <= 0.0:
			break
		step += 1

	t_end_s = t_list[-1] if t_list else 0.0
	return np.array(t_list) / 3600.0, np.array(soc_list) * 100.0, t_end_s


def simulate_energy_breakdown_percent_of_total(
	scenario_name: str,
	*,
	soc0: float = 1.0,
	dt_s: float = 60.0,
	t_max_s: float = 72 * 3600,
	use_table_only: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray], float]:
	"""累计耗电量占比（按结束时刻的总耗电量归一化到 0~100%）。

	返回：
	- t_hours: 时间（小时）
	- parts_pct: 各功耗项累计耗电占比数组（%），键为 P_scr/P_cpu/P_net/P_av/P_else
	- t_end_s: 放电结束时间（秒）

	说明：
	- 当前模型中功耗分解为常量功率；累计能量随时间线性增长。
	- 以“本次放电结束时的总耗电量”为 100%（即 sum(P_parts)*t_end）。
	"""
	# SOC discharge uses the device total power (may include unaccounted remainder).
	P_soc = power_total_w(scenario_name)

	# Breakdown for the 5 plotted parameters: either table-only (default) or adjusted.
	parts_w = scenario_p_terms_w_table_only(scenario_name) if use_table_only else power_parts_w(scenario_name)
	keys = ["P_scr", "P_cpu", "P_net", "P_av", "P_else"]
	for k in keys:
		parts_w.setdefault(k, 0.0)

	P_breakdown = float(sum(parts_w[k] for k in keys))
	if P_breakdown <= 0.0:
		raise ValueError(f"Scenario '{scenario_name}' has non-positive total power")

	C = capacity_coulomb(temperature_k(0.0))

	t_list: list[float] = []
	energy_j: dict[str, float] = {k: 0.0 for k in keys}
	energy_series_pct: dict[str, list[float]] = {k: [] for k in keys}

	soc = float(soc0)
	step = 0
	while True:
		t = step * dt_s
		if t > t_max_s:
			break

		U = voltage_u(soc)
		I = P_soc / U
		dsoc = (I / C) * dt_s

		# 记录点：先记录当前时刻的累计能量（不含本步增量）
		t_list.append(t)
		for k in keys:
			# 先占位，稍后统一归一化
			energy_series_pct[k].append(energy_j[k])

		# 积分：本时间步消耗的能量
		for k in keys:
			energy_j[k] += float(parts_w[k]) * dt_s

		soc = soc - dsoc
		if soc <= 0.0:
			break
		step += 1

	# 放电结束时间（近似为最后记录点的时间）
	t_end_s = float(t_list[-1]) if t_list else 0.0
	E_total_end_j = P_breakdown * t_end_s if t_end_s > 0 else 1.0

	parts_pct: dict[str, np.ndarray] = {}
	for k in keys:
		arr_j = np.array(energy_series_pct[k], dtype=float)
		parts_pct[k] = (arr_j / E_total_end_j) * 100.0

	return np.array(t_list, dtype=float) / 3600.0, parts_pct, t_end_s


def plot_energy_stack_percent_en(
	scenario_name: str,
	*,
	outfile: str,
	dt_s: float = 60.0,
) -> None:
	"""Plot a stacked area chart of cumulative energy share (0-100%) in English."""
	t_h, parts_pct, t_end_s = simulate_energy_breakdown_percent_of_total(scenario_name, dt_s=dt_s)

	labels = {
		"P_scr": "Screen",
		"P_cpu": "Processor (CPU/GPU)",
		"P_net": "Network (Cellular/Wi-Fi)",
		"P_av": "Audio",
		"P_else": "Base + Misc",
	}
	order = ["P_scr", "P_cpu", "P_net", "P_av", "P_else"]
	stack_data = [parts_pct[k] for k in order]
	stack_labels = [labels[k] for k in order]

	# Colors: bottom dark blue -> top light blue
	cmap = plt.get_cmap("Blues")
	shade_values = np.linspace(0.85, 0.25, len(order))
	stack_colors = [cmap(float(v)) for v in shade_values]

	fig2, ax2 = plt.subplots(figsize=(10.5, 5.8), dpi=120)
	ax2.set_facecolor("#f7f9fc")
	ax2.stackplot(
		t_h,
		stack_data,
		labels=stack_labels,
		colors=stack_colors,
		alpha=0.98,
		edgecolor="white",
		linewidth=0.8,
	)
	ax2.set_xlim(0, float(t_h[-1]) if t_h.size else 0.0)
	ax2.set_ylim(0, 100)
	ax2.set_xlabel("Time (hours)")
	ax2.set_ylabel("Cumulative energy share (%)")
	ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=100))
	ax2.grid(True, which="major", alpha=0.22, linestyle="--")
	ax2.spines["top"].set_visible(False)
	ax2.spines["right"].set_visible(False)
	ax2.legend(loc="upper left", fontsize=9, frameon=True, framealpha=0.85)

	# Make title compact: strip the leading "Scenario N: " if present.
	title_name = scenario_name.split(": ", 1)[-1]
	ax2.set_title(
		f"{title_name}: Cumulative Energy Share by Component (total life≈{t_end_s/3600.0:.2f} h)"
	)
	fig2.tight_layout()
	fig2.savefig(outfile, bbox_inches="tight")
	plt.show()


def main() -> None:
	# Prefer an English-capable font
	plt.rcParams["font.sans-serif"] = [
		"SimHei",
		"Microsoft YaHei",
		"DejaVu Sans",
		"Arial",
		"Liberation Sans",
	]
	plt.rcParams["axes.unicode_minus"] = False

	print("=== 4 Scenarios: SOC vs Time ===")
	print("Battery capacity: 3367 mAh")
	print(f"Voltage params: E0={E0}, K={K}, A={A}, B={B}")

	fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=120)
	max_t = 0.0

	for name in SCENARIOS_TABLE_MW.keys():
		parts_table = SCENARIOS_TABLE_MW[name]
		parts_sum_mw = float(sum(parts_table.values()))
		total_mw = float(SCENARIO_TOTAL_MW.get(name, parts_sum_mw))
		if abs(parts_sum_mw - total_mw) >= 1e-6:
			print(f"[INFO] {name}: table parts sum={parts_sum_mw:.0f} mW, stated total={total_mw:.0f} mW -> remainder goes to P_else")
		P_mw = total_mw
		t_h, soc_pct, t_end_s = simulate_one_scenario(name, dt_s=1.0)
		max_t = max(max_t, float(t_h[-1]) if t_h.size else 0.0)
		ax.plot(t_h, soc_pct, linewidth=2.0, label=f"{name} (P≈{P_mw:.0f} mW, life≈{t_end_s/3600.0:.2f} h)")
		print(f"{name}: P≈{P_mw:.0f} mW, predicted life≈{t_end_s/3600.0:.2f} h")

	ax.set_xlabel("Time (hours)")
	ax.set_ylabel("SOC (%)")
	ax.set_ylim(0, 100)
	ax.set_xlim(0, max_t)
	ax.grid(True, alpha=0.25)
	ax.legend(fontsize=9)
	fig.suptitle("SOC vs Time (4 Independent Discharge Scenarios)")
	fig.tight_layout()
	fig.savefig("soc_4_scenarios_en.png", bbox_inches="tight")
	plt.show()

	# =======================
	# Stacked area charts (English): cumulative energy share (0-100%)
	# =======================
	plot_energy_stack_percent_en(
		"Scenario 2: Heavy Gaming",
		outfile="heavy_gaming_energy_stack_percent_en.png",
		dt_s=60.0,
	)
	plot_energy_stack_percent_en(
		"Scenario 4: Online Audio",
		outfile="online_audio_energy_stack_percent_en.png",
		dt_s=60.0,
	)


if __name__ == "__main__":
	main()

