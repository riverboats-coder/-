import math
import os

import numpy as np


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
		"Cellular/Wi-Fi": 656.0,
		"GPS": 0.0,
		"BT": 0.0,
		"Audio": 58.0,
		"Base+Misc": 35.0,
	},
	"Scenario 2: Heavy Gaming": {
		"Screen": 1467.0,
		"Processor": 1158.0,
		"Cellular/Wi-Fi": 309.0,
		"GPS": 0.0,
		"BT": 0.0,
		"Audio": 77.0,
		"Base+Misc": 77.0,
	},
	"Scenario 3: Video": {
		"Screen": 695.0,
		"Processor": 193.0,
		"Cellular/Wi-Fi": 232.0,
		"GPS": 0.0,
		"BT": 0.0,
		"Audio": 58.0,
		"Base+Misc": 97.0,
	},
	"Scenario 4: Online Audio": {
		"Screen": 0.0,  # Set to 232.0 if you want “occasional screen-on”
		"Processor": 227.0,
		"Cellular/Wi-Fi": 77.0,
		"GPS": 0.0,
		"BT": 0.0,
		"Audio": 197.0,
		"Base+Misc": 39.0,
	},
	"Scenario 5: GPS": {
		# A reasonable starting guess for phone GPS navigation (will be calibrated to 8h)
		"Screen": 700.0,
		"Processor": 350.0,
		"Cellular/Wi-Fi": 200.0,
		"GPS": 250.0,
		"BT": 0.0,
		"Audio": 0.0,
		"Base+Misc": 53.0,
	},
}

# Table total (mW). If sum(categories) differs, we'll put the remainder into P_else (misc).
SCENARIO_TOTAL_MW: dict[str, float] = {
	"Scenario 1: Voice Call": 795.0,
	"Scenario 2: Heavy Gaming": 3088.0,
	"Scenario 3: Video": 1275.0,
	"Scenario 4: Online Audio": 529.0,
	"Scenario 5: GPS": 1600.0,
}


# Real-world time-to-empty (hours)
REAL_TIME_TO_EMPTY_H: dict[str, float] = {
	"Scenario 1: Voice Call": 22.44,
	"Scenario 2: Heavy Gaming": 5.15,
	"Scenario 3: Video": 14.53,
	"Scenario 4: Online Audio": 24.32,
	"Scenario 5: GPS": 8.0,
}


# Set to True only if you want to force-fit power params to the measured values.
CALIBRATE_TO_REAL = False

# Entry behavior for this script.
# - "gaming_temp": plot time-to-empty vs temperature for heavy gaming
# - "cap_temp": plot effective capacity vs temperature
# - "table": print predicted vs measured table
# - "sequence_4h": plot SOC for 1h each (Voice Call -> Heavy Gaming -> Video -> GPS)
RUN_MODE = "sequence_4h"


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

	Note:
	- We DO NOT force the components to match any stated total by filling P_else.
	- Per requirement, P_else is set to 0 in computation; small mismatch is allowed.
	"""
	t = SCENARIOS_TABLE_MW[scenario_name]
	P_scr = float(t.get("Screen", 0.0)) * 1e-3
	P_cpu = float(t.get("Processor", 0.0)) * 1e-3
	P_net = float(t.get("Cellular/Wi-Fi", 0.0)) * 1e-3
	P_av = float(t.get("Audio", 0.0)) * 1e-3
	P_else = 0.0
	P_GPS = float(t.get("GPS", 0.0)) * 1e-3
	P_BT = float(t.get("BT", 0.0)) * 1e-3

	parts_w = {
		"P_scr": P_scr,
		"P_cpu": P_cpu,
		"P_net": P_net,
		"P_GPS": P_GPS,
		"P_BT": P_BT,
		"P_av": P_av,
		"P_else": P_else,
	}

	return parts_w


def scenario_total_mw_from_parts(scenario_name: str) -> float:
	"""Compute total power (mW) directly from component table.

	P_else is excluded (forced 0 in the model).
	"""
	t = SCENARIOS_TABLE_MW[scenario_name]
	return float(sum(v for k, v in t.items() if k != "Base+Misc"))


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


IPHONE_15_NOMINAL_CAPACITY_MAH = 3349  # iPhone 15 (base) rated capacity

# Arrhenius-type capacity model parameters
R_GAS = 8.314  # J/(mol·K)
EA_OVER_R_K = 1900.0  # K (Ea/R)
ETA_AGE = 0.95

# Parameter fitting target: C(-10°C) ≈ 70% of C(25°C)
T_REF_K = 298.15  # 25°C
T_LOW_K = 263.15  # -10°C
TARGET_CAP_RATIO_AT_LOW = 0.70

_e_ref = math.exp(-EA_OVER_R_K / T_REF_K)
_e_low = math.exp(-EA_OVER_R_K / T_LOW_K)
B0 = (1.0 - TARGET_CAP_RATIO_AT_LOW) / max(1e-12, (_e_ref - _e_low))
A0 = 1.0 - B0 * _e_ref


def capacity_coulomb(T_k: float) -> float:
	"""C(T) (Coulomb), Arrhenius-type effective capacity with aging factor.

	Model (as requested):
		C(T) = (B0 * exp(-(Ea/R)/T) + A0) * C0 * η_age

	A0/B0 are chosen so that g(25°C)=1.0 and g(-10°C)≈0.70.
	"""
	T_k = float(T_k)
	T_k = max(1.0, T_k)
	C0_ah = float(IPHONE_15_NOMINAL_CAPACITY_MAH) / 1000.0
	g_t = float(B0 * math.exp(-EA_OVER_R_K / T_k) + A0)
	g_t = max(0.0, g_t)
	return C0_ah * 3600.0 * g_t * float(ETA_AGE)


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

	t_list: list[float] = []
	soc_list: list[float] = []

	soc = float(soc0)
	step = 0
	while True:
		t = step * dt_s
		if t > t_max_s:
			return np.array(t_list) / 3600.0, np.array(soc_list) * 100.0, t

		# C(t) = C(T(t))
		C = capacity_coulomb(temperature_k(t))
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


def simulate_one_scenario_at_temp(
	scenario_name: str,
	*,
	temp_k: float,
	soc0: float = 1.0,
	dt_s: float = 1.0,
	t_max_s: float = 72 * 3600,
) -> tuple[np.ndarray, np.ndarray, float]:
	"""Simulate discharge under a constant battery temperature (K)."""
	P = power_total_w(scenario_name)  # constant power (W)
	C = capacity_coulomb(float(temp_k))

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


def _scale_scenario_power_in_place(scenario_name: str, scale: float) -> None:
	"""Scale one scenario's component powers and total power in-place."""
	if scale <= 0:
		return
	for k in list(SCENARIOS_TABLE_MW[scenario_name].keys()):
		SCENARIOS_TABLE_MW[scenario_name][k] = float(SCENARIOS_TABLE_MW[scenario_name][k]) * float(scale)


def calibrate_power_parameters_to_real_time(*, n_passes: int = 2) -> None:
	"""Calibrate scenario power parameters so predicted time matches real time.

	We use a fast proportional update:
		P_new = P_old * (t_pred / t_real)
	This is very close because time-to-empty is approximately inversely
	proportional to power under this model.
	"""
	for _ in range(int(n_passes)):
		for name, t_real_h in REAL_TIME_TO_EMPTY_H.items():
			_, _, t_end_s = simulate_one_scenario(name, soc0=1.0, dt_s=1.0, t_max_s=200 * 3600)
			t_pred_h = float(t_end_s) / 3600.0
			if t_real_h <= 0 or t_pred_h <= 0:
				continue
			scale = t_pred_h / float(t_real_h)
			_scale_scenario_power_in_place(name, scale)


def print_time_to_empty_table() -> None:
	"""Print predicted vs measured time-to-empty (no plotting)."""
	scenario_names = [
		"Scenario 1: Voice Call",
		"Scenario 2: Heavy Gaming",
		"Scenario 3: Video",
		"Scenario 4: Online Audio",
		"Scenario 5: GPS",
	]
	print(f"CALIBRATE_TO_REAL={CALIBRATE_TO_REAL}")
	print("Scenario | Pred(h) | Real(h) | Power(mW)")
	print("-" * 46)
	for name in scenario_names:
		_, _, t_end_s = simulate_one_scenario(name, soc0=1.0, dt_s=1.0, t_max_s=200 * 3600)
		pred_h = float(t_end_s) / 3600.0
		real_h = float(REAL_TIME_TO_EMPTY_H.get(name, float("nan")))
		p_mw = float(scenario_total_mw_from_parts(name))
		print(f"{name} | {pred_h:6.2f} | {real_h:6.2f} | {p_mw:8.0f}")


def plot_gaming_time_to_empty_vs_temperature() -> None:
	"""Plot time-to-empty vs temperature for the heavy gaming scenario."""
	import matplotlib.pyplot as plt

	plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]
	plt.rcParams["axes.unicode_minus"] = False

	scenario = "Scenario 2: Heavy Gaming"
	temps_c = np.arange(-10.0, 45.0, 5.0, dtype=float)
	temps_k = temps_c + 273.15

	life_h = np.empty_like(temps_c, dtype=float)
	for idx, T_k in enumerate(temps_k):
		_, _, t_end_s = simulate_one_scenario_at_temp(scenario, temp_k=float(T_k), soc0=1.0, dt_s=1.0, t_max_s=200 * 3600)
		life_h[idx] = float(t_end_s) / 3600.0

	fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=140)
	ax.plot(temps_c, life_h, marker="o", linewidth=2.2)
	ax.set_xlabel("Battery Temperature (°C)")
	ax.set_ylabel("Time to Empty (hours)")
	ax.set_title("Heavy Gaming: Time to Empty vs Temperature")
	ax.grid(True, linestyle="--", alpha=0.3)

	out_path = os.path.join(os.path.dirname(__file__), "gaming_time_to_empty_vs_temperature.png")
	fig.tight_layout()
	fig.savefig(out_path, bbox_inches="tight")
	plt.show()


def plot_effective_capacity_vs_temperature() -> None:
	"""Plot effective capacity C(T) vs temperature.

	Y-axis uses mAh computed from C(T) (Coulomb).
	"""
	import matplotlib.pyplot as plt

	plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]
	plt.rcParams["axes.unicode_minus"] = False

	temps_c = np.arange(-10.0, 45.0, 5.0, dtype=float)
	temps_k = temps_c + 273.15

	cap_coulomb = np.array([capacity_coulomb(float(Tk)) for Tk in temps_k], dtype=float)
	cap_ah = cap_coulomb / 3600.0
	cap_mah = cap_ah * 1000.0

	fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=140)
	ax.plot(temps_c, cap_mah, marker="o", linewidth=2.2)
	ax.set_xlabel("Battery Temperature (°C)")
	ax.set_ylabel("Effective Capacity (mAh)")
	ax.set_title("Effective Capacity vs Temperature (Arrhenius-type)")
	ax.grid(True, linestyle="--", alpha=0.3)

	# Reference line at 25°C (by construction: g(25°C)=1)
	ref_mah = float(IPHONE_15_NOMINAL_CAPACITY_MAH) * float(ETA_AGE)
	ax.axhline(
		ref_mah,
		linestyle=":",
		linewidth=1.6,
		alpha=0.6,
		label=f"C(25°C) = {ref_mah:.0f} mAh",
	)
	ax.legend()

	out_path = os.path.join(os.path.dirname(__file__), "effective_capacity_vs_temperature.png")
	fig.tight_layout()
	fig.savefig(out_path, bbox_inches="tight")
	plt.show()

def plot_sequence_soc_4h() -> None:
    """Plot SOC over time for sequential scenarios, 2 cycles for 8 hours total."""
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 原始序列
    sequence = [
        "Scenario 1: Voice Call",
        "Scenario 2: Heavy Gaming",
        "Scenario 3: Video",
        "Scenario 5: GPS",
    ]
    labels = ["Voice Call", "Heavy Gaming", "Online Video", "GPS"]
    
    # 将序列重复两次，共8小时
    sequence_8h = sequence * 2

    dt_s = 1.0
    segment_s = 3600.0  # 每个场景1小时

    t_list: list[float] = []
    soc_list: list[float] = []

    soc = 1.0
    global_step = 0
    for i, scenario_name in enumerate(sequence_8h):
        P = power_total_w(scenario_name)
        steps = int(segment_s / dt_s)
        for _ in range(steps):
            t = global_step * dt_s
            C = capacity_coulomb(temperature_k(t))
            U = voltage_u(soc)
            I = P / U
            dsoc = (I / C) * dt_s

            t_list.append(t)
            soc_list.append(max(0.0, soc))

            soc -= dsoc
            global_step += 1
            if soc <= 0.0:
                break
        if soc <= 0.0:
            break

    t_hours = np.array(t_list, dtype=float) / 3600.0
    soc_percent = np.array(soc_list, dtype=float) * 100.0

    fig, ax = plt.subplots(figsize=(12, 7), dpi=140)
    ax.plot(t_hours, soc_percent, linewidth=2.2)
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("SOC (%)")
    ax.set_title("SOC over 8 Hours: Two cycles of (Voice Call → Heavy Gaming → Online Video → GPS)")
    ax.grid(True, linestyle="--", alpha=0.3)

    # 标记4小时分界线
    ax.axvline(4, linestyle="--", linewidth=1.5, alpha=0.7, color='red')
    
    # 标记每个场景
    for i in range(len(labels)):
        # 第一个循环的标签
        ax.text(i + 0.5, 95, labels[i], ha="center", va="top", fontsize=9)
        # 第二个循环的标签
        ax.text(i + 4.5, 90, f"{labels[i]} (2nd)", ha="center", va="top", fontsize=9)

    out_path = os.path.join(os.path.dirname(__file__), "soc_sequence_8h.png")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.show()

def main() -> None:
	if CALIBRATE_TO_REAL:
		calibrate_power_parameters_to_real_time(n_passes=2)
	if RUN_MODE == "gaming_temp":
		plot_gaming_time_to_empty_vs_temperature()
	elif RUN_MODE == "cap_temp":
		plot_effective_capacity_vs_temperature()
	elif RUN_MODE == "sequence_4h":
		plot_sequence_soc_4h()
	else:
		print_time_to_empty_table()


if __name__ == "__main__":
	main()

