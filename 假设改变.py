import math
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置字体
rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Liberation Sans']
rcParams['axes.unicode_minus'] = False

# =======================
# 模型参数
# =======================

SCENARIOS_TABLE_MW: dict[str, dict[str, float]] = {
    "Scenario 2: Heavy Gaming": {
        "Screen": 1545.0,
        "Processor": 1258.0,
        "Cellular/Wi-Fi": 309.0,
        "GPS": 0.0,
        "BT": 0.0,
        "Audio": 77.0,
        "Base+Misc": 0.0,
    },
}

# 电压模型参数 (OCV拟合)
E0 = 3.812638
K = 0.017892
A = 0.405524
B = 3.973008

IPHONE_15_NOMINAL_CAPACITY_MAH = 3349  # iPhone 15 (base) 额定容量

# Arrhenius型容量模型参数
EA_OVER_R_K = 1900.0  # K (Ea/R)

# 参数拟合目标: C(-10°C) ≈ 70% of C(25°C)
T_REF_K = 298.15  # 25°C
T_LOW_K = 263.15  # -10°C
TARGET_CAP_RATIO_AT_LOW = 0.70

_e_ref = math.exp(-EA_OVER_R_K / T_REF_K)
_e_low = math.exp(-EA_OVER_R_K / T_LOW_K)
B0 = (1.0 - TARGET_CAP_RATIO_AT_LOW) / max(1e-12, (_e_ref - _e_low))
A0 = 1.0 - B0 * _e_ref

def power_total_w(scenario_name: str) -> float:
    """返回场景的总功耗(W)"""
    t = SCENARIOS_TABLE_MW[scenario_name]
    total_mw = float(sum(v for k, v in t.items() if k != "Base+Misc"))
    return total_mw * 1e-3

def voltage_u(soc: float) -> float:
    """U(SOC) (V)"""
    soc = max(1e-4, min(1.0, soc))
    u = E0 - K / soc + A * math.exp(B * (soc - 1.0))
    return max(3.0, min(4.2, u))

def capacity_coulomb(T_k: float, soh: float = 1.0) -> float:
    """C(T) (Coulomb), 包含健康度的Arrhenius型有效容量"""
    T_k = float(T_k)
    T_k = max(1.0, T_k)
    C0_ah = float(IPHONE_15_NOMINAL_CAPACITY_MAH) / 1000.0
    g_t = float(B0 * math.exp(-EA_OVER_R_K / T_k) + A0)
    g_t = max(0.0, g_t)
    return C0_ah * 3600.0 * g_t * float(soh)

def temperature_k(t_s: float) -> float:
    """T(t) (K) - 简化：恒定温度25°C"""
    return 25.0 + 273.15

def simulate_with_effective_factor(
    scenario_name: str,
    effective_factor: float = 1.0,
    *,
    soc0: float = 1.0,
    dt_s: float = 1.0,
    t_max_s: float = 72 * 3600,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    考虑有效电量系数的放电模拟
    effective_factor: 有效电量系数 (0-1)，考虑内阻等因素导致的实际可用电量比例
    """
    P = power_total_w(scenario_name)
    
    t_list: list[float] = []
    soc_list: list[float] = []
    
    soc = float(soc0)
    step = 0
    while True:
        t = step * dt_s
        if t > t_max_s:
            return np.array(t_list) / 3600.0, np.array(soc_list) * 100.0, t
        
        # 计算基础容量（考虑温度和SOH）
        C_base = capacity_coulomb(temperature_k(t), soh=1.0)  # SOH固定为100%
        
        # 应用有效电量系数（模拟内阻等导致的可用容量减少）
        C_effective = C_base * effective_factor
        
        U = voltage_u(soc)
        I = P / U
        dsoc = (I / C_effective) * dt_s
        
        t_list.append(t)
        soc_list.append(max(0.0, soc))
        
        soc -= dsoc
        if soc <= 0.0:
            break
        step += 1
    
    t_end_s = t_list[-1] if t_list else 0.0
    return np.array(t_list) / 3600.0, np.array(soc_list) * 100.0, t_end_s

def calculate_time_to_empty_with_effective_factor(
    scenario_name: str,
    effective_factor: float = 1.0,
    *,
    soc0: float = 1.0,
    dt_s: float = 1.0,
    t_max_s: float = 72 * 3600,
) -> float:
    """计算给定有效电量系数下的耗尽时间"""
    _, _, t_end_s = simulate_with_effective_factor(
        scenario_name, effective_factor, soc0=soc0, dt_s=dt_s, t_max_s=t_max_s
    )
    return float(t_end_s) / 3600.0

def plot_effective_factor_vs_time_to_empty():
    """绘制有效电量系数与耗尽时间的关系图"""
    scenario_name = "Scenario 2: Heavy Gaming"
    
    # 获取场景功耗
    P_total_w = power_total_w(scenario_name)
    P_total_mw = P_total_w * 1000
    
    # 有效电量系数范围：从100%到60%，步长2%
    effective_factors = np.arange(1.0, 0.59, -0.02)
    time_to_empty_h = []
    
    print(f"Analysis Scenario: {scenario_name}")
    print("=" * 80)
    print(f"{'Effective Factor (%)':<18} {'Time to Empty (h)':<15} {'Relative Performance (%)':<15} {'Estimated Actual Capacity (mAh)':<20}")
    print("-" * 80)
    
    for factor in effective_factors:
        time_h = calculate_time_to_empty_with_effective_factor(scenario_name, factor)
        time_to_empty_h.append(time_h)
        
        # 计算实际有效容量
        C_base = capacity_coulomb(temperature_k(0), soh=1.0)
        C_effective = C_base * factor
        C_effective_mah = C_effective / 3.6  # 转换为mAh
        
        # 计算相对性能（相对于100%有效电量）
        if factor == 1.0:
            reference_time = time_h
            relative_pct = 100.0
        else:
            relative_pct = (time_h / reference_time) * 100.0
            
        print(f"{factor*100:<18.1f} {time_h:<15.2f} {relative_pct:<15.1f} {C_effective_mah:<20.0f}")
    
    # 转换为百分比
    effective_factors_percent = effective_factors * 100
    time_to_empty_h = np.array(time_to_empty_h)
    
    # 计算相对性能
    relative_performance = (time_to_empty_h / time_to_empty_h[0]) * 100
    
    # 创建图形
    fig, ax = plt.subplots(figsize=(15, 10), dpi=140)
    
    # 绘制主曲线
    main_line, = ax.plot(effective_factors_percent, time_to_empty_h,
                         color='#2E86AB', linewidth=3.5,
                         marker='o', markersize=8, markerfacecolor='#F24236',
                         markeredgewidth=2, markeredgecolor='white',
                         zorder=5, label='Time to Empty')
    
    # 添加关键点标注（每10%）
    key_points = [100, 90, 80, 70, 60]
    for factor_pct in key_points:
        # 查找最接近的值
        idx = np.argmin(np.abs(effective_factors_percent - factor_pct))
        x_val = effective_factors_percent[idx]
        y_val = time_to_empty_h[idx]
        rel_perf = relative_performance[idx]
        
        # 绘制点
        ax.plot(x_val, y_val, 's', color='#F24236', markersize=12,
                markeredgecolor='white', markeredgewidth=2, zorder=10)
        
        # 添加标注文本
        label_text = f'{factor_pct}%\n{y_val:.1f}h\n({rel_perf:.0f}%)'
        ax.annotate(label_text,
                   xy=(x_val, y_val),
                   xytext=(10 if factor_pct >= 80 else -10,
                           -30 if factor_pct >= 80 else 30),
                   textcoords='offset points',
                   ha='center' if factor_pct == 100 else ('left' if factor_pct >= 80 else 'right'),
                   va='center',
                   fontsize=10,
                   fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.3',
                            facecolor='#F7F7F7',
                            edgecolor='#2E86AB',
                            alpha=0.9),
                   arrowprops=dict(arrowstyle='->',
                                  color='#2E86AB',
                                  connectionstyle='arc3,rad=0.2',
                                  alpha=0.7))
    
    # 设置坐标轴标签
    ax.set_xlabel('Discharge efficiency (%)', fontsize=14, fontweight='bold', labelpad=12)
    ax.set_ylabel('Time to Empty (hours)', fontsize=14, fontweight='bold', labelpad=12)
    
    # 设置标题
    title_text = 'Heavy Gaming Scenario: Impact of Effective Capacity Factor on Battery Life'
    ax.set_title(title_text, fontsize=16, fontweight='bold', pad=20)
    
    # 网格设置
    ax.grid(True, linestyle='--', alpha=0.4, linewidth=0.8)
    ax.set_axisbelow(True)
    
    # 设置坐标轴范围
    ax.set_xlim(58, 102)
    ax.set_ylim(min(time_to_empty_h) * 0.9, max(time_to_empty_h) * 1.05)
    
    # 添加次坐标轴（相对性能）

    # 添加参考线
    ax.axvline(x=80, color='gray', linestyle=':', alpha=0.5, linewidth=1.5)
    ax.axhline(y=time_to_empty_h[np.argmin(np.abs(effective_factors_percent - 80))],
               color='gray', linestyle=':', alpha=0.5, linewidth=1.5)
    
    # 添加模型参数文本框
    param_text = (
        f'Model Parameters:\n'
        f'• Scenario: Heavy Gaming\n'
        f'• Total Power: {P_total_mw:.0f} mW ({P_total_w:.2f} W)\n'
        f'• Nominal Capacity: {IPHONE_15_NOMINAL_CAPACITY_MAH} mAh\n'
        f'• Temperature: 25°C (constant)\n'
        f'• Initial SOC: 100%\n'
        f'• Battery Health: 100%\n'
        f'• Voltage Model: U = E0 - K/SOC + A·exp[B·(SOC-1)]\n'
        f'• E0={E0:.3f}V, K={K:.3f}, A={A:.3f}, B={B:.3f}'
    )
    
    # 放置文本框
    ax.text(0.02, 0.90, param_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))
    
    # 添加图例
    ax.legend(['Time to Empty (primary axis)'], loc='upper left', fontsize=12, framealpha=0.9)
    plt.figure(figsize=(12,6))
    # 添加脚注
    plt.figtext(0.5, 0.01,
                'Note: Effective capacity factor comprehensively considers the impact of internal resistance loss, discharge efficiency, cutoff voltage limitation, and other factors on actual available capacity.',
                ha='center', fontsize=9, style='italic', color='gray')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    
    # 保存图像
    output_dir = os.path.dirname(__file__)
    if not output_dir:
        output_dir = os.getcwd()
    output_path = os.path.join(output_dir, "effective_factor_vs_time_to_empty.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    
    print(f"\nGraph saved to: {output_path}")
    
    # 显示关键数据摘要
    print("\n" + "=" * 80)
    print("Key Data Summary:")
    print("-" * 80)
    print(f"{'Effective Factor':<15} {'Time to Empty':<12} {'Relative Performance':<12} {'Estimated Capacity':<15}")
    print("-" * 80)
    
    for factor_pct in [100, 90, 80, 70, 60]:
        idx = np.argmin(np.abs(effective_factors_percent - factor_pct))
        factor = effective_factors[idx]
        
        # 计算实际容量
        C_base = capacity_coulomb(temperature_k(0), soh=1.0)
        C_effective_mah = (C_base * factor) / 3.6
        
        print(f"{factor_pct:>4}%{'':<10} {time_to_empty_h[idx]:>9.2f}h "
              f"{relative_performance[idx]:>10.1f}%{'':<2} {C_effective_mah:>10.0f}mAh")
    
    print("=" * 80)
    
    # 显示实际可用容量对比
    print("\nActual Available Capacity Comparison:")
    print("-" * 80)
    C_base_mah = capacity_coulomb(temperature_k(0), soh=1.0) / 3.6
    
    for factor_pct in [100, 90, 80, 70]:
        factor = factor_pct / 100.0
        effective_capacity = C_base_mah * factor
        capacity_loss = C_base_mah - effective_capacity
        loss_percentage = (1 - factor) * 100
        
        print(f"Effective Factor {factor_pct:>3}%: "
              f"Actual Available {effective_capacity:>6.0f}mAh, "
              f"Loss {capacity_loss:>5.0f}mAh ({loss_percentage:>4.1f}%)")
    
    print("=" * 80)
    
    plt.show()

def main():
    """主函数"""
    print("Analysis of Battery Effective Capacity Factor Impact on Time to Empty - Heavy Gaming Scenario")
    print("=" * 80)
    plot_effective_factor_vs_time_to_empty()

if __name__ == "__main__":
    main()