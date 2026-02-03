import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os
import math

# =======================
# 电池模型函数
# =======================

# 电压模型参数
E0 = 3.812638
K = 0.017892
A = 0.405524
B = 3.973008

def voltage_u(soc: float) -> float:
    """U(SOC) (V)"""
    soc = max(1e-4, min(1.0, soc))
    u = E0 - K / soc + A * math.exp(B * (soc - 1.0))
    return max(3.0, min(4.2, u))

IPHONE_15_NOMINAL_CAPACITY_MAH = 3349

# Arrhenius容量模型参数
EA_OVER_R_K = 1900.0
ETA_AGE = 0.95

# 参数拟合
T_REF_K = 298.15
T_LOW_K = 263.15
TARGET_CAP_RATIO_AT_LOW = 0.70

_e_ref = math.exp(-EA_OVER_R_K / T_REF_K)
_e_low = math.exp(-EA_OVER_R_K / T_LOW_K)
B0 = (1.0 - TARGET_CAP_RATIO_AT_LOW) / max(1e-12, (_e_ref - _e_low))
A0 = 1.0 - B0 * _e_ref

def capacity_coulomb(T_k: float) -> float:
    """C(T) (Coulomb)"""
    T_k = max(1.0, T_k)
    C0_ah = float(IPHONE_15_NOMINAL_CAPACITY_MAH) / 1000.0
    g_t = float(B0 * math.exp(-EA_OVER_R_K / T_k) + A0)
    g_t = max(0.0, g_t)
    return C0_ah * 3600.0 * g_t * float(ETA_AGE)

def simulate_discharge_time(P_total_w: float, temp_k: float = 298.15, 
                           soc0: float = 1.0, dt_s: float = 1.0) -> float:
    """模拟放电时间"""
    C = capacity_coulomb(float(temp_k))
    
    soc = float(soc0)
    step = 0
    while soc > 0:
        U = voltage_u(soc)
        I = P_total_w / U
        dsoc = (I / C) * dt_s
        
        soc -= dsoc
        step += 1
        
        if step > 200 * 3600:  # 安全限制
            break
    
    t_end_s = step * dt_s
    return t_end_s / 3600.0  # 返回小时

def create_enhanced_heatmap():
    """创建增强版热力图，中央显示数值"""
    # 原始功耗值 (mW)
    screen_base_mw = 1545.0
    processor_base_mw = 1258.0
    other_base_mw = 309.0 + 77.0  # Cellular/Wi-Fi + Audio
    
    # 比例设置
    ratios = [0.0, 0.25, 0.5, 0.75, 1.0]
    n_ratios = len(ratios)
    
    # 创建网格
    discharge_times = np.zeros((n_ratios, n_ratios))
    total_powers = np.zeros((n_ratios, n_ratios))
    
    # 计算每个点的放电时间
    for i, screen_ratio in enumerate(ratios):
        for j, processor_ratio in enumerate(ratios):
            # 计算总功耗 (mW -> W)
            total_mw = (screen_base_mw * screen_ratio + 
                       processor_base_mw * processor_ratio + 
                       other_base_mw)
            total_w = total_mw / 1000.0
            
            total_powers[i, j] = total_mw
            
            if total_w > 0:
                time_h = simulate_discharge_time(total_w)
                discharge_times[i, j] = time_h
            else:
                discharge_times[i, j] = float('inf')
    
    # 设置中文字体
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    
    # 创建图形
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=140)
    
    # ====================
    # 子图1: 放电时间热力图
    # ====================
    ax1 = axes[0]
    
    # 创建热力图 - 使用反转的颜色映射使长时间显示为绿色
    im1 = ax1.imshow(discharge_times, cmap='RdYlGn_r', aspect='auto',
                    vmin=0, vmax=np.max(discharge_times[~np.isinf(discharge_times)]))
    
    # 设置坐标轴标签
    ax1.set_xticks(range(n_ratios))
    ax1.set_xticklabels([f'{r*100:.0f}%' for r in ratios], fontsize=10)
    ax1.set_yticks(range(n_ratios))
    ax1.set_yticklabels([f'{r*100:.0f}%' for r in ratios], fontsize=10)
    
    ax1.set_xlabel('Processor Power Ratio', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Screen Power Ratio', fontsize=11, fontweight='bold')
    ax1.set_title('Battery Discharge Time (hours)\nfor Different Power Scenarios', 
                  fontsize=12, fontweight='bold', pad=15)
    
    # 添加网格线
    ax1.set_xticks(np.arange(-0.5, n_ratios, 1), minor=True)
    ax1.set_yticks(np.arange(-0.5, n_ratios, 1), minor=True)
    ax1.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
    
    # 在区块中央添加文本（放电时间）
    for i in range(n_ratios):
        for j in range(n_ratios):
            if not np.isinf(discharge_times[i, j]):
                time_val = discharge_times[i, j]
                # 根据背景色选择文本颜色
                text_color = 'white' if time_val < np.median(discharge_times[~np.isinf(discharge_times)]) else 'black'
                
                ax1.text(j, i, f'{time_val:.1f}h',
                        ha="center", va="center",
                        color=text_color, fontsize=11,
                        fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.3",
                                 facecolor='white' if text_color == 'black' else 'black',
                                 alpha=0.3, edgecolor='none'))
    
    # 添加颜色条
    cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
    cbar1.set_label('Discharge Time (hours)', fontsize=10, fontweight='bold')
    
    # ====================
    # 子图2: 总功耗热力图
    # ====================
    ax2 = axes[1]
    
    # 创建热力图
    im2 = ax2.imshow(total_powers, cmap='YlOrRd', aspect='auto')
    
    # 设置坐标轴标签
    ax2.set_xticks(range(n_ratios))
    ax2.set_xticklabels([f'{r*100:.0f}%' for r in ratios], fontsize=10)
    ax2.set_yticks(range(n_ratios))
    ax2.set_yticklabels([f'{r*100:.0f}%' for r in ratios], fontsize=10)
    
    ax2.set_xlabel('Processor Power Ratio', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Screen Power Ratio', fontsize=11, fontweight='bold')
    ax2.set_title('Total Power Consumption (mW)\nfor Different Power Scenarios', 
                  fontsize=12, fontweight='bold', pad=15)
    
    # 添加网格线
    ax2.set_xticks(np.arange(-0.5, n_ratios, 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, n_ratios, 1), minor=True)
    ax2.grid(which='minor', color='gray', linestyle='-', linewidth=0.5, alpha=0.3)
    
    # 在区块中央添加文本（总功耗）
    for i in range(n_ratios):
        for j in range(n_ratios):
            power_val = total_powers[i, j]
            # 根据背景色选择文本颜色
            text_color = 'white' if power_val > np.median(total_powers) else 'black'
            
            ax2.text(j, i, f'{power_val:.0f}mW',
                    ha="center", va="center",
                    color=text_color, fontsize=11,
                    fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3",
                             facecolor='white' if text_color == 'black' else 'black',
                             alpha=0.3, edgecolor='none'))
    
    # 添加颜色条
    cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
    cbar2.set_label('Total Power (mW)', fontsize=10, fontweight='bold')
    
    # ====================
    # 整体布局和注释
    # ====================
    # 添加整体标题
    fig.suptitle('Heavy Gaming Scenario: Power Ratio Analysis', 
                 fontsize=14, fontweight='bold', y=0.98)
    
    # 添加脚注
    fig.text(0.5, 0.02, 
             f'Base values: Screen={screen_base_mw}mW, Processor={processor_base_mw}mW | '
             f'Other components: {other_base_mw}mW | Temperature: 25°C | Initial SOC: 100%',
             ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.7))
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    
    # 保存图像
    out_path = os.path.join(os.path.dirname(__file__), "power_ratio_heatmap_enhanced.png")
    plt.savefig(out_path, bbox_inches='tight', dpi=150, facecolor='white')
    plt.show()
    
    # 打印详细数据表
    print("\n" + "="*100)
    print("DISCHARGE TIME AND POWER CONSUMPTION ANALYSIS FOR HEAVY GAMING")
    print("="*100)
    
    print(f"\nBase power configuration:")
    print(f"  Screen: {screen_base_mw} mW")
    print(f"  Processor: {processor_base_mw} mW")
    print(f"  Other components (Cellular/Wi-Fi + Audio): {other_base_mw} mW")
    print(f"  Total at 100%: {screen_base_mw + processor_base_mw + other_base_mw} mW")
    
    print("\n" + "-"*100)
    print("DISCHARGE TIME TABLE (hours):")
    print("-"*100)
    print("Screen Ratio | Processor Ratio: 0% | 25% | 50% | 75% | 100%")
    print("-"*70)
    
    for i, screen_ratio in enumerate(ratios):
        row = f"   {screen_ratio*100:3.0f}%     |"
        for j, processor_ratio in enumerate(ratios):
            time_h = discharge_times[i, j]
            if np.isinf(time_h):
                row += "   ∞   |"
            else:
                row += f"  {time_h:5.1f} |"
        print(row)
    
    print("\n" + "-"*100)
    print("TOTAL POWER CONSUMPTION TABLE (mW):")
    print("-"*100)
    print("Screen Ratio | Processor Ratio: 0% | 25% | 50% | 75% | 100%")
    print("-"*70)
    
    for i, screen_ratio in enumerate(ratios):
        row = f"   {screen_ratio*100:3.0f}%     |"
        for j, processor_ratio in enumerate(ratios):
            power = total_powers[i, j]
            row += f"  {power:5.0f} |"
        print(row)
    
    print("\n" + "="*100)
    print("KEY INSIGHTS:")
    print("="*100)
    print("1. Minimum discharge time: {:.1f} hours (100% Screen, 100% Processor)".format(
        discharge_times[-1, -1]))
    
    # 找到最大值（排除无穷大）
    valid_times = discharge_times[~np.isinf(discharge_times)]
    if len(valid_times) > 0:
        max_time_idx = np.unravel_index(np.argmax(valid_times), discharge_times.shape)
        print("2. Maximum discharge time: {:.1f} hours ({}% Screen, {}% Processor)".format(
            discharge_times[max_time_idx],
            ratios[max_time_idx[0]] * 100,
            ratios[max_time_idx[1]] * 100))
    
    print("3. Impact analysis:")
    print("   - Screen power reduction has {} impact on battery life".format(
        "significant" if screen_base_mw > processor_base_mw else "moderate"))
    print("   - Processor power reduction has {} impact on battery life".format(
        "significant" if processor_base_mw > screen_base_mw else "moderate"))
    print("   - Combined power reduction provides the best battery life improvement")

# 运行主函数
if __name__ == "__main__":
    create_enhanced_heatmap()