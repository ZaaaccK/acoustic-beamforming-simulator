import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go

# 设置网页全宽布局
st.set_page_config(layout="wide", page_title="Professional Beamforming Analyzer")

st.title("🔊 beamforming 模拟仿真")
st.write("---")

# ==========================================
# 1. Sidebar Controls
# ==========================================
st.sidebar.header("⚙️ Core Controls")
enable_bf = st.sidebar.toggle("Enable Beamforming", value=True)
enable_tapering = st.sidebar.toggle("Enable Amplitude Tapering", value=True)
enable_room = st.sidebar.toggle("Enable Room Reflection", value=False)

st.sidebar.header("🏠 Room Geometry")
room_x = st.sidebar.slider("Room Length X (m)", 4.0, 20.0, 8.0, 0.5)
room_y = st.sidebar.slider("Room Width Y (m)", 4.0, 20.0, 10.0, 0.5)
room_z = st.sidebar.slider("Room Height Z (m)", 2.5, 6.0, 4.0, 0.1)
alpha = st.sidebar.slider("Absorption Coefficient (0:Reflect, 1:Absorb)", 0.0, 1.0, 0.20, 0.05)
ref_coeff = np.sqrt(1 - alpha)

st.sidebar.header("🎛️ Loudspeaker Array")
num_speakers = st.sidebar.slider("Speaker Count", 10, 20, 16, 1)
spacing = st.sidebar.slider("Inter-element Spacing (m)", 0.03, 0.50, 0.12, 0.01)
array_z = st.sidebar.slider("Array Height Z (m)", 0.0, room_z, 1.5, 0.1)

st.sidebar.header("🟢 Bright Zone (Focus)")
focus_x = st.sidebar.slider("Focus X (m)", 0.5, room_x-0.5, 5.8, 0.1) 
focus_y = st.sidebar.slider("Focus Y (m)", 0.5, room_y-0.5, 6.0, 0.1)
focus_z = st.sidebar.slider("Focus Z (m)", 0.5, room_z-0.5, 1.5, 0.1)

st.sidebar.header("🔵 Dark Zone (Mute)")
dark_x = st.sidebar.slider("Dark X (m)", 0.5, room_x-0.5, 2.2, 0.1)     
dark_y = st.sidebar.slider("Dark Y (m)", 0.5, room_y-0.5, 6.0, 0.1)
dark_z = st.sidebar.slider("Dark Z (m)", 0.5, room_z-0.5, 1.5, 0.1)

st.sidebar.header("🎵 Signal Source")
test_freq = st.sidebar.slider("Signal Frequency (Hz)", 100, 2000, 600, 50)

# ==========================================
# 2. Physics & Geometric Acoustics Setup
# ==========================================
c = 343.0

array_center = np.array([room_x / 2, 1.5, array_z])
spk_x = array_center[0] + (np.arange(num_speakers) - (num_speakers - 1) / 2) * spacing
spk_y = np.ones(num_speakers) * array_center[1]
spk_z = np.ones(num_speakers) * array_center[2]
speakers = np.vstack((spk_x, spk_y, spk_z)).T

focus_pos = np.array([focus_x, focus_y, focus_z])
dark_pos = np.array([dark_x, dark_y, dark_z])

box_lines_x = [0, room_x, room_x, 0, 0, 0, room_x, room_x, 0, 0, 0, room_x, room_x, room_x, room_x, 0, 0]
box_lines_y = [0, 0, room_y, room_y, 0, 0, 0, room_y, room_y, 0, room_y, room_y, 0, 0, room_y, room_y, room_y]
box_lines_z = [0, 0, 0, 0, 0, room_z, room_z, room_z, room_z, room_z, room_z, room_z, room_z, 0, 0, 0, room_z]

dist_to_focus = np.linalg.norm(speakers - focus_pos, axis=1)
if enable_bf:
    tau = (np.max(dist_to_focus) - dist_to_focus) / c
else:
    tau = np.zeros(num_speakers)

amp_weights = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(num_speakers) / (num_speakers - 1)) if enable_tapering else np.ones(num_speakers)

omega = 2 * np.pi * test_freq
k = omega / c

all_sources = [speakers]
if enable_room:
    all_sources.extend([
        np.hstack([ -speakers[:,:1],  speakers[:,1:]]),
        np.hstack([2*room_x - speakers[:,:1], speakers[:,1:]]),
        np.hstack([ speakers[:,:1], -speakers[:,1:2], speakers[:,2:]]),
        np.hstack([ speakers[:,:1], 2*room_y - speakers[:,1:2], speakers[:,2:]]),
        np.hstack([ speakers[:,:2], -speakers[:,2:]]),
        np.hstack([ speakers[:,:2], 2*room_z - speakers[:,2:]])
    ])

# ==========================================
# 3. Core Physics Engine
# ==========================================
def compute_single_point_pressure(pt, t_val=None, is_steady_state=False):
    p_comp = 0.0 + 0.01j if is_steady_state else 0.0
    
    for s_idx, src_group in enumerate(all_sources):
        gain = 1.0 if s_idx == 0 else ref_coeff
        for i in range(num_speakers):
            src = src_group[i]
            r = np.sqrt((pt[0] - src[0])**2 + (pt[1] - src[1])**2 + (pt[2] - src[2])**2)
            
            if is_steady_state:
                p_comp += gain * amp_weights[i] * np.exp(-1j * omega * tau[i]) * np.exp(-1j * k * r) / (r + 1e-6)
            else:
                t_travel = r / c + tau[i]
                if t_val >= t_travel and t_travel > 0:
                    p_comp += gain * amp_weights[i] * (1.0 / (r + 0.3)) * np.sin(omega * (t_val - t_travel))
                    
    return p_comp

# ==========================================
# 4. Precise Quantified Metric Calculation
# ==========================================
p_f_steady = compute_single_point_pressure(focus_pos, is_steady_state=True)
p_d_steady = compute_single_point_pressure(dark_pos, is_steady_state=True)

spl_focus = 20 * np.log10(np.abs(p_f_steady) + 1e-5) + 80
spl_dark = 20 * np.log10(np.abs(p_d_steady) + 1e-5) + 80
db_contrast = spl_focus - spl_dark

st.markdown("最终指标")
kpi_col1, kpi_col2, kpi_col3 = st.columns(3)
with kpi_col1:
    st.metric(label="🟢 Bright Zone SPL", value=f"{spl_focus:.1f} dB")
with kpi_col2:
    st.metric(label="🔵 Dark Zone SPL", value=f"{spl_dark:.1f} dB")
with kpi_col3:
    st.metric(label="🔥 效果", value=f"{db_contrast:.1f} dB", delta=f"{db_contrast:.1f} dB Mute" if db_contrast > 0 else f"{db_contrast:.1f} dB Error")

st.write("---")

# ==========================================
# 5. UI Layout Layout
# ==========================================
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📦 1. 3D 房间摆设图")
    fig3d = go.Figure()
    fig3d.add_trace(go.Scatter3d(x=speakers[:,0], y=speakers[:,1], z=speakers[:,2], mode='markers', marker=dict(size=5, color='yellow', line=dict(color='black', width=2)), name='Speaker Array'))
    fig3d.add_trace(go.Scatter3d(x=[focus_pos[0]], y=[focus_pos[1]], z=[focus_pos[2]], mode='markers', marker=dict(size=9, color='red', symbol='x'), name='Bright Zone (Focus)'))
    fig3d.add_trace(go.Scatter3d(x=[dark_pos[0]], y=[dark_pos[1]], z=[dark_pos[2]], mode='markers', marker=dict(size=9, color='blue', symbol='circle'), name='Dark Zone (Mute)'))
    fig3d.add_trace(go.Scatter3d(x=box_lines_x, y=box_lines_y, z=box_lines_z, mode='lines', line=dict(color='black', width=2), name='Room Framework'))
    fig3d.add_trace(go.Mesh3d(x=[0, room_x, room_x, 0], y=[0, 0, room_y, room_y], z=[focus_pos[2]]*4, color='cyan', opacity=0.15, name='Listening Plane'))
    fig3d.update_layout(scene=dict(xaxis_range=[0,room_x], yaxis_range=[0,room_y], zaxis_range=[0,room_z], xaxis_title='X (m)', yaxis_title='Y (m)', zaxis_title='Z (m)'), margin=dict(l=0, r=0, b=0, t=30), height=450)
    st.plotly_chart(fig3d, use_container_width=True)

with col2:
    st.subheader("🖼️ 2. 二维波仿真")
    
    grid_res = 45
    vec_x = np.linspace(0.0, room_x, grid_res)
    vec_y = np.linspace(0.0, room_y, grid_res)
    
    max_sim_time = (room_y / c) * 1.5
    time_steps = np.linspace(0, max_sim_time, 24)
    
    frames = []
    for idx, t_val in enumerate(time_steps):
        p_matrix = np.zeros((len(vec_y), len(vec_x)))
        for i in range(len(vec_y)):      
            for j in range(len(vec_x)):  
                pt_current = np.array([vec_x[j], vec_y[i], focus_pos[2]])
                p_matrix[i, j] = compute_single_point_pressure(pt_current, t_val=t_val)
                
        frames.append(go.Frame(
            data=[go.Heatmap(x=vec_x, y=vec_y, z=p_matrix, colorscale='RdBu', zmin=-1.5, zmax=1.5, showscale=False)],
            name=str(idx)
        ))
        
    init_matrix = np.zeros((len(vec_y), len(vec_x)))
    fig_heatmap = go.Figure(
        data=[go.Heatmap(x=vec_x, y=vec_y, z=init_matrix, colorscale='RdBu', zmin=-1.5, zmax=1.5, showscale=False)],
        layout=go.Layout(
            xaxis=dict(range=[0, room_x], title="X Distance (m)"),
            yaxis=dict(range=[0, room_y], title="Y Distance (m)"),
            margin=dict(l=40, r=40, b=40, t=20), height=450,
            updatemenus=[dict(
                type="buttons", showactive=False, x=0.02, y=0.02,
                buttons=[dict(label="▶ Play 2D Propagation Animation", method="animate", args=[None, dict(frame=dict(duration=130, redraw=True), fromcurrent=True, loop=True)])]
            )]
        ),
        frames=frames
    )
    
    fig_heatmap.add_trace(go.Scatter(x=speakers[:,0], y=speakers[:,1], mode='markers', marker=dict(color='yellow', size=8, line=dict(color='black', width=1.5)), showlegend=False))
    fig_heatmap.add_trace(go.Scatter(x=[focus_pos[0]], y=[focus_pos[1]], mode='markers', marker=dict(color='red', symbol='x', size=12), showlegend=False))
    fig_heatmap.add_trace(go.Scatter(x=[dark_pos[0]], y=[dark_pos[1]], mode='markers', marker=dict(color='blue', symbol='circle', size=10), showlegend=False))
    
    st.plotly_chart(fig_heatmap, use_container_width=True)

st.write("---")

# ==========================================
# 6. Waveform Verification
# ==========================================
with st.container():
    st.subheader("时域相干性验证")
    
    t_plot = np.linspace(0.0, 0.025, 500)
    fig_waves, (ax_w1, ax_w2) = plt.subplots(1, 2, figsize=(14, 3.5))
    
    total_focus = np.zeros_like(t_plot)
    total_dark = np.zeros_like(t_plot)
    pulse_width = 0.0015
    
    for i in range(num_speakers):
        d_f = np.linalg.norm(speakers[i] - focus_pos)
        t_arr_f = d_f / c + tau[i]
        w_f = amp_weights[i] * np.exp(-((t_plot - t_arr_f - 0.004)/pulse_width)**2) * np.sin(omega * (t_plot - t_arr_f)) / (d_f + 0.5)
        ax_w1.plot(t_plot*1000, w_f, alpha=0.35, linestyle=':')
        total_focus += w_f
        
        d_d = np.linalg.norm(speakers[i] - dark_pos)
        t_arr_d = d_d / c + tau[i]
        w_d = amp_weights[i] * np.exp(-((t_plot - t_arr_d - 0.004)/pulse_width)**2) * np.sin(omega * (t_plot - t_arr_d)) / (d_d + 0.5)
        ax_w2.plot(t_plot*1000, w_d, alpha=0.35, linestyle=':')
        total_dark += w_d
        
    ax_w1.plot(t_plot*1000, total_focus, 'red', linewidth=2.5, label='Synthesized Signal')
    ax_w1.set_title("🟢 Bright Zone (16 Channels In-Phase Aligned)", fontsize=11, color='green')
    ax_w1.set_xlabel("Time (ms)", fontsize=9)
    ax_w1.set_ylabel("Amplitude", fontsize=9)
    ax_w1.set_xlim([0, 25])
    ax_w1.grid(True, alpha=0.25)
    ax_w1.legend(loc='upper right', edgecolor='none')
    
    ax_w2.plot(t_plot*1000, total_dark, 'blue', linewidth=2.5, label='Synthesized Signal')
    ax_w2.set_title("🔵 Dark Zone (16 Channels Out-of-Phase Scat.)", fontsize=11, color='blue')
    ax_w2.set_xlabel("Time (ms)", fontsize=9)
    ax_w2.set_xlim([0, 25])
    ax_w2.grid(True, alpha=0.25)
    ax_w2.legend(loc='upper right', edgecolor='none')
    
    st.pyplot(fig_waves)

st.write("---")

# ==========================================
# 7. Audio Playback Panel (Only Mode B Retained)
# ==========================================
st.subheader("🎧 4. 回放")
st.markdown("模拟一个虚拟麦克风**横向从最左侧走到最右侧**的连续物理移动。")

fs_audio = 22050
# 【修复 1】：强制转换乘积为整数，彻底砸碎 linspace 报错
num_samples_sweep = int(fs_audio * 2.5)
t_sweep = np.linspace(0, 2.5, num_samples_sweep) 
sweep_signal = np.sin(omega * t_sweep)

# 包络边缘施加防切音淡入淡出
sweep_fade = np.ones_like(t_sweep)
sweep_fade[:500] = np.linspace(0, 1, 500)
sweep_fade[-500:] = np.linspace(1, 0, 500)
sweep_signal *= sweep_fade

# 动态提取虚拟行驶轨迹上每一个空间坐标点的真实稳态声压幅值
sweep_x_trajectory = np.linspace(1.0, room_x - 1.0, num_samples_sweep)
envelope = np.zeros_like(t_sweep)

for idx, sx in enumerate(sweep_x_trajectory):
    pt_sweep = np.array([sx, focus_y, focus_z])
    p_sw = compute_single_point_pressure(pt_sweep, is_steady_state=True)
    envelope[idx] = np.abs(p_sw)

# 【修复 2】：统一更新变量名为绝对标尺归一化矩阵，杜绝 NameError
amp_focus = np.abs(p_f_steady)
absolute_norm = max(amp_focus, 1e-5)

# 将动态扫描声压包络无缝调制到正弦波测试信号上
modulated_sweep = sweep_signal * (envelope / absolute_norm) * 0.7
st.audio(modulated_sweep, sample_rate=fs_audio)