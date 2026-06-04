# pyrefly: ignore [missing-import]
import streamlit as st
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
import seaborn as sns
import time
import sys
import os

# Set up paths
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from envs.custom_env import WarehouseEnv
from agents.double_q_learning import DoubleQLearningAgent
from agents.q_learning import QLearningAgent
from agents.sarsa import SarsaAgent
from agents.heuristic_agent import HeuristicAgent

# ==========================================
# PAGE CONFIGURATION & STYLING
# ==========================================
st.set_page_config(page_title="Double Q-Learning | Mini-Warehouse", page_icon="🤖", layout="wide")

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #6B7280;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #111827;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #4B5563;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='main-header'>🤖 Kho hàng Mini: Mô phỏng Robot Tự Động</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>So sánh hiệu năng giữa thuật toán Heuristic Agent và Reinforcement Learning</div>", unsafe_allow_html=True)

# ==========================================
# SIDEBAR CONTROLS
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2830/2830305.png", width=100)
    
    st.markdown("### 🤖 Chọn Thuật toán")
    agent_type = st.selectbox(
        "Thuật toán",
        ["Double Q-Learning", "Q-Learning", "SARSA", "Heuristic Agent"],
        index=0
    )
    
    if agent_type != "Heuristic Agent":
        st.markdown("### ⚙️ Cấu hình Hyperparameters")
        alpha = st.slider("Tốc độ học (Alpha - α)", 0.01, 1.0, 0.1, help="Kiểm soát mức độ cập nhật thông tin mới.")
        gamma = st.slider("Hệ số chiết khấu (Gamma - γ)", 0.1, 0.99, 0.95, help="Kiểm soát tầm nhìn dài hạn của Agent.")
        
        st.markdown("### 🎲 Khám phá (Epsilon-Greedy)")
        eps_start = st.slider("Epsilon bắt đầu", 0.1, 1.0, 1.0)
        eps_end = st.slider("Epsilon kết thúc", 0.01, 0.5, 0.05)
        
        st.markdown("### 🚀 Huấn luyện")
        episodes = st.number_input("Số lượng Episodes", 100, 20000, 2000, step=100)
    else:
        st.markdown("### 🚀 Đánh giá")
        episodes = st.number_input("Số lượng Episodes Đánh giá", 10, 500, 100, step=10)
        alpha = 0.1
        gamma = 0.95
        eps_start = 1.0
        eps_end = 0.05
        
    st.markdown("---")
    if agent_type == "Double Q-Learning":
        st.info("💡 **Double Q-Learning** duy trì 2 bảng Q độc lập để khắc phục lỗi đánh giá cao quá mức (Maximization Bias) ở Q-Learning tiêu chuẩn.")
    elif agent_type == "Q-Learning":
        st.info("💡 **Q-Learning** là thuật toán học tăng cường Off-policy TD Control tiêu chuẩn sử dụng hành động tốt nhất để cập nhật bảng Q.")
    elif agent_type == "SARSA":
        st.info("💡 **SARSA** là thuật toán học tăng cường On-policy TD Control cập nhật bảng Q dựa trên hành động thực tế tiếp theo được chọn.")
    elif agent_type == "Heuristic Agent":
        st.info("💡 **Heuristic Agent** sử dụng thuật toán tìm đường BFS để di chuyển theo lộ trình ngắn nhất tối ưu tránh kệ sách mà không cần huấn luyện.")

env = WarehouseEnv()

# ==========================================
# MAIN DASHBOARD TABS
# ==========================================
tab_train, tab_policy, tab_demo = st.tabs(["📊 Huấn luyện & Đánh giá", "🗺️ Policy Heatmap", "🎮 Mô phỏng Trực tiếp"])

# Session State Initialization
if 'agent' not in st.session_state:
    st.session_state.agent = None
if 'train_rewards' not in st.session_state:
    st.session_state.train_rewards = []
if 'success_rate' not in st.session_state:
    st.session_state.success_rate = 0.0

# --- TAB 1: TRAIN ---
with tab_train:
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        pickup_id = st.selectbox("📍 Vị trí lấy hàng (Pickup)", [0, 1, 2], index=1)
    with col2:
        dropoff_id = st.selectbox("🎯 Vị trí trả hàng (Dropoff)", [0, 1, 2], index=1)
    
    if agent_type == "Heuristic Agent":
        btn_label = "🚀 Bắt đầu Đánh giá Heuristic Agent"
        spinner_msg = f"Đang mô phỏng Heuristic Agent trong {episodes} episodes..."
    else:
        btn_label = f"🚀 Bắt đầu Huấn luyện {agent_type} Agent"
        spinner_msg = f"Đang huấn luyện {agent_type} trong {episodes} episodes..."

    if st.button(btn_label, use_container_width=True, type="primary"):
        with st.spinner(spinner_msg):
            if agent_type == "Double Q-Learning":
                agent = DoubleQLearningAgent(n_states=1152, n_actions=6, alpha=alpha, gamma=gamma)
            elif agent_type == "Q-Learning":
                agent = QLearningAgent(n_states=1152, n_actions=6, alpha=alpha, gamma=gamma)
            elif agent_type == "SARSA":
                agent = SarsaAgent(n_states=1152, n_actions=6, alpha=alpha, gamma=gamma)
            elif agent_type == "Heuristic Agent":
                agent = HeuristicAgent(env)
                
            rewards_history = []
            episode_successes = []
            
            progress_bar = st.progress(0)
            
            for ep in range(episodes):
                env.reset()
                # Fix pickup/dropoff for training this specific demo route
                env.pickup_id = pickup_id
                env.dropoff_id = dropoff_id
                state = env._get_state()
                
                total_reward = 0
                terminal = False
                truncated = False
                
                # SARSA needs next action initialized
                if agent_type == "SARSA":
                    eps = eps_start - (eps_start - eps_end) * (ep / episodes)
                    action = agent.choose_action(state, eps)
                
                while not (terminal or truncated):
                    if agent_type == "Heuristic Agent":
                        action = agent.choose_action(state)
                    elif agent_type == "SARSA":
                        # action is already set
                        pass
                    else: # Double Q-Learning or Q-Learning
                        eps = eps_start - (eps_start - eps_end) * (ep / episodes)
                        action = agent.choose_action(state, eps)
                        
                    next_state, reward, terminal, truncated, info = env.step(action)
                    
                    if agent_type == "Double Q-Learning" or agent_type == "Q-Learning":
                        agent.update(state, action, reward, next_state, terminal)
                    elif agent_type == "SARSA":
                        eps = eps_start - (eps_start - eps_end) * (ep / episodes)
                        next_action = agent.choose_action(next_state, eps)
                        agent.update(state, action, reward, next_state, next_action, terminal)
                        action = next_action
                        
                    state = next_state
                    total_reward += reward
                    
                rewards_history.append(total_reward)
                episode_successes.append(1 if terminal else 0)
                
                if ep % max(1, episodes // 100) == 0:
                    progress_bar.progress(ep / episodes)
                    
            progress_bar.progress(1.0)
            st.session_state.agent = agent
            st.session_state.train_rewards = rewards_history
            
            # Tính success rate của 100 (hoặc tất cả nếu ít hơn 100) episode cuối
            eval_window = min(100, len(episode_successes))
            st.session_state.success_rate = int((sum(episode_successes[-eval_window:]) / eval_window) * 100)
            
            if agent_type == "Heuristic Agent":
                st.success("✨ Đánh giá hoàn tất!")
            else:
                st.success("✨ Huấn luyện thành công!")

    if st.session_state.train_rewards:
        st.markdown("### Phân tích Hiệu suất")
        
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>Reward Trung bình (100 Ep cuối)</div><div class='metric-value'>{np.mean(st.session_state.train_rewards[-100:]):.1f}</div></div>", unsafe_allow_html=True)
        with c2:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>Reward Cao nhất</div><div class='metric-value'>{np.max(st.session_state.train_rewards):.1f}</div></div>", unsafe_allow_html=True)
        with c3:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>Tỷ lệ thành công (ước tính)</div><div class='metric-value'>{st.session_state.success_rate}%</div></div>", unsafe_allow_html=True)
            
        st.write("")
        
        # Plotting the learning curve beautifully using Matplotlib tailored style
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.set_facecolor('#F9FAFB')
        fig.patch.set_facecolor('#ffffff')
        
        window = max(1, len(st.session_state.train_rewards) // 30)
        smoothed = np.convolve(st.session_state.train_rewards, np.ones(window)/window, mode='valid')
        
        ax.plot(st.session_state.train_rewards, alpha=0.3, color='#9CA3AF', label='Raw Reward')
        ax.plot(smoothed, color='#2563EB', linewidth=2.5, label=f'Smoothed (MA={window})')
        
        ax.set_title("Biểu đồ Đường học tập (Learning Curve)", fontsize=14, fontweight='bold', color='#111827')
        ax.set_xlabel("Episode", fontsize=12, fontweight='bold')
        ax.set_ylabel("Total Reward", fontsize=12, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.legend(loc='lower right')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        st.pyplot(fig)


# --- TAB 2: POLICY HEATMAP ---
with tab_policy:
    if st.session_state.agent is None:
        st.warning("⚠️ Vui lòng huấn luyện Agent trước để có thể xem Policy!")
    else:
        st.markdown("### Bản đồ chiến lược di chuyển tối ưu")
        st.write("Biểu đồ này chỉ ra hành động tốt nhất mà thuật toán quyết định tại mỗi ô trên bản đồ.")
        
        action_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←', 4: '📦 P', 5: '📥 D'}
        
        def get_policy_map(has_item):
            policy = np.zeros((8, 8), dtype=int)
            for r in range(8):
                for c in range(8):
                    if (r, c) in env.shelves:
                        policy[r, c] = -1
                    else:
                        state = env.encode_state(r, c, has_item, pickup_id, dropoff_id)
                        if isinstance(st.session_state.agent, HeuristicAgent):
                            policy[r, c] = st.session_state.agent.choose_action(state)
                        else:
                            q_values = st.session_state.agent.get_q_values()[state]
                            if np.max(q_values) == 0 and np.min(q_values) == 0:
                                policy[r, c] = -2
                            else:
                                policy[r, c] = np.argmax(q_values)
            return policy

        def plot_premium_heatmap(policy, title, is_item_held):
            fig, ax = plt.subplots(figsize=(7, 7))
            
            # Create colormap base
            mask = policy == -1
            numeric_map = np.where(mask, 0, policy + 1)
            
            cmap = 'PuBuGn' if is_item_held else 'YlGnBu'
            sns.heatmap(numeric_map, cmap=cmap, mask=mask, annot=False, cbar=False, ax=ax, linewidths=1, linecolor='white')
            ax.set_facecolor('#E5E7EB') # Background for shelves
            
            for r in range(8):
                for c in range(8):
                    if mask[r, c]:
                        ax.text(c+0.5, r+0.5, '🚫', ha='center', va='center', fontsize=18) # Shelf
                    elif policy[r, c] == -2:
                        ax.text(c+0.5, r+0.5, '?', ha='center', va='center', color='grey', fontsize=12)
                    else:
                        a = policy[r, c]
                        ax.text(c+0.5, r+0.5, action_symbols[a], ha='center', va='center', color='#B91C1C', fontsize=16, weight='bold')
                        
            # Highlight pickup and dropoff
            pr, pc = env.pickup_zones[pickup_id]
            dr, dc = env.dropoff_zones[dropoff_id]
            ax.add_patch(plt.Rectangle((pc, pr), 1, 1, fill=False, edgecolor='#10B981', lw=4))
            ax.text(pc+0.1, pr+0.2, 'P', color='#10B981', weight='bold')
            ax.add_patch(plt.Rectangle((dc, dr), 1, 1, fill=False, edgecolor='#F59E0B', lw=4))
            ax.text(dc+0.1, dr+0.2, 'D', color='#F59E0B', weight='bold')
            
            ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
            ax.set_xticks([])
            ax.set_yticks([])
            return fig

        hc1, hc2 = st.columns(2)
        with hc1:
            st.pyplot(plot_premium_heatmap(get_policy_map(has_item=0), "State: CHƯA CÓ HÀNG (Tìm đường đến Pickup)", False))
        with hc2:
            st.pyplot(plot_premium_heatmap(get_policy_map(has_item=1), "State: ĐÃ LẤY HÀNG (Tìm đường đến Dropoff)", True))


# --- TAB 3: LIVE SIMULATION ---
with tab_demo:
    if st.session_state.agent is None:
        st.warning("⚠️ Vui lòng huấn luyện Agent trước để xem mô phỏng!")
    else:
        st.markdown("### 🎬 Mô phỏng quá trình hoạt động của Robot")
        
        # HTML/CSS function for premium rendering
        def render_html_grid(env_state, step, reward):
            html = f"""
            <style>
            .wh-container {{
                display: flex;
                flex-direction: column;
                align-items: center;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }}
            .wh-stats {{
                display: flex;
                gap: 30px;
                margin-bottom: 20px;
                padding: 10px 20px;
                background: #1F2937;
                border-radius: 12px;
                color: white;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            }}
            .wh-stat-item {{ font-size: 1.2rem; font-weight: bold; }}
            .wh-grid {{
                display: grid;
                grid-template-columns: repeat(8, 60px);
                grid-template-rows: repeat(8, 60px);
                gap: 4px;
                background-color: #374151;
                padding: 8px;
                border-radius: 12px;
                box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
            }}
            .wh-cell {{
                width: 60px;
                height: 60px;
                background-color: #F3F4F6;
                border-radius: 6px;
                display: flex;
                justify-content: center;
                align-items: center;
                font-size: 28px;
                transition: all 0.2s ease-in-out;
            }}
            .wh-shelf {{ background-color: #9CA3AF; box-shadow: inset 0 0 10px rgba(0,0,0,0.1); }}
            .wh-pickup {{ background-color: #D1FAE5; border: 3px solid #10B981; }}
            .wh-dropoff {{ background-color: #FEF3C7; border: 3px solid #F59E0B; }}
            .wh-robot {{
                background-color: #3B82F6;
                border-radius: 50%;
                width: 45px;
                height: 45px;
                display: flex;
                justify-content: center;
                align-items: center;
                font-size: 24px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.2);
            }}
            .wh-robot-full {{
                background-color: #10B981;
                border-radius: 50%;
                width: 45px;
                height: 45px;
                display: flex;
                justify-content: center;
                align-items: center;
                font-size: 24px;
                box-shadow: 0 4px 6px rgba(0,0,0,0.2);
            }}
            </style>
            
            <div class="wh-container">
                <div class="wh-stats">
                    <div class="wh-stat-item">Khung hình: <span style="color:#60A5FA">{step}</span></div>
                    <div class="wh-stat-item">Điểm số: <span style="color:#34D399">{reward}</span></div>
                    <div class="wh-stat-item">Trạng thái: <span style="color:#F87171">{"Đang bê hàng 📦" if env_state.has_item else "Chưa có hàng 🤖"}</span></div>
                </div>
                <div class="wh-grid">
            """
            
            for r in range(8):
                for c in range(8):
                    classes = ["wh-cell"]
                    content = ""
                    
                    if (r, c) in env_state.shelves:
                        classes.append("wh-shelf")
                        content = "🚫"
                    elif (r, c) == env_state.pickup_zones[env_state.pickup_id]:
                        classes.append("wh-pickup")
                        content = "📥"
                    elif (r, c) == env_state.dropoff_zones[env_state.dropoff_id]:
                        classes.append("wh-dropoff")
                        content = "📤"
                        
                    if r == env_state.r and c == env_state.c:
                        if env_state.has_item:
                            content = "<div class='wh-robot-full'>📦</div>"
                        else:
                            content = "<div class='wh-robot'>🤖</div>"
                            
                    html += f"<div class='{' '.join(classes)}'>{content}</div>"
                    
            html += "</div></div>"
            return html

        run_col1, run_col2, run_col3 = st.columns([1,2,1])
        with run_col2:
            if st.button("▶️ Chạy Robot Tự Động", use_container_width=True, type="primary"):
                grid_placeholder = st.empty()
                info_placeholder = st.empty()
                
                env.reset()
                # Ensure start position is clear
                while True:
                    env.r = np.random.randint(0, 8)
                    env.c = np.random.randint(0, 8)
                    if (env.r, env.c) not in env.shelves:
                        break
                env.has_item = 0
                env.pickup_id = pickup_id
                env.dropoff_id = dropoff_id
                state = env._get_state()
                
                terminal = False
                truncated = False
                tot_reward = 0
                step = 0
                
                while not (terminal or truncated) and step < 60:
                    grid_placeholder.markdown(render_html_grid(env, step, tot_reward), unsafe_allow_html=True)
                    
                    if isinstance(st.session_state.agent, HeuristicAgent):
                        action = st.session_state.agent.choose_action(state)
                    else:
                        action = st.session_state.agent.choose_action(state, epsilon=0.0)
                    
                    next_state, reward, terminal, truncated, info = env.step(action)
                    
                    state = next_state
                    tot_reward += reward
                    step += 1
                    
                    time.sleep(0.3)
                    
                grid_placeholder.markdown(render_html_grid(env, step, tot_reward), unsafe_allow_html=True)
                
                if terminal:
                    st.balloons()
                    st.success(f"🎉 Nhiệm vụ hoàn thành xuất sắc! Tổng điểm: {tot_reward}")
                else:
                    st.error(f"❌ Robot thất bại hoặc hết thời gian. Tổng điểm: {tot_reward}")
