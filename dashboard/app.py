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
from agents.heuristic_agent import HeuristicAgent, BlindHeuristicAgent, StaticPathAgent
from agents.random_agent import RandomAgent


# ==========================================
# PAGE CONFIGURATION & STYLING
# ==========================================
st.set_page_config(page_title="RL | Mini-Warehouse", page_icon="🤖", layout="wide")

st.markdown("""
<style>
    .main-header { font-size: 2.5rem; font-weight: 700; color: #1E3A8A; text-align: center; margin-bottom: 0px; }
    .sub-header  { font-size: 1.2rem; color: #6B7280; text-align: center; margin-bottom: 2rem; }
    .metric-card { background-color: #F3F4F6; border-radius: 10px; padding: 15px;
                   box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center; }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: #111827; }
    .metric-label { font-size: 0.9rem; color: #4B5563; text-transform: uppercase; letter-spacing: 1px; }

    /* ===== SNOW GRID BUTTONS (Tab Mô phỏng) ===== */
    div[data-testid="column"] .stButton > button {
        height: 64px !important;
        font-size: 24px !important;
        line-height: 1 !important;
        background:
            repeating-linear-gradient(
                90deg,
                transparent, transparent 20px,
                rgba(179,215,233,0.15) 20px, rgba(179,215,233,0.15) 21px
            ),
            repeating-linear-gradient(
                0deg,
                transparent, transparent 20px,
                rgba(179,215,233,0.15) 20px, rgba(179,215,233,0.15) 21px
            ),
            linear-gradient(145deg, #F0F8FF 0%, #DCF0FA 45%, #EAF4FC 100%) !important;
        border: 1.5px solid #A8CCDE !important;
        border-radius: 5px !important;
        padding: 0 !important;
        color: #1a1a1a !important;
        transition: all 0.12s ease !important;
        box-shadow: inset 0 2px 4px rgba(255,255,255,0.85),
                    inset 0 -1px 2px rgba(0,0,0,0.06),
                    0 1px 3px rgba(0,0,0,0.08) !important;
    }
    div[data-testid="column"] .stButton > button:hover:not(:disabled) {
        background: linear-gradient(145deg, #FFFDE7, #FFF9C4, #FFF176) !important;
        border-color: #F9A825 !important;
        transform: scale(1.06) !important;
        box-shadow: 0 4px 12px rgba(249,168,37,0.35) !important;
    }
    div[data-testid="column"] .stButton > button:disabled {
        opacity: 1 !important;
        cursor: default !important;
    }
    /* Puddle / shelf cell  */
    div[data-testid="column"] .stButton > button[kind="secondary"]:disabled {
        background: linear-gradient(145deg, #EFF7FF, #D6EBFA, #E8F4FD) !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='main-header'>🤖 Kho hàng Mini: Mô phỏng Robot Tự Động</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>Chuẩn MDP 1152 Trạng Thái - Hoàn toàn không ép kịch bản</div>", unsafe_allow_html=True)

env = WarehouseEnv()

# ==========================================
# KHỞI TẠO BIẾN GLOBAL (SESSION STATE)
# ==========================================
if 'agent'         not in st.session_state: st.session_state.agent         = None
if 'train_rewards' not in st.session_state: st.session_state.train_rewards = []
if 'success_rate'  not in st.session_state: st.session_state.success_rate  = 0.0

if 'eval_mean_reward'  not in st.session_state: st.session_state.eval_mean_reward  = 0.0
if 'eval_max_reward'   not in st.session_state: st.session_state.eval_max_reward   = 0.0
if 'eval_success_rate' not in st.session_state: st.session_state.eval_success_rate = 0

if 'pickup_id'  not in st.session_state: st.session_state.pickup_id  = 1
if 'dropoff_id' not in st.session_state: st.session_state.dropoff_id = 1
if 'robot_r'    not in st.session_state: st.session_state.robot_r    = 0
if 'robot_c'    not in st.session_state: st.session_state.robot_c    = 0

# ==========================================
# SIDEBAR CONTROLS
# ==========================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2830/2830305.png", width=100)

    st.markdown("### 🤖 Thuật toán")
    agent_type = st.selectbox("Chọn Agent",
                              ["Double Q-Learning", "Q-Learning", "SARSA", 
                               "Heuristic Agent", "Blind Heuristic Agent", "Static Path Agent", "Random Agent"], index=0)

    # Nhóm các Agent không cần config RL
    if agent_type not in ["Heuristic Agent", "Blind Heuristic Agent", "Static Path Agent", "Random Agent"]:
        st.markdown("### ⚙️ Hyperparameters")
        alpha     = st.slider("Tốc độ học (α)",       0.01, 1.0,  0.1)
        gamma     = st.slider("Hệ số chiết khấu (γ)", 0.1,  0.99, 0.95)
        eps_start = st.slider("Epsilon bắt đầu",       0.1,  1.0,  1.0)
        eps_end   = st.slider("Epsilon kết thúc",      0.01, 0.5,  0.05)

        decay_strategy = st.selectbox("Cách giảm Epsilon", 
                                      ["Tuyến tính (Linear)", "Nhân tỷ lệ (Exponential)"])
        if decay_strategy == "Nhân tỷ lệ (Exponential)":
            eps_decay = st.slider("Tỷ lệ giảm (Decay Rate)", 0.9000, 0.9999, 0.9995, format="%.4f")
        else:
            eps_decay = None

        st.markdown("### 🚀 Cấu hình Huấn luyện")
        episodes = st.number_input("Số lượng Episodes", 1000, 50000, 20000, step=1000)
    else:
        episodes = st.number_input("Số lượng Episodes Đánh giá", 10, 500, 100, step=10)
        alpha, gamma, eps_start, eps_end = 0.1, 0.95, 1.0, 0.05

# ==========================================
# MAIN DASHBOARD TABS
# ==========================================
tab_train, tab_policy, tab_demo = st.tabs([
    "📊 Huấn luyện & Đánh giá",
    "🗺️ Policy Heatmap",
    "🎮 Lưới Tương tác & Mô phỏng"
])

# ---------------------------------------------------------
# TAB 1: TRAIN
# ---------------------------------------------------------
with tab_train:
    st.info("💡 **Tiêu chuẩn học thuật:** Quá trình huấn luyện này chạy ngẫu nhiên trên toàn bộ "
            "**1152 trạng thái** (không ép vị trí lấy/trả hàng). Đảm bảo Policy sinh ra là tổng quát (Universal).")

    if agent_type not in ["Heuristic Agent", "Random Agent"]:
        with st.expander("📖 Hướng dẫn chọn Hyperparameters (Dành cho người mới)", expanded=False):
            st.markdown("""
            - **Tốc độ học (α - Alpha):** Mức độ Agent chấp nhận thông tin mới. $\\alpha$ cao (vd 0.9) học nhanh nhưng dễ bị chao đảo. $\\alpha$ thấp (vd 0.1) học chậm nhưng chắc chắn.
            - **Hệ số chiết khấu (γ - Gamma):** Tầm nhìn xa của Agent. $\\gamma$ gần 1 (vd 0.95) giúp Agent chú trọng phần thưởng dài hạn (đến đích). $\\gamma$ gần 0 chỉ quan tâm phần thưởng ăn xổi ngay trước mắt.
            - **Epsilon (ε):** Tỷ lệ "Khám phá" (đi lung tung tìm đường mới) vs "Khai thác" (đi theo kinh nghiệm). Bắt đầu bằng 1.0 (khám phá 100%), sau đó giảm dần.
            - **Cách giảm Epsilon:**
                - *Tuyến tính (Linear):* Giảm đều đặn từ mức Bắt đầu xuống Kết thúc trong suốt số tập huấn luyện.
                - *Nhân tỷ lệ (Exponential):* Giống thuật toán cơ bản (`eps = eps * decay_rate`). Giảm nhanh ở giai đoạn đầu và hội tụ từ từ ở giai đoạn sau. Khuyên dùng **0.9995**.
            """)

    btn_label = ("🚀 Bắt đầu Đánh giá" if agent_type == "Heuristic Agent"
                 else f"🚀 Bắt đầu Huấn luyện {agent_type}")

    if st.button(btn_label, use_container_width=True, type="primary"):
        with st.spinner(f"Đang xử lý {episodes} episodes trên 1152 states..."):
            if   agent_type == "Double Q-Learning": agent = DoubleQLearningAgent(n_states=1152, n_actions=6, alpha=alpha, gamma=gamma)
            elif agent_type == "Q-Learning":        agent = QLearningAgent(n_states=1152, n_actions=6, alpha=alpha, gamma=gamma)
            elif agent_type == "SARSA":             agent = SarsaAgent(n_states=1152, n_actions=6, alpha=alpha, gamma=gamma)
            elif agent_type == "Heuristic Agent":   agent = HeuristicAgent(env)
            elif agent_type == "Blind Heuristic Agent": agent = BlindHeuristicAgent(env)
            elif agent_type == "Static Path Agent": agent = StaticPathAgent(env)
            elif agent_type == "Random Agent":      agent = RandomAgent(n_actions=6)
            

            rewards_history, episode_successes = [], []
            progress_bar = st.progress(0)

            eps = eps_start

            for ep in range(episodes):
                env.reset()
                state        = env._get_state()
                total_reward = 0
                terminal, truncated = False, False

                if agent_type == "SARSA":
                    eps    = eps_start - (eps_start - eps_end) * (ep / episodes)
                    action = agent.choose_action(state, eps)

                while not (terminal or truncated):
                    if agent_type in ["Heuristic Agent", "Blind Heuristic Agent", "Static Path Agent", "Random Agent"]:
                        action = agent.choose_action(state)
                    elif agent_type != "SARSA":
                        eps    = eps_start - (eps_start - eps_end) * (ep / episodes)
                        action = agent.choose_action(state, eps)

                    next_state, reward, terminal, truncated, info = env.step(action)

                    if agent_type in ["Double Q-Learning", "Q-Learning"]:
                        agent.update(state, action, reward, next_state, terminal)
                    elif agent_type == "SARSA":
                        eps         = eps_start - (eps_start - eps_end) * (ep / episodes)
                        next_action = agent.choose_action(next_state, eps)
                        agent.update(state, action, reward, next_state, next_action, terminal)
                        action = next_action

                    state        = next_state
                    total_reward += reward

                if agent_type not in ["Heuristic Agent", "Blind Heuristic Agent", "Static Path Agent", "Random Agent"]:
                    if decay_strategy == "Tuyến tính (Linear)":
                        # Giảm đều đặn theo tỷ lệ của số tập
                        eps = eps_start - (eps_start - eps_end) * ((ep + 1) / episodes)
                    else:
                        # Giảm nhân tỷ lệ giống file q_learning.py
                        eps = max(eps_end, eps * eps_decay)

                rewards_history.append(total_reward)
                episode_successes.append(1 if terminal else 0)
                if ep % max(1, episodes // 100) == 0:
                    progress_bar.progress(ep / episodes)

            progress_bar.progress(1.0)
            st.session_state.agent         = agent
            st.session_state.train_rewards = rewards_history # Vẫn lưu để vẽ Learning Curve
            
            # --- BƯỚC THỰC NGHIỆM ĐÁNH GIÁ ĐỘC LẬP (EVALUATION PHASE) ---
            eval_episodes = 100
            eval_successes = 0
            eval_rewards = []
            
            # --- BIẾN MỚI THÊM VÀO ---
            eval_steps = []
            eval_collisions = 0 
            
            for _ in range(eval_episodes):
                env.reset()
                state = env._get_state()
                tot_reward = 0
                episode_step = 0       # Đếm số bước đi trong 1 tập
                had_collision = False  # Cờ đánh dấu có va chạm trong tập này không
                term, trunc = False, False
                
                while not (term or trunc):
                    # KHÔNG KHÁM PHÁ (EPSILON = 0.0) THEO ĐÚNG YÊU CẦU CỦA THẦY
                    if agent_type in ["Heuristic Agent", "Blind Heuristic Agent", "Static Path Agent", "Random Agent"]:
                        action = agent.choose_action(state)
                    else:
                        action = agent.choose_action(state, epsilon=0.0)
                        
                    next_state, reward, term, trunc, info = env.step(action)
                    state = next_state
                    tot_reward += reward
                    episode_step += 1
                    
                    # Bắt sự kiện va chạm
                    if action in [0, 1, 2, 3] and reward == -10.0: 
                        had_collision = True
                    
                eval_rewards.append(tot_reward)
                eval_steps.append(episode_step)
                
                if term: eval_successes += 1
                if had_collision: eval_collisions += 1
                
            # Lưu các chỉ số đã được đánh giá chuẩn xác
            st.session_state.eval_mean_reward = np.mean(eval_rewards)
            st.session_state.eval_max_reward = np.max(eval_rewards)
            st.session_state.eval_success_rate  = int((eval_successes / eval_episodes) * 100)
            
            # --- LƯU CHỈ SỐ MỚI VÀO SESSION STATE ---
            st.session_state.eval_mean_steps = np.mean(eval_steps)
            st.session_state.eval_collision_rate = (eval_collisions / eval_episodes) * 100
            
            st.success(f"✨ Hoàn tất Huấn luyện! Đã tiến hành đánh giá thực nghiệm nghiệm thu {eval_episodes} tập.")

    if st.session_state.train_rewards:
        st.markdown("### Phân tích Hiệu suất Thực nghiệm (Epsilon = 0)")
        # Hàng 1: Các chỉ số Reward và Tỷ lệ thành công
        c1, c2, c3 = st.columns(3)
        with c1: st.markdown(f"<div class='metric-card'><div class='metric-label'>Reward Trung bình</div><div class='metric-value'>{st.session_state.eval_mean_reward:.1f}</div></div>", unsafe_allow_html=True)
        with c2: st.markdown(f"<div class='metric-card'><div class='metric-label'>Reward Cao nhất</div><div class='metric-value'>{st.session_state.eval_max_reward:.1f}</div></div>", unsafe_allow_html=True)
        with c3: st.markdown(f"<div class='metric-card'><div class='metric-label'>Tỷ lệ thành công</div><div class='metric-value'>{st.session_state.eval_success_rate}%</div></div>", unsafe_allow_html=True)

        st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)

        # Hàng 2: Bổ sung Số bước trung bình và Tỷ lệ va chạm (Yêu cầu nghiệm thu)
        c4, c5 = st.columns(2)
        with c4: st.markdown(f"<div class='metric-card'><div class='metric-label'>Số bước di chuyển TB</div><div class='metric-value'>{st.session_state.eval_mean_steps:.1f} bước</div></div>", unsafe_allow_html=True)
        
        # Đổi màu cảnh báo nếu tỷ lệ va chạm > 5% (Theo yêu cầu Đề tài 1)
        collision_color = "#10B981" if st.session_state.eval_collision_rate <= 5 else "#EF4444"
        with c5: st.markdown(f"<div class='metric-card'><div class='metric-label'>Tỷ lệ tập có va chạm</div><div class='metric-value' style='color: {collision_color};'>{st.session_state.eval_collision_rate:.1f}%</div></div>", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        
        fig, ax = plt.subplots(figsize=(12, 4))
        window  = max(1, len(st.session_state.train_rewards) // 30)
        smoothed = np.convolve(st.session_state.train_rewards, np.ones(window)/window, mode='valid')
        ax.plot(st.session_state.train_rewards, alpha=0.2, color='#9CA3AF', label='Raw Reward')
        ax.plot(smoothed, color='#2563EB', linewidth=2, label='Smoothed')
        ax.set_title("Đường học tập (Learning Curve)", fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.5); ax.legend()
        st.pyplot(fig)


# ---------------------------------------------------------
# TAB 2: POLICY HEATMAP
# ---------------------------------------------------------
with tab_policy:
    if st.session_state.agent is None:
        st.warning("⚠️ Vui lòng huấn luyện Agent trước!")
    else:
        st.markdown("### Bản đồ chiến lược di chuyển tối ưu")
        st.success(f"📌 **Heatmap đang hiển thị cho Kịch bản hiện tại:** "
                   f"Trạm lấy hàng P{st.session_state.pickup_id} ➔ "
                   f"Trạm giao hàng D{st.session_state.dropoff_id}. "
                   f"*(Bạn có thể thay đổi kịch bản bằng cách click chọn ở Tab Mô phỏng)*")

        action_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←', 4: '📦', 5: '📥'}

        def get_policy_map(has_item):
            policy = np.zeros((8, 8), dtype=int)
            for r in range(8):
                for c in range(8):
                    if (r, c) in env.shelves:
                        policy[r, c] = -1
                    else:
                        state = env.encode_state(r, c, has_item,
                                                 st.session_state.pickup_id,
                                                 st.session_state.dropoff_id)
                        
                        if isinstance(st.session_state.agent, (HeuristicAgent, BlindHeuristicAgent, StaticPathAgent, RandomAgent)):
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
            mask        = policy == -1
            numeric_map = np.where(mask, 0, policy + 1)
            cmap        = 'PuBuGn' if is_item_held else 'YlGnBu'
            sns.heatmap(numeric_map, cmap=cmap, mask=mask, cbar=False,
                        ax=ax, linewidths=1, linecolor='white')
            ax.set_facecolor('#E5E7EB')

            for r in range(8):
                for c in range(8):
                    if mask[r, c]:
                        ax.text(c+0.5, r+0.5, '🚫', ha='center', va='center', fontsize=18)
                    elif policy[r, c] == -2:
                        ax.text(c+0.5, r+0.5, '?', ha='center', va='center', color='grey')
                    else:
                        if (r, c) in env.mud_zones:
                            ax.text(c+0.5, r+0.75, '⚠️', ha='center', va='center', fontsize=9)
                            
                        ax.text(c+0.5, r+0.5, action_symbols[policy[r, c]],
                                ha='center', va='center',
                                color='#B91C1C', fontsize=16, weight='bold')

            pr, pc = env.pickup_zones[st.session_state.pickup_id]
            dr, dc = env.dropoff_zones[st.session_state.dropoff_id]
            ax.add_patch(plt.Rectangle((pc, pr), 1, 1, fill=False, edgecolor='#10B981', lw=4))
            ax.text(pc+0.1, pr+0.2, 'P', color='#10B981', weight='bold')
            ax.add_patch(plt.Rectangle((dc, dr), 1, 1, fill=False, edgecolor='#F59E0B', lw=4))
            ax.text(dc+0.1, dr+0.2, 'D', color='#F59E0B', weight='bold')

            ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
            ax.set_xticks([]); ax.set_yticks([])
            return fig

        hc1, hc2 = st.columns(2)
        with hc1: st.pyplot(plot_premium_heatmap(get_policy_map(0), "State: CHƯA CÓ HÀNG (Tìm đường đến Pickup)", False))
        with hc2: st.pyplot(plot_premium_heatmap(get_policy_map(1), "State: ĐÃ LẤY HÀNG (Tìm đường đến Dropoff)", True))


# ---------------------------------------------------------
# TAB 3: MÔ PHỎNG - SNOW THEME
# ---------------------------------------------------------
with tab_demo:
    if st.session_state.agent is None:
        st.warning("⚠️ Vui lòng huấn luyện Agent ở Tab 1 trước khi sang đây!")
    else:

        # ── Legend / hướng dẫn ──────────────────────────────────────────
        st.markdown("""
        <div style="
            background: linear-gradient(135deg,#1a2744 0%,#0f172a 100%);
            border-radius: 14px; padding: 14px 22px; margin-bottom: 18px;
            display: flex; gap: 22px; align-items: center; flex-wrap: wrap;
            border: 1px solid #2d3f6b;
            box-shadow: 0 4px 16px rgba(0,0,0,0.35);
        ">
            <span style="color:#94a3b8;font-size:12px;font-weight:700;
                         text-transform:uppercase;letter-spacing:1.5px;">HƯỚNG DẪN</span>
            <span style="display:flex;align-items:center;gap:6px;color:#e2e8f0;font-size:14px;">
                <span style="font-size:22px;">🎁</span>
                <span><b style="color:#fcd34d">Kho báu</b><br>
                <span style="color:#94a3b8;font-size:12px;">Click để chọn điểm lấy hàng</span></span>
            </span>
            <span style="display:flex;align-items:center;gap:6px;color:#e2e8f0;font-size:14px;">
                <span style="font-size:22px;">🏠</span>
                <span><b style="color:#6ee7b7">Ngôi nhà</b><br>
                <span style="color:#94a3b8;font-size:12px;">Click để chọn điểm trả hàng</span></span>
            </span>
            <span style="display:flex;align-items:center;gap:6px;color:#e2e8f0;font-size:14px;">
                <span style="font-size:22px;">🧝</span>
                <span><b style="color:#93c5fd">Robot / Elf</b><br>
                <span style="color:#94a3b8;font-size:12px;">Click ô trống để đặt robot</span></span>
            </span>
            <span style="display:flex;align-items:center;gap:6px;color:#e2e8f0;font-size:14px;">
                <span style="font-size:22px;">💧</span>
                <span><b style="color:#7dd3fc">Vũng nước</b><br>
                <span style="color:#94a3b8;font-size:12px;">Vùng cấm – không đi qua</span></span>
            </span>
            <span style="display:flex;align-items:center;gap:6px;color:#e2e8f0;font-size:14px;">
                <span style="font-size:22px;">⚠️</span>
                <span><b style="color:#fca5a5">Vùng lầy</b><br>
                <span style="color:#94a3b8;font-size:12px;">Đi qua được nhưng phạt -8đ</span></span>
            </span>
        </div>
        """, unsafe_allow_html=True)

        # ── Tiêu đề lưới ───────────────────────────────────────────────
        st.markdown("""
        <div style="
            text-align:center; font-size:16px; font-weight:600;
            color:#334155; margin-bottom:10px; letter-spacing:0.5px;
        ">
            ❄️ Bản đồ tuyết – Click ô để thiết lập kịch bản giao hàng
        </div>
        """, unsafe_allow_html=True)

        # ── Clickable grid ──────────────────────────────────────────────
        for r in range(8):
            cols = st.columns(8, gap="small")
            for c in range(8):
                with cols[c]:

                    # Kệ hàng → vũng nước đóng băng
                    if (r, c) in env.shelves:
                        st.button("💧", key=f"btn_{r}_{c}",
                                  disabled=True, use_container_width=True)
                    
                    elif (r, c) in env.mud_zones:
                        st.button("⚠️", key=f"btn_{r}_{c}",
                                  disabled=True, use_container_width=True)

                    # Trạm lấy hàng → kho báu
                    elif (r, c) in env.pickup_zones:
                        p_id        = env.pickup_zones.index((r, c))
                        is_selected = (p_id == st.session_state.pickup_id)
                        label = "✨🎁" if is_selected else "🎁"
                        if is_selected:
                            st.button(label, key=f"btn_{r}_{c}",
                                      disabled=True, use_container_width=True)
                        else:
                            if st.button(label, key=f"btn_{r}_{c}",
                                         use_container_width=True):
                                st.session_state.pickup_id = p_id
                                st.rerun()

                    # Trạm trả hàng → ngôi nhà
                    elif (r, c) in env.dropoff_zones:
                        d_id        = env.dropoff_zones.index((r, c))
                        is_selected = (d_id == st.session_state.dropoff_id)
                        label = "✨🏠" if is_selected else "🏠"
                        if is_selected:
                            st.button(label, key=f"btn_{r}_{c}",
                                      disabled=True, use_container_width=True)
                        else:
                            if st.button(label, key=f"btn_{r}_{c}",
                                         use_container_width=True):
                                st.session_state.dropoff_id = d_id
                                st.rerun()

                    # Ô trống → đặt robot (elf)
                    else:
                        is_robot = (st.session_state.robot_r == r
                                    and st.session_state.robot_c == c)
                        label = "🧝" if is_robot else " "
                        if st.button(label, key=f"btn_{r}_{c}",
                                     use_container_width=True):
                            st.session_state.robot_r = r
                            st.session_state.robot_c = c
                            st.rerun()

        st.markdown("<div style='margin-top:8px'></div>", unsafe_allow_html=True)

        # ── Nút khởi động ───────────────────────────────────────────────
        col_space, col_btn, col_space2 = st.columns([1, 2, 1])
        with col_btn:
            run_btn = st.button("▶️ KHỞI ĐỘNG ROBOT THEO KỊCH BẢN TRÊN",
                                use_container_width=True, type="primary")

        # ── HTML renderer (snow theme – 100% inline styles, no <style> block) ─
        def render_html_grid(env_state, step, reward):
            status_text  = "📦 Đang bê hàng về nhà" if env_state.has_item else "🧝 Đang đi lấy kho báu"
            status_color = "#34d399"                if env_state.has_item else "#93c5fd"


            S_MUD = ("width:68px;height:68px;position:relative;"
                     "border-radius:5px;"
                     "display:flex;justify-content:center;align-items:center;"
                     "overflow:hidden;"
                     "background:linear-gradient(145deg,#efebe9,#d7ccc8,#bcaaa4);"
                     "border:2px solid #8d6e63;"
                     "box-sizing:border-box;")
            # ── reusable inline style strings ──
            S_WRAP  = ("display:flex;flex-direction:column;align-items:center;"
                       "font-family:'Segoe UI',system-ui,sans-serif;")
            S_HUD   = ("display:flex;gap:28px;margin-bottom:14px;"
                       "padding:12px 28px;"
                       "background:linear-gradient(135deg,#1a2744,#0f172a);"
                       "border-radius:14px;color:white;"
                       "box-shadow:0 4px 16px rgba(0,0,0,0.4);"
                       "border:1px solid #2d3f6b;")
            S_HUD_I = "text-align:center;"
            S_LBL   = ("font-size:10px;color:#64748b;text-transform:uppercase;"
                       "letter-spacing:1.5px;margin-bottom:3px;")
            S_VAL   = "font-size:20px;font-weight:700;"
            S_FRAME = ("background:linear-gradient(135deg,#5fa8c8,#4a90b4,#5fa8c8);"
                       "padding:9px;border-radius:14px;"
                       "box-shadow:0 8px 30px rgba(0,0,0,0.3);"
                       "border:2px solid #7ec8e3;")
            S_GRID  = ("display:grid;"
                       "grid-template-columns:repeat(8,68px);"
                       "gap:3px;")
            # base snow cell
            S_CELL  = ("width:68px;height:68px;position:relative;"
                       "border-radius:5px;"
                       "display:flex;justify-content:center;align-items:center;"
                       "overflow:hidden;"
                       "background:linear-gradient(150deg,#f0f8ff,#daeef8,#e8f5fc,#d4e9f5);"
                       "border:1px solid #b0d4e8;"
                       "box-sizing:border-box;")
            # puddle blob (real <div>, not ::after)
            S_PUDDLE = ("position:absolute;"
                        "width:50px;height:40px;"
                        "background:radial-gradient(ellipse at 42% 38%,"
                        "#bfdbfe,#7ec8f5,#3b82f6,#1d4ed8);"
                        "border-radius:55% 45% 52% 48%/48% 52% 48% 52%;"
                        "top:50%;left:50%;transform:translate(-50%,-50%);"
                        "opacity:0.88;"
                        "box-shadow:0 3px 10px rgba(37,99,235,0.35),"
                        "inset 0 2px 4px rgba(255,255,255,0.35);")
            # pickup / dropoff cell overrides
            S_PICKUP  = ("width:68px;height:68px;position:relative;"
                         "border-radius:5px;"
                         "display:flex;justify-content:center;align-items:center;"
                         "overflow:hidden;"
                         "background:linear-gradient(145deg,#fffbeb,#fef3c7,#fde68a);"
                         "border:2px solid #f59e0b;"
                         "box-shadow:0 0 14px rgba(245,158,11,0.5),"
                         "inset 0 1px 3px rgba(255,255,255,0.9);"
                         "box-sizing:border-box;")
            S_DROPOFF = ("width:68px;height:68px;position:relative;"
                         "border-radius:5px;"
                         "display:flex;justify-content:center;align-items:center;"
                         "overflow:hidden;"
                         "background:linear-gradient(145deg,#ecfdf5,#d1fae5,#a7f3d0);"
                         "border:2px solid #10b981;"
                         "box-shadow:0 0 14px rgba(16,185,129,0.45),"
                         "inset 0 1px 3px rgba(255,255,255,0.9);"
                         "box-sizing:border-box;")
            S_ICON   = "font-size:30px;position:relative;z-index:2;"
            S_ROBOT  = ("position:absolute;top:0;left:0;right:0;bottom:0;"
                        "display:flex;justify-content:center;align-items:center;"
                        "font-size:36px;z-index:4;")

            # ── build HTML ──
            html = (
                f'<div style="{S_WRAP}">'
                # HUD
                f'<div style="{S_HUD}">'
                f'<div style="{S_HUD_I}"><div style="{S_LBL}">BƯỚC ĐI</div>'
                f'<div style="{S_VAL}color:#60a5fa;">{step}</div></div>'
                f'<div style="{S_HUD_I}"><div style="{S_LBL}">ĐIỂM SỐ</div>'
                f'<div style="{S_VAL}color:#34d399;">{reward}</div></div>'
                f'<div style="{S_HUD_I}"><div style="{S_LBL}">TRẠNG THÁI</div>'
                f'<div style="font-size:13px;font-weight:700;color:{status_color};">{status_text}</div></div>'
                f'</div>'
                # ice frame
                f'<div style="{S_FRAME}">'
                f'<div style="{S_GRID}">'
            )

            for r in range(8):
                for c in range(8):
                    is_robot   = (r == env_state.r   and c == env_state.c)
                    is_shelf   = ((r, c) in env_state.shelves)
                    is_mud     = ((r, c) in env_state.mud_zones)
                    is_pickup  = ((r, c) == env_state.pickup_zones[env_state.pickup_id])
                    is_dropoff = ((r, c) == env_state.dropoff_zones[env_state.dropoff_id])

                    # choose cell style
                    if is_pickup:
                        cell_s = S_PICKUP
                    elif is_dropoff:
                        cell_s = S_DROPOFF
                    elif is_mud:
                        cell_s = S_MUD
                    else:
                        cell_s = S_CELL

                    inner = ""

                    if is_shelf:
                        inner += f'<div style="{S_PUDDLE}"></div>'
                    elif is_mud:
                        inner += f'<span style="{S_ICON}">⚠️</span>'

                    elif is_pickup:
                        inner += f'<span style="{S_ICON}">🎁</span>'

                    elif is_dropoff:
                        inner += f'<span style="{S_ICON}">🏠</span>'

                    if is_robot:
                        pkg    = ('<span style="position:absolute;top:4px;right:6px;'
                                  'font-size:16px;z-index:5;">📦</span>'
                                  if env_state.has_item else "")
                        inner += f'<div style="{S_ROBOT}">🧝</div>{pkg}'

                    html += f'<div style="{cell_s}">{inner}</div>'

            html += "</div></div></div>"   # close grid / frame / wrap
            return html

        # ── Run simulation ──────────────────────────────────────────────
        if run_btn:
            sim_placeholder = st.empty()

            env.reset()
            env.r          = st.session_state.robot_r
            env.c          = st.session_state.robot_c
            env.pickup_id  = st.session_state.pickup_id
            env.dropoff_id = st.session_state.dropoff_id
            env.has_item   = 0

            state                       = env._get_state()
            terminal, truncated         = False, False
            tot_reward, step            = 0, 0

            while not (terminal or truncated) and step < 80:
                sim_placeholder.markdown(
                    render_html_grid(env, step, tot_reward),
                    unsafe_allow_html=True)

                if agent_type in ["Heuristic Agent", "Blind Heuristic Agent", "Static Path Agent", "Random Agent"]:
                    action = st.session_state.agent.choose_action(state)
                else:
                    action = st.session_state.agent.choose_action(state, epsilon=0.0)

                next_state, reward, terminal, truncated, info = env.step(action)
                state      = next_state
                tot_reward += reward
                step       += 1
                time.sleep(0.3)

            sim_placeholder.markdown(
                render_html_grid(env, step, tot_reward),
                unsafe_allow_html=True)

            if terminal:
                st.success(f"🎉 Xuất sắc! Robot đã giao hàng về nhà thành công! (Điểm: {tot_reward})")
            else:
                st.error(f"❌ Thất bại hoặc hết thời gian. (Điểm: {tot_reward})")