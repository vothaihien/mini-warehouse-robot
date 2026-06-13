import numpy as np

class QLearningAgent:
    """
    Standard Q-Learning Agent (Off-policy TD Control).
    """
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.95):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.Q = np.zeros((n_states, n_actions))
        
    def choose_action(self, state, epsilon):
        if np.random.rand() < epsilon:
            return np.random.randint(self.n_actions)
        else:
            q_values = self.Q[state]
            max_val = np.max(q_values)
            best_actions = np.where(q_values == max_val)[0]
            return np.random.choice(best_actions)
            
    def update(self, state, action, reward, next_state, terminal):
        if terminal:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.Q[next_state])
            
        td_error = target - self.Q[state, action]
        self.Q[state, action] += self.alpha * td_error

    def get_q_values(self):
        return self.Q
