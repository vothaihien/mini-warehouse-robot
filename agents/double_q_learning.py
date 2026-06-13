import numpy as np

class DoubleQLearningAgent:
    """
    Double Q-Learning Agent for the Mini-Warehouse environment.
    
    This agent maintains two Q-tables (Q1 and Q2) to decouple the action selection 
    from the action evaluation. This addresses the 'maximization bias' present in 
    standard Q-Learning, leading to more stable and accurate value estimations.
    """
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.95):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        
        # Initialize two Q-tables with zeros
        self.Q1 = np.zeros((n_states, n_actions))
        self.Q2 = np.zeros((n_states, n_actions))
        
    def choose_action(self, state, epsilon):
        """
        Select an action using the epsilon-greedy policy based on the sum of Q1 and Q2.
        """
        if np.random.rand() < epsilon:
            return np.random.randint(self.n_actions) # Explore
        else:
            # Exploit: action selection is based on the sum of Q1 and Q2
            q_sum = self.Q1[state] + self.Q2[state]
            # Break ties randomly to ensure proper exploration of equal-value actions
            max_val = np.max(q_sum)
            best_actions = np.where(q_sum == max_val)[0]
            return np.random.choice(best_actions)
            
    def update(self, state, action, reward, next_state, terminal):
        """
        Update one of the Q-tables randomly to reduce maximization bias.
        """
        if np.random.rand() < 0.5:
            # Update Q1
            if terminal:
                target = reward
            else:
                # 1. Selection: Find the best action according to Q1
                a_star = np.argmax(self.Q1[next_state])
                # 2. Evaluation: Evaluate this action using Q2
                target = reward + self.gamma * self.Q2[next_state][a_star]
            
            # TD Update for Q1
            self.Q1[state, action] += self.alpha * (target - self.Q1[state, action])
        else:
            # Update Q2
            if terminal:
                target = reward
            else:
                # 1. Selection: Find the best action according to Q2
                a_star = np.argmax(self.Q2[next_state])
                # 2. Evaluation: Evaluate this action using Q1
                target = reward + self.gamma * self.Q1[next_state][a_star]
            
            # TD Update for Q2
            self.Q2[state, action] += self.alpha * (target - self.Q2[state, action])

    def get_q_values(self):
        """
        Return the combined Q-values (average or sum) for policy evaluation.
        Here we use sum, which preserves the order of preferences.
        """
        return self.Q1 + self.Q2
