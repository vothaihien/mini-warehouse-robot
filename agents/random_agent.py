import numpy as np

class RandomAgent:
    """
    An agent that selects actions completely at random.
    Serves as the most basic baseline.
    """
    def __init__(self, n_actions):
        self.n_actions = n_actions
        
    def choose_action(self, state, epsilon=None):
        return np.random.randint(self.n_actions)
        
    def update(self, *args, **kwargs):
        pass # Random agent doesn't learn
