import numpy as np

class HeuristicAgent:
    """
    A heuristic agent that moves towards the pickup zone if it doesn't have an item,
    and towards the dropoff zone if it has an item, using Manhattan distance.
    It does not do collision avoidance, it simply tries to move closer to the target.
    """
    def __init__(self, env):
        self.env = env # Needs environment reference to decode state and get targets
        
    def choose_action(self, state, epsilon=None):
        r, c, has_item, pickup_id, dropoff_id = self.env.decode_state(state)
        
        if has_item == 0:
            target_r, target_c = self.env.pickup_zones[pickup_id]
        else:
            target_r, target_c = self.env.dropoff_zones[dropoff_id]
            
        # If at target, pick or drop
        if r == target_r and c == target_c:
            if has_item == 0:
                return 4 # pick
            else:
                return 5 # drop
                
        # Otherwise, move towards target
        dr = target_r - r
        dc = target_c - c
        
        # 0: up, 1: right, 2: down, 3: left
        if abs(dr) >= abs(dc):
            if dr > 0: return 2 # down
            else: return 0 # up
        else:
            if dc > 0: return 1 # right
            else: return 3 # left
            
    def update(self, *args, **kwargs):
        pass # Heuristic agent doesn't learn
