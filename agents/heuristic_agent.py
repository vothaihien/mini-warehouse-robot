import numpy as np
from collections import deque

class HeuristicAgent:
    """
    A heuristic agent that moves towards the pickup zone if it doesn't have an item,
    and towards the dropoff zone if it has an item, using BFS pathfinding to avoid shelves.
    It finds the shortest path considering the obstacles (shelves) and grid boundaries.
    """
    def __init__(self, env):
        self.env = env # Needs environment reference to decode state and get targets
        
    def _bfs_next_action(self, start_r, start_c, target_r, target_c):
        """
        Finds the shortest path from (start_r, start_c) to (target_r, target_c) using BFS,
        avoiding boundaries and shelves. Returns the first action of that path.
        """
        if start_r == target_r and start_c == target_c:
            return None
            
        # Actions: 0: up, 1: right, 2: down, 3: left
        actions = [
            (0, -1, 0),  # up
            (1, 0, 1),   # right
            (2, 1, 0),   # down
            (3, 0, -1)   # left
        ]
        
        queue = deque([(start_r, start_c, [])])
        visited = {(start_r, start_c)}
        
        while queue:
            curr_r, curr_c, path = queue.popleft()
            
            for action_idx, dr, dc in actions:
                next_r = curr_r + dr
                next_c = curr_c + dc
                
                # Check boundaries
                if not (0 <= next_r < self.env.grid_size and 0 <= next_c < self.env.grid_size):
                    continue
                # Check shelves (obstacles)
                if (next_r, next_c) in self.env.shelves:
                    continue
                # Check visited
                if (next_r, next_c) in visited:
                    continue
                    
                new_path = path + [action_idx]
                if next_r == target_r and next_c == target_c:
                    return new_path[0]
                    
                visited.add((next_r, next_c))
                queue.append((next_r, next_c, new_path))
                
        # Fallback if no path is found (e.g. if target is unreachable)
        dr = target_r - start_r
        dc = target_c - start_c
        if abs(dr) >= abs(dc):
            return 2 if dr > 0 else 0
        else:
            return 1 if dc > 0 else 3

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
                
        # Otherwise, find the next step using BFS
        return self._bfs_next_action(r, c, target_r, target_c)
            
    def update(self, *args, **kwargs):
        pass # Heuristic agent doesn't learn

