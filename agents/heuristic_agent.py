# pyrefly: ignore [missing-import]
import numpy as np
import heapq

class HeuristicAgent:
    """
    A heuristic agent that moves towards the pickup zone if it doesn't have an item,
    and towards the dropoff zone if it has an item, using A* pathfinding with Manhattan
    distance heuristic to avoid shelves.
    It finds the shortest path considering the obstacles (shelves) and grid boundaries.
    """
    def __init__(self, env):
        self.env = env # Needs environment reference to decode state and get targets
        
    def _manhattan_next_action(self, start_r, start_c, target_r, target_c):
        """
        Finds the shortest path from (start_r, start_c) to (target_r, target_c) using A* search
        with Manhattan distance heuristic, avoiding boundaries and shelves.
        Returns the first action of that path.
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
        
        def manhattan_distance(r1, c1, r2, c2):
            return abs(r1 - r2) + abs(c1 - c2)
            
        # Priority queue stores: (f_score, g_score, unique_id, curr_r, curr_c, path)
        # We use a simple counter to avoid comparison of lists/tuples in heapq
        counter = 0
        start_h = manhattan_distance(start_r, start_c, target_r, target_c)
        queue = [(start_h, 0, counter, start_r, start_c, [])]
        
        g_scores = {(start_r, start_c): 0}
        
        while queue:
            f, g, _, curr_r, curr_c, path = heapq.heappop(queue)
            
            if curr_r == target_r and curr_c == target_c:
                return path[0]
                
            if g > g_scores.get((curr_r, curr_c), float('inf')):
                continue
                
            for action_idx, dr, dc in actions:
                next_r = curr_r + dr
                next_c = curr_c + dc
                
                # Check boundaries
                if not (0 <= next_r < self.env.grid_size and 0 <= next_c < self.env.grid_size):
                    continue
                # Check shelves (obstacles)
                if (next_r, next_c) in self.env.shelves:
                    continue
                    
                next_g = g + 1
                if next_g < g_scores.get((next_r, next_c), float('inf')):
                    g_scores[(next_r, next_c)] = next_g
                    next_h = manhattan_distance(next_r, next_c, target_r, target_c)
                    next_f = next_g + next_h
                    counter += 1
                    heapq.heappush(queue, (next_f, next_g, counter, next_r, next_c, path + [action_idx]))
                    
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
                
        # Otherwise, find the next step using A* with Manhattan distance
        return self._manhattan_next_action(r, c, target_r, target_c)
            
    def update(self, *args, **kwargs):
        pass # Heuristic agent doesn't learn

class BlindHeuristicAgent:
    """
    Heuristic "MÙ" — chỉ dùng Manhattan distance, KHÔNG biết kệ hàng.
    Giống robot thật khi chưa có bản đồ kho.
    """
    def __init__(self, env):
        self.env = env

    def choose_action(self, state, epsilon=None):
        r, c, has_item, pickup_id, dropoff_id = self.env.decode_state(state)

        if has_item == 0:
            target_r, target_c = self.env.pickup_zones[pickup_id]
        else:
            target_r, target_c = self.env.dropoff_zones[dropoff_id]

        if r == target_r and c == target_c:
            return 4 if has_item == 0 else 5

        dr = target_r - r
        dc = target_c - c

        # Chỉ đi thẳng theo hướng gần đích nhất — KHÔNG tránh kệ
        if abs(dr) >= abs(dc):
            return 2 if dr > 0 else 0   # xuống / lên
        else:
            return 1 if dc > 0 else 3   # phải / trái

    def update(self, *args, **kwargs):
        pass


class StaticPathAgent:
    """
    Tính đường A* MỘT LẦN duy nhất lúc đầu, rồi follow blindly.
    Khi bị trượt bánh -> lạc đường -> không thích nghi được.
    Q-Learning có policy cho MỌI state, kể cả state bất ngờ sau khi trượt.
    """
    def __init__(self, env):
        self.env = env
        self._path = []         
        self._last_has_item = -1 # Biến lưu trạng thái để biết khi nào cần tính path mới

    def _compute_path(self, start_r, start_c, target_r, target_c):
        """Dùng A* tìm toàn bộ đường đi và trả về một mảng actions"""
        if start_r == target_r and start_c == target_c:
            return []
            
        actions = [(0, -1, 0), (1, 0, 1), (2, 1, 0), (3, 0, -1)]
        
        def manhattan_distance(r1, c1, r2, c2):
            return abs(r1 - r2) + abs(c1 - c2)
            
        counter = 0
        start_h = manhattan_distance(start_r, start_c, target_r, target_c)
        queue = [(start_h, 0, counter, start_r, start_c, [])]
        g_scores = {(start_r, start_c): 0}
        
        while queue:
            f, g, _, curr_r, curr_c, path = heapq.heappop(queue)
            
            if curr_r == target_r and curr_c == target_c:
                return path # Trả về toàn bộ danh sách đường đi
                
            if g > g_scores.get((curr_r, curr_c), float('inf')):
                continue
                
            for action_idx, dr, dc in actions:
                next_r = curr_r + dr
                next_c = curr_c + dc
                
                if not (0 <= next_r < self.env.grid_size and 0 <= next_c < self.env.grid_size):
                    continue
                if (next_r, next_c) in self.env.shelves:
                    continue
                    
                next_g = g + 1
                if next_g < g_scores.get((next_r, next_c), float('inf')):
                    g_scores[(next_r, next_c)] = next_g
                    counter += 1
                    next_h = manhattan_distance(next_r, next_c, target_r, target_c)
                    heapq.heappush(queue, (next_g + next_h, next_g, counter, next_r, next_c, path + [action_idx]))
                    
        return []

    def choose_action(self, state, epsilon=None):
        r, c, has_item, pickup_id, dropoff_id = self.env.decode_state(state)

        # Chỉ tính lại path khi trạng thái has_item thay đổi (Vừa mới bắt đầu hoặc vừa bốc hàng xong)
        if self._last_has_item != has_item:
            self._last_has_item = has_item
            if has_item == 0:
                target_r, target_c = self.env.pickup_zones[pickup_id]
            else:
                target_r, target_c = self.env.dropoff_zones[dropoff_id]
                
            self._path = self._compute_path(r, c, target_r, target_c)

        # Ưu tiên bốc/trả hàng nếu đang đứng đúng vị trí
        if has_item == 0 and (r, c) == self.env.pickup_zones[pickup_id]:
            return 4
        if has_item == 1 and (r, c) == self.env.dropoff_zones[dropoff_id]:
            return 5

        # Nhắm mắt đi theo kế hoạch. Nếu hết đường mà chưa tới đích (do trượt bánh lạc mất), cứ đi bừa lên trên (0).
        return self._path.pop(0) if self._path else 0

    def update(self, *args, **kwargs):
        pass