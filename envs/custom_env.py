import numpy as np
from typing import Tuple, Dict, Any, Optional
from .base_env import BaseEnv

class WarehouseEnv(BaseEnv):
    """
    Mini-Warehouse Environment.
    State representation: (r, c, has_item, pickup_id, dropoff_id)
    """
    def __init__(self, max_steps: int = 150):
        self.grid_size = 8
        self.max_steps = max_steps
        
        # Default Layout
        self.pickup_zones = [(0, 3), (7, 2), (7, 6)]
        self.dropoff_zones = [(3, 0), (3, 7), (0, 7)]
        
        self.shelves = [
            (0, 2),                          # Dòng 1 (Cột 3)
            (1, 5), (1, 6),                  # Dòng 2 (Cột 3, 6, 7)
            (2, 1), (2, 2),                  # Dòng 3 (Cột 2, 3, 6)
            (3, 4), (3, 5),                  # Dòng 4 (Cột 5, 6)
            (4, 0), (4, 2), (4, 7),          # Dòng 5 (Cột 1, 2, 3, 8)
            (5, 2), (5, 3), (5, 4), (5, 5),  # Dòng 6 (Cột 3, 4, 5, 6)
            (6, 5),                          # Dòng 7 (Cột 6)
            (7, 1)                           # Dòng 8 (Cột 2)
        ]

        # 🧱 THÊM MỚI: Tọa độ các vùng lầy (Traps)
        self.mud_zones = [(2, 3), (2, 5), (4, 1)]
        
        self.n_states = 8 * 8 * 2 * 3 * 3
        self.n_actions = 6
        
        self.reset()
        
    def reset(self, seed: Optional[int] = None) -> int:
        if seed is not None:
            np.random.seed(seed)
            
        # Random initial position (not on a shelf)
        while True:
            self.r = np.random.randint(0, self.grid_size)
            self.c = np.random.randint(0, self.grid_size)
            if (self.r, self.c) not in self.shelves:
                break
                
        self.has_item = 0
        self.pickup_id = np.random.randint(0, len(self.pickup_zones))
        self.dropoff_id = np.random.randint(0, len(self.dropoff_zones))
        self.steps = 0
        
        return self._get_state()
        
    def encode_state(self, r: int, c: int, has_item: int, pickup_id: int, dropoff_id: int) -> int:
        st = r
        st = st * 8 + c
        st = st * 2 + has_item
        st = st * 3 + pickup_id
        st = st * 3 + dropoff_id
        return st
        
    def decode_state(self, state: int) -> Tuple[int, int, int, int, int]:
        dropoff_id = state % 3
        state //= 3
        pickup_id = state % 3
        state //= 3
        has_item = state % 2
        state //= 2
        c = state % 8
        state //= 8
        r = state
        return (r, c, has_item, pickup_id, dropoff_id)
        
    def _get_state(self) -> int:
        return self.encode_state(self.r, self.c, self.has_item, self.pickup_id, self.dropoff_id)

    def step(self, action: int) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        self.steps += 1
        reward = -1.0 # step penalty
        terminal = False
        truncated = False

        # ==========================================
        # ⚠️ YẾU TỐ MÔI TRƯỜNG BẤT ĐỊNH (STOCHASTIC)
        # ==========================================
        # Chỉ áp dụng trượt cho các hành động di chuyển (0: up, 1: right, 2: down, 3: left)
        if action in [0, 1, 2, 3]:
            slip_probability = 0.1  # 20% xác suất bị trượt bánh
            if np.random.rand() < slip_probability:
                # Nếu đang đi dọc (Lên/Xuống), trượt sang ngang (Trái/Phải)
                if action in [0, 2]:
                    action = np.random.choice([1, 3])
                # Nếu đang đi ngang (Trái/Phải), trượt dọc (Lên/Xuống)
                else:
                    action = np.random.choice([0, 2])
        
        new_r, new_c = self.r, self.c
        
        # 0: up, 1: right, 2: down, 3: left, 4: pick, 5: drop
        if action == 0:
            new_r -= 1
        elif action == 1:
            new_c += 1
        elif action == 2:
            new_r += 1
        elif action == 3:
            new_c -= 1
            
        if action in [0, 1, 2, 3]:
            # Check boundaries and shelves
            if new_r < 0 or new_r >= self.grid_size or new_c < 0 or new_c >= self.grid_size or (new_r, new_c) in self.shelves:
                reward = -10.0
            else:
                self.r, self.c = new_r, new_c

                # 🧱 THÊM MỚI: Phạt nặng nếu đi vào vùng lầy
                if (self.r, self.c) in self.mud_zones:
                    reward -= 8.0  # Bước đi thường tốn -1đ, cộng thêm -8đ là -9đ cho ô này
                
        elif action == 4: # Pick
            if self.has_item == 0 and (self.r, self.c) == self.pickup_zones[self.pickup_id]:
                self.has_item = 1
                reward = 10.0
            else:
                reward = -5.0
                
        elif action == 5: # Drop
            if self.has_item == 1 and (self.r, self.c) == self.dropoff_zones[self.dropoff_id]:
                self.has_item = 0
                reward = 50.0
                terminal = True
            else:
                reward = -10.0
                
        if self.steps >= self.max_steps and not terminal:
            truncated = True
            reward -= 20.0
            
        info = {
            'r': self.r, 'c': self.c, 
            'has_item': self.has_item, 
            'pickup_id': self.pickup_id, 
            'dropoff_id': self.dropoff_id,
            'steps': self.steps
        }
        return self._get_state(), float(reward), terminal, truncated, info

    def render(self, mode: str = "human"):
        if mode == "human":
            print(f"Step: {self.steps}, Pos: ({self.r}, {self.c}), Item: {self.has_item}")
        else:
            pass
