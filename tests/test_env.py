import unittest
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from envs.custom_env import WarehouseEnv

class TestEnv(unittest.TestCase):
    def setUp(self):
        self.env = WarehouseEnv()
        
    def test_boundary(self):
        """Test that agent cannot move outside the grid."""
        self.env.reset(seed=42)
        # Force position to top-left
        self.env.r, self.env.c = 0, 0
        _, reward, _, _, _ = self.env.step(0) # UP
        self.assertEqual(self.env.r, 0, "Agent moved out of bounds (up)!")
        self.assertEqual(reward, -10.0, "Penalty for boundary hit not applied")
        
        _, reward, _, _, _ = self.env.step(3) # LEFT
        self.assertEqual(self.env.c, 0, "Agent moved out of bounds (left)!")
        
    def test_invalid_action_shelf(self):
        """Test that agent cannot move into a shelf."""
        self.env.reset()
        # Find a shelf and place robot next to it
        shelf_r, shelf_c = self.env.shelves[0]
        self.env.r, self.env.c = shelf_r - 1, shelf_c # directly above shelf
        
        _, reward, _, _, _ = self.env.step(2) # DOWN into shelf
        self.assertEqual((self.env.r, self.env.c), (shelf_r - 1, shelf_c), "Agent moved into a shelf!")
        self.assertEqual(reward, -10.0, "Penalty for hitting shelf not applied")

    def test_seed_reproducibility(self):
        """Test if the same seed yields the same initial state."""
        state1 = self.env.reset(seed=999)
        state2 = self.env.reset(seed=999)
        self.assertEqual(state1, state2, "Seed reproducibility failed!")

if __name__ == '__main__':
    unittest.main()
