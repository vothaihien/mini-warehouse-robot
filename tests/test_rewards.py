import unittest
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from envs.custom_env import WarehouseEnv

class TestRewards(unittest.TestCase):
    def setUp(self):
        self.env = WarehouseEnv()
        
    def test_step_reward(self):
        self.env.reset()
        self.env.r, self.env.c = 0, 0
        _, reward, _, _, _ = self.env.step(1) # Valid move RIGHT
        self.assertEqual(reward, -1.0)
        
    def test_pick_reward(self):
        self.env.reset()
        self.env.has_item = 0
        pr, pc = self.env.pickup_zones[self.env.pickup_id]
        self.env.r, self.env.c = pr, pc
        
        _, reward, _, _, _ = self.env.step(4) # PICK
        self.assertEqual(reward, 10.0)
        self.assertEqual(self.env.has_item, 1)
        
        _, reward, _, _, _ = self.env.step(4) # PICK again (wrong)
        self.assertEqual(reward, -5.0)

    def test_drop_reward_and_terminal(self):
        self.env.reset()
        self.env.has_item = 1
        dr, dc = self.env.dropoff_zones[self.env.dropoff_id]
        self.env.r, self.env.c = dr, dc
        
        _, reward, terminal, _, _ = self.env.step(5) # DROP
        self.assertEqual(reward, 50.0)
        self.assertTrue(terminal)
        self.assertEqual(self.env.has_item, 0)
        
    def test_max_steps_truncation(self):
        self.env.reset()
        self.env.steps = self.env.max_steps - 1
        # Take a valid step that is not terminal
        self.env.r, self.env.c = 0, 0
        _, reward, terminal, truncated, _ = self.env.step(1)
        
        self.assertFalse(terminal)
        self.assertTrue(truncated)
        self.assertEqual(reward, -21.0) # -1 (step) - 20 (truncate)

if __name__ == '__main__':
    unittest.main()
