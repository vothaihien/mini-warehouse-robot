import unittest
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from envs.custom_env import WarehouseEnv
from agents.heuristic_agent import HeuristicAgent

class TestHeuristicAgent(unittest.TestCase):
    def setUp(self):
        self.env = WarehouseEnv()
        self.agent = HeuristicAgent(self.env)
        
    def test_shortest_path_no_obstacles(self):
        """Test BFS finds the straight line path when no obstacles are in the way."""
        # Row 0 from col 0 to col 3 (pickup_zones[0] is (0,3))
        # There are no shelves in row 0
        self.env.reset(seed=42)
        self.env.r, self.env.c = 0, 0
        self.env.has_item = 0
        self.env.pickup_id = 0 # target is (0, 3)
        
        # Next action from (0,0) to (0,3) should be 1 (RIGHT)
        state = self.env._get_state()
        action = self.agent.choose_action(state)
        self.assertEqual(action, 1, "Should move RIGHT when target is directly to the right")

    def test_obstacle_avoidance(self):
        """Test BFS avoids shelf obstacles."""
        self.env.reset()
        # Shelf is at (1, 1). Let's put agent at (2, 1) and target at (0, 1)
        # Directly moving UP (action 0) would hit the shelf.
        # So it must choose another action (e.g. RIGHT or LEFT to go around).
        self.env.r, self.env.c = 2, 1
        self.env.pickup_zones = [(0, 1)]
        self.env.pickup_id = 0
        self.env.has_item = 0
        
        state = self.env._get_state()
        action = self.agent.choose_action(state)
        self.assertNotEqual(action, 0, "Agent chose to move UP directly into a shelf!")
        
    def test_full_episode_success(self):
        """Test that the HeuristicAgent completes episodes successfully and never hits obstacles."""
        for seed in range(50): # test over 50 different environments
            state = self.env.reset(seed=seed)
            terminal = False
            truncated = False
            
            while not (terminal or truncated):
                action = self.agent.choose_action(state)
                next_state, reward, terminal, truncated, _ = self.env.step(action)
                
                # If reward is -10.0, the agent hit a boundary or a shelf
                self.assertNotEqual(reward, -10.0, f"Agent hit an obstacle or boundary at state {state} taking action {action} with seed {seed}")
                state = next_state
                
            self.assertTrue(terminal, f"Agent failed to reach terminal state within max steps with seed {seed}")

if __name__ == '__main__':
    unittest.main()
