import unittest
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from envs.custom_env import WarehouseEnv

class TestEncoder(unittest.TestCase):
    def setUp(self):
        self.env = WarehouseEnv()
        
    def test_encode_decode_consistency(self):
        """Test if encode_state and decode_state are perfectly inverse operations."""
        for r in range(8):
            for c in range(8):
                for has_item in [0, 1]:
                    for p in range(3):
                        for d in range(3):
                            state_idx = self.env.encode_state(r, c, has_item, p, d)
                            decoded = self.env.decode_state(state_idx)
                            self.assertEqual(decoded, (r, c, has_item, p, d))

if __name__ == '__main__':
    unittest.main()
