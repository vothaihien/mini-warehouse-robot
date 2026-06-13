import pytest
import numpy as np
from agents.random_agent import RandomAgent

def test_random_agent_initialization():
    n_actions = 6
    agent = RandomAgent(n_actions)
    assert agent.n_actions == n_actions

def test_random_agent_choose_action():
    n_actions = 6
    agent = RandomAgent(n_actions)
    
    # Check that actions chosen are within valid range
    for _ in range(100):
        action = agent.choose_action(state=0)
        assert 0 <= action < n_actions

def test_random_agent_update():
    n_actions = 6
    agent = RandomAgent(n_actions)
    
    # Update should not raise any errors
    try:
        agent.update(state=0, action=1, reward=10, next_state=1, terminal=False)
    except Exception as e:
        pytest.fail(f"update method raised an exception {e}")
