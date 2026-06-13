import argparse
import sys
import os
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from envs.custom_env import WarehouseEnv
from agents.q_learning import QLearningAgent
from agents.double_q_learning import DoubleQLearningAgent
from agents.sarsa import SarsaAgent
from agents.heuristic_agent import HeuristicAgent
from agents.random_agent import RandomAgent

def evaluate(agent_type, episodes=100):
    env = WarehouseEnv()
    
    if agent_type == 'q_learning':
        agent = QLearningAgent(env.n_states, env.n_actions)
        agent.Q = np.load(f"models/{agent_type}_q.npy")
    elif agent_type == 'double_q':
        agent = DoubleQLearningAgent(env.n_states, env.n_actions)
        agent.Q1 = np.load(f"models/{agent_type}_q1.npy")
        agent.Q2 = np.load(f"models/{agent_type}_q2.npy")
    elif agent_type == 'sarsa':
        agent = SarsaAgent(env.n_states, env.n_actions)
        agent.Q = np.load(f"models/{agent_type}_q.npy")
    elif agent_type == 'heuristic':
        agent = HeuristicAgent(env)
    elif agent_type == 'random':
        agent = RandomAgent(env.n_actions)
    else:
        raise ValueError("Unknown agent")
        
    successes = 0
    total_steps = 0
    total_rewards = 0
    
    for ep in range(episodes):
        state = env.reset()
        terminal = False
        truncated = False
        reward_sum = 0
        
        while not (terminal or truncated):
            if agent_type in ['heuristic', 'random']:
                action = agent.choose_action(state)
            else:
                action = np.argmax(agent.get_q_values()[state]) # Pure greedy
            next_state, reward, terminal, truncated, _ = env.step(action)
            state = next_state
            reward_sum += reward
            
        if terminal:
            successes += 1
        total_steps += env.steps
        total_rewards += reward_sum
        
    print(f"--- Evaluation for {agent_type} ---")
    print(f"Success Rate: {successes / episodes * 100:.1f}%")
    print(f"Avg Steps per episode: {total_steps / episodes:.1f}")
    print(f"Avg Reward per episode: {total_rewards / episodes:.1f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--agent', type=str, required=True, choices=['q_learning', 'double_q', 'sarsa', 'heuristic', 'random'])
    args = parser.parse_args()
    evaluate(args.agent)
