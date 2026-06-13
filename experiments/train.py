import argparse
import sys
import os
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from envs.custom_env import WarehouseEnv
from agents.q_learning import QLearningAgent
from agents.double_q_learning import DoubleQLearningAgent
from agents.sarsa import SarsaAgent
from agents.random_agent import RandomAgent

def train_agent(agent_type, episodes, alpha, gamma, eps_start, eps_end):
    env = WarehouseEnv()
    
    if agent_type == 'q_learning':
        agent = QLearningAgent(env.n_states, env.n_actions, alpha, gamma)
    elif agent_type == 'double_q':
        agent = DoubleQLearningAgent(env.n_states, env.n_actions, alpha, gamma)
    elif agent_type == 'sarsa':
        agent = SarsaAgent(env.n_states, env.n_actions, alpha, gamma)
    elif agent_type == 'random':
        agent = RandomAgent(env.n_actions)
    else:
        raise ValueError("Unknown agent type")
        
    rewards_history = []
    
    for ep in range(episodes):
        state = env.reset()
        total_reward = 0
        terminal = False
        truncated = False
        
        eps = eps_start - (eps_start - eps_end) * (ep / episodes)
        
        # SARSA needs next action initialized
        if agent_type == 'sarsa':
            action = agent.choose_action(state, eps)
        
        while not (terminal or truncated):
            if agent_type == 'sarsa':
                pass # SARSA already chose next action at the end of last loop step
            elif agent_type == 'random':
                action = agent.choose_action(state)
            else:
                action = agent.choose_action(state, eps)
                
            next_state, reward, terminal, truncated, _ = env.step(action)
            
            if agent_type == 'sarsa':
                next_action = agent.choose_action(next_state, eps)
                agent.update(state, action, reward, next_state, next_action, terminal)
                action = next_action
            else:
                agent.update(state, action, reward, next_state, terminal)
                
            state = next_state
            total_reward += reward
            
        rewards_history.append(total_reward)
        if ep % 500 == 0:
            print(f"Episode {ep}, Reward: {total_reward}")
            
    # Save the Q-table
    if not os.path.exists('models'):
        os.makedirs('models')
    
    if agent_type == 'double_q':
        np.save(f"models/{agent_type}_q1.npy", agent.Q1)
        np.save(f"models/{agent_type}_q2.npy", agent.Q2)
    elif agent_type == 'random':
        pass # Random agent doesn't have a Q-table
    else:
        np.save(f"models/{agent_type}_q.npy", agent.Q)
        
    print(f"Training finished. Model saved to models/{agent_type}")
    return rewards_history

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--agent', type=str, required=True, choices=['q_learning', 'double_q', 'sarsa', 'random'])
    parser.add_argument('--episodes', type=int, default=2000)
    args = parser.parse_args()
    
    train_agent(args.agent, args.episodes, 0.1, 0.95, 1.0, 0.05)
