import sys
import os
import numpy as np
import itertools

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from experiments.train import train_agent
from experiments.evaluate import evaluate

def hyperparameter_sweep():
    alphas = [0.05, 0.1, 0.2]
    gammas = [0.9, 0.95, 0.99]
    eps_starts = [1.0]
    eps_ends = [0.01, 0.05, 0.1]
    
    best_reward = -float('inf')
    best_params = None
    
    print("Starting hyperparameter sweep for Double Q-Learning...")
    
    for alpha, gamma, eps_start, eps_end in itertools.product(alphas, gammas, eps_starts, eps_ends):
        # We run for fewer episodes during sweep to save time
        rewards = train_agent('double_q', 500, alpha, gamma, eps_start, eps_end)
        
        # Evaluate performance on last 100 episodes
        avg_reward = np.mean(rewards[-100:])
        print(f"Params (a={alpha}, g={gamma}, es={eps_start}, ee={eps_end}) -> Avg Reward: {avg_reward:.2f}")
        
        if avg_reward > best_reward:
            best_reward = avg_reward
            best_params = (alpha, gamma, eps_start, eps_end)
            
    print("\n--- Sweep Finished ---")
    print(f"Best Params: alpha={best_params[0]}, gamma={best_params[1]}, eps_start={best_params[2]}, eps_end={best_params[3]}")
    print(f"Best Avg Reward: {best_reward:.2f}")

if __name__ == '__main__':
    hyperparameter_sweep()
