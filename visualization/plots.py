import matplotlib.pyplot as plt
import numpy as np

def plot_learning_curve(rewards, window=50, title="Learning Curve"):
    """
    Plots the learning curve with a moving average.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Raw rewards
    ax.plot(rewards, color='lightgray', label='Raw Rewards', alpha=0.5)
    
    # Moving average
    if len(rewards) >= window:
        smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax.plot(np.arange(window-1, len(rewards)), smoothed, color='blue', label=f'Moving Average (n={window})')
        
    ax.set_title(title)
    ax.set_xlabel('Episodes')
    ax.set_ylabel('Total Reward')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    return fig

def plot_bar_comparison(names, means, stds, ylabel, title="Baseline Comparison"):
    """
    Plots a bar chart comparing different agents with standard deviation error bars.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    x_pos = np.arange(len(names))
    ax.bar(x_pos, means, yerr=stds, align='center', alpha=0.7, ecolor='black', capsize=10)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names)
    ax.set_title(title)
    ax.yaxis.grid(True, alpha=0.3)
    
    return fig
