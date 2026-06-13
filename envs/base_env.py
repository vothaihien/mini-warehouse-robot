from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any, Optional

class BaseEnv(ABC):
    """
    Abstract base class for custom Reinforcement Learning environments.
    Designed independently without relying on Gymnasium/Gym.
    """
    
    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> int:
        """
        Resets the environment to an initial state.
        
        Args:
            seed (int, optional): Random seed for reproducibility.
            
        Returns:
            state (int): The initial state index.
        """
        pass
        
    @abstractmethod
    def step(self, action: int) -> Tuple[int, float, bool, bool, Dict[str, Any]]:
        """
        Takes a step in the environment.
        
        Args:
            action (int): The action to perform.
            
        Returns:
            next_state (int): The next state index.
            reward (float): The reward obtained.
            terminal (bool): True if the episode reaches a success/failure end state.
            truncated (bool): True if the episode is cut off (e.g., max steps).
            info (dict): Extra debugging or logging information.
        """
        pass
        
    @abstractmethod
    def render(self, mode: str = "human"):
        """
        Renders the current state of the environment.
        """
        pass

    @abstractmethod
    def encode_state(self, *args) -> int:
        """
        Encodes a multidimensional state into a single integer index.
        """
        pass
        
    @abstractmethod
    def decode_state(self, state_idx: int) -> Tuple:
        """
        Decodes a single integer index back into a multidimensional state tuple.
        """
        pass
