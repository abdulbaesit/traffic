"""
Experience Replay Buffer

Stores transitions (s, a, r, s', done) for off-policy learning.
Enables random sampling to break correlation between consecutive experiences.
"""

import numpy as np
import random
from collections import deque
from typing import Tuple, List


class ReplayBuffer:
    """
    Fixed-size circular buffer to store experience tuples.
    
    Implements uniform random sampling for breaking temporal correlations.
    """
    
    def __init__(self, buffer_size: int = 10000, seed: int = 42):
        """
        Initialize replay buffer.
        
        Args:
            buffer_size: Maximum number of experiences to store
            seed: Random seed for reproducibility
        """
        self.buffer = deque(maxlen=buffer_size)
        self.buffer_size = buffer_size
        random.seed(seed)
        np.random.seed(seed)
        
    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """
        Add a new experience to buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
        """
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
        
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        Randomly sample a batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones) as numpy arrays
        """
        experiences = random.sample(self.buffer, k=batch_size)
        
        states = np.array([e[0] for e in experiences], dtype=np.float32)
        actions = np.array([e[1] for e in experiences], dtype=np.int64)
        rewards = np.array([e[2] for e in experiences], dtype=np.float32)
        next_states = np.array([e[3] for e in experiences], dtype=np.float32)
        dones = np.array([e[4] for e in experiences], dtype=np.float32)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        """Return current size of buffer."""
        return len(self.buffer)
    
    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough experiences for sampling."""
        return len(self.buffer) >= batch_size


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer (optional enhancement).
    
    Samples experiences based on their TD error magnitude.
    Higher priority given to experiences with larger learning potential.
    
    Reference: Schaul et al. (2015) "Prioritized Experience Replay"
    """
    
    def __init__(
        self,
        buffer_size: int = 10000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 100000,
        seed: int = 42
    ):
        """
        Initialize prioritized replay buffer.
        
        Args:
            buffer_size: Maximum number of experiences to store
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling correction
            beta_frames: Number of frames over which to anneal beta to 1.0
            seed: Random seed
        """
        self.buffer = deque(maxlen=buffer_size)
        self.priorities = deque(maxlen=buffer_size)
        self.buffer_size = buffer_size
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 0
        
        random.seed(seed)
        np.random.seed(seed)
        
    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        priority: float = None
    ):
        """
        Add experience with priority.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
            priority: Priority value (if None, use max priority)
        """
        max_priority = max(self.priorities) if self.priorities else 1.0
        
        if priority is None:
            priority = max_priority
            
        experience = (state, action, reward, next_state, done)
        self.buffer.append(experience)
        self.priorities.append(priority)
        
    def sample(self, batch_size: int) -> Tuple[np.ndarray, ...]:
        """
        Sample batch based on priorities.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones, indices, weights)
        """
        # Calculate sampling probabilities
        priorities_array = np.array(self.priorities, dtype=np.float32)
        probabilities = priorities_array ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices based on priorities
        indices = np.random.choice(
            len(self.buffer),
            size=batch_size,
            replace=False,
            p=probabilities
        )
        
        # Get experiences
        experiences = [self.buffer[idx] for idx in indices]
        
        # Calculate importance sampling weights
        beta = min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)
        weights = (len(self.buffer) * probabilities[indices]) ** (-beta)
        weights /= weights.max()  # Normalize by max weight
        
        self.frame += 1
        
        states = np.array([e[0] for e in experiences], dtype=np.float32)
        actions = np.array([e[1] for e in experiences], dtype=np.int64)
        rewards = np.array([e[2] for e in experiences], dtype=np.float32)
        next_states = np.array([e[3] for e in experiences], dtype=np.float32)
        dones = np.array([e[4] for e in experiences], dtype=np.float32)
        
        return states, actions, rewards, next_states, dones, indices, weights
    
    def update_priorities(self, indices: List[int], priorities: np.ndarray):
        """
        Update priorities for sampled experiences.
        
        Args:
            indices: Indices of experiences to update
            priorities: New priority values (typically TD errors)
        """
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
            
    def __len__(self) -> int:
        """Return current size of buffer."""
        return len(self.buffer)
    
    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough experiences for sampling."""
        return len(self.buffer) >= batch_size


def test_replay_buffer():
    """Test function for replay buffers."""
    print("Testing Replay Buffers...")
    
    # Test standard replay buffer
    buffer = ReplayBuffer(buffer_size=100)
    
    # Add dummy experiences
    for i in range(50):
        state = np.random.rand(10)
        action = np.random.randint(0, 4)
        reward = np.random.randn()
        next_state = np.random.rand(10)
        done = False
        
        buffer.add(state, action, reward, next_state, done)
    
    print(f"Buffer size: {len(buffer)}")
    print(f"Is ready for batch_size=32: {buffer.is_ready(32)}")
    
    # Sample batch
    if buffer.is_ready(32):
        states, actions, rewards, next_states, dones = buffer.sample(32)
        print(f"Sampled batch shapes:")
        print(f"  States: {states.shape}")
        print(f"  Actions: {actions.shape}")
        print(f"  Rewards: {rewards.shape}")
        print(f"  Next states: {next_states.shape}")
        print(f"  Dones: {dones.shape}")
    
    # Test prioritized replay buffer
    print("\nTesting Prioritized Replay Buffer...")
    pri_buffer = PrioritizedReplayBuffer(buffer_size=100)
    
    for i in range(50):
        state = np.random.rand(10)
        action = np.random.randint(0, 4)
        reward = np.random.randn()
        next_state = np.random.rand(10)
        done = False
        
        pri_buffer.add(state, action, reward, next_state, done)
    
    print(f"Prioritized buffer size: {len(pri_buffer)}")
    
    if pri_buffer.is_ready(32):
        states, actions, rewards, next_states, dones, indices, weights = pri_buffer.sample(32)
        print(f"Sampled batch with priorities:")
        print(f"  States: {states.shape}")
        print(f"  Weights: {weights.shape}")
        print(f"  Weight range: [{weights.min():.3f}, {weights.max():.3f}]")
        
        # Update priorities
        new_priorities = np.random.rand(32) * 10
        pri_buffer.update_priorities(indices, new_priorities)
        print(f"  Priorities updated for {len(indices)} experiences")
    
    print("\n✓ Replay buffer tests passed!")


if __name__ == "__main__":
    test_replay_buffer()
