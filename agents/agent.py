"""
Dueling DQN Agent

Implements the complete DQN training algorithm with:
- Dueling network architecture
- Target network for stability
- Experience replay
- Epsilon-greedy exploration
- Double DQN (optional)

Training follows the Bellman equation:
Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]

With neural networks, we minimize the loss:
L = E[(r + γ max_a' Q_target(s',a') - Q(s,a))²]
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Optional
import os

from agents.network import DuelingDQN, StandardDQN
from agents.replay_buffer import ReplayBuffer


class DQNAgent:
    """
    Deep Q-Network Agent with Dueling architecture.
    
    Implements DQN with:
    - Dueling network (or standard DQN)
    - Target network
    - Experience replay
    - Epsilon-greedy exploration
    - Double DQN option
    """
    
    def __init__(
        self,
        state_size: int,
        action_size: int,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_size: int = 10000,
        batch_size: int = 32,
        target_update_freq: int = 1000,
        use_dueling: bool = True,
        use_double_dqn: bool = True,
        device: Optional[str] = None,
        seed: int = 42
    ):
        """
        Initialize DQN Agent.
        
        Args:
            state_size: Dimension of state space
            action_size: Number of possible actions
            learning_rate: Learning rate for optimizer
            gamma: Discount factor for future rewards
            epsilon_start: Initial exploration rate
            epsilon_end: Minimum exploration rate
            epsilon_decay: Epsilon decay rate per episode
            buffer_size: Size of replay buffer
            batch_size: Batch size for training
            target_update_freq: Steps between target network updates
            use_dueling: Whether to use Dueling architecture
            use_double_dqn: Whether to use Double DQN
            device: Device to run on ('cuda', 'mps', or 'cpu')
            seed: Random seed
        """
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.use_double_dqn = use_double_dqn
        
        # Set device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Initialize networks
        NetworkClass = DuelingDQN if use_dueling else StandardDQN
        self.policy_net = NetworkClass(state_size, action_size, seed=seed).to(self.device)
        self.target_net = NetworkClass(state_size, action_size, seed=seed).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Target network in eval mode
        
        # Optimizer and loss
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.criterion = nn.SmoothL1Loss()  # Huber loss
        
        # Replay buffer
        self.memory = ReplayBuffer(buffer_size=buffer_size, seed=seed)
        
        # Training tracking
        self.steps_done = 0
        self.episodes_done = 0
        self.losses = []
        
        # Set seeds
        torch.manual_seed(seed)
        np.random.seed(seed)
        
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            state: Current state observation
            training: Whether in training mode (uses epsilon-greedy)
            
        Returns:
            Selected action index
        """
        # Epsilon-greedy exploration (only during training)
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_size)
        
        # Greedy action selection
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return q_values.argmax(dim=1).item()
    
    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool
    ):
        """
        Store experience in replay buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
        """
        self.memory.add(state, action, reward, next_state, done)
    
    def train_step(self) -> Optional[float]:
        """
        Perform one training step (if enough experiences available).
        
        Returns:
            Loss value if training performed, None otherwise
        """
        # Check if enough experiences in buffer
        if not self.memory.is_ready(self.batch_size):
            return None
        
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # Compute current Q values: Q(s, a)
        current_q_values = self.policy_net(states).gather(1, actions)
        
        # Compute target Q values
        with torch.no_grad():
            if self.use_double_dqn:
                # Double DQN: use policy net to select action, target net to evaluate
                next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q_values = self.target_net(next_states).gather(1, next_actions)
            else:
                # Standard DQN: max Q value from target network
                next_q_values = self.target_net(next_states).max(dim=1, keepdim=True)[0]
            
            # Target: r + γ * max_a' Q_target(s', a') * (1 - done)
            target_q_values = rewards + self.gamma * next_q_values * (1 - dones)
        
        # Compute loss
        loss = self.criterion(current_q_values, target_q_values)
        
        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        
        # Update target network periodically
        self.steps_done += 1
        if self.steps_done % self.target_update_freq == 0:
            self.update_target_network()
        
        # Track loss
        loss_value = loss.item()
        self.losses.append(loss_value)
        
        return loss_value
    
    def update_target_network(self):
        """Update target network with policy network weights."""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.episodes_done += 1
    
    def save(self, filepath: str):
        """
        Save agent state to file.
        
        Args:
            filepath: Path to save checkpoint
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        checkpoint = {
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps_done': self.steps_done,
            'episodes_done': self.episodes_done,
            'losses': self.losses,
            'state_size': self.state_size,
            'action_size': self.action_size,
            'gamma': self.gamma,
            'use_double_dqn': self.use_double_dqn
        }
        
        torch.save(checkpoint, filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """
        Load agent state from file.
        
        Args:
            filepath: Path to checkpoint file
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.steps_done = checkpoint['steps_done']
        self.episodes_done = checkpoint['episodes_done']
        self.losses = checkpoint.get('losses', [])
        
        print(f"Model loaded from {filepath}")
        print(f"  Episodes: {self.episodes_done}, Steps: {self.steps_done}, Epsilon: {self.epsilon:.4f}")
    
    def get_stats(self) -> dict:
        """
        Get agent training statistics.
        
        Returns:
            Dictionary with training stats
        """
        return {
            'epsilon': self.epsilon,
            'steps_done': self.steps_done,
            'episodes_done': self.episodes_done,
            'buffer_size': len(self.memory),
            'avg_loss': np.mean(self.losses[-100:]) if self.losses else 0.0
        }


def test_agent():
    """Test function for DQN agent."""
    print("Testing DQN Agent...")
    
    # Create agent
    state_size = 50
    action_size = 4
    agent = DQNAgent(
        state_size=state_size,
        action_size=action_size,
        buffer_size=1000,
        batch_size=32
    )
    
    print(f"Agent initialized on device: {agent.device}")
    print(f"State size: {state_size}, Action size: {action_size}")
    
    # Simulate some experiences
    for i in range(100):
        state = np.random.rand(state_size)
        action = agent.select_action(state, training=True)
        reward = np.random.randn()
        next_state = np.random.rand(state_size)
        done = False
        
        agent.store_transition(state, action, reward, next_state, done)
    
    print(f"Stored {len(agent.memory)} experiences")
    
    # Train for a few steps
    losses = []
    for _ in range(10):
        loss = agent.train_step()
        if loss is not None:
            losses.append(loss)
    
    print(f"Trained for {len(losses)} steps")
    print(f"Average loss: {np.mean(losses):.4f}")
    
    # Test save/load
    agent.save("test_checkpoint.pth")
    agent.load("test_checkpoint.pth")
    
    # Get stats
    stats = agent.get_stats()
    print(f"Agent stats: {stats}")
    
    # Cleanup
    if os.path.exists("test_checkpoint.pth"):
        os.remove("test_checkpoint.pth")
    
    print("\n✓ Agent tests passed!")


if __name__ == "__main__":
    test_agent()
