"""
Dueling Deep Q-Network Architecture

Implements the Dueling DQN network that separately estimates:
- V(s): Value of being in state s
- A(s,a): Advantage of taking action a in state s

Q(s,a) = V(s) + [A(s,a) - mean(A(s,·))]

Reference: Wang et al. (2016) "Dueling Network Architectures for Deep Reinforcement Learning"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class DuelingDQN(nn.Module):
    """
    Dueling Deep Q-Network with separate value and advantage streams.
    
    Architecture:
    - Input layer: state_size
    - Shared hidden layers: [256, 256, 128] with ReLU
    - Split into two streams after last shared layer:
        * Value stream: 128 -> 1
        * Advantage stream: 128 -> num_actions
    - Combine: Q(s,a) = V(s) + [A(s,a) - mean(A(s,·))]
    """
    
    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_layers: Tuple[int, ...] = (256, 256, 128),
        seed: int = 42
    ):
        """
        Initialize Dueling DQN network.
        
        Args:
            state_size: Dimension of state space
            action_size: Number of possible actions
            hidden_layers: Tuple of hidden layer sizes
            seed: Random seed for reproducibility
        """
        super(DuelingDQN, self).__init__()
        
        torch.manual_seed(seed)
        
        self.state_size = state_size
        self.action_size = action_size
        
        # Shared feature layers
        layers = []
        input_dim = state_size
        
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        self.feature_layer = nn.Sequential(*layers)
        
        # Value stream: V(s)
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_layers[-1], 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        # Advantage stream: A(s,a)
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_layers[-1], 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            state: Input state tensor of shape (batch_size, state_size)
            
        Returns:
            Q-values for all actions, shape (batch_size, action_size)
        """
        # Shared feature extraction
        features = self.feature_layer(state)
        
        # Value stream: V(s)
        value = self.value_stream(features)
        
        # Advantage stream: A(s,a)
        advantage = self.advantage_stream(features)
        
        # Combine: Q(s,a) = V(s) + [A(s,a) - mean(A(s,·))]
        # This ensures that the advantage has zero mean for identifiability
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        
        return q_values
    
    def get_action(self, state: torch.Tensor) -> int:
        """
        Get greedy action for a single state (used during evaluation).
        
        Args:
            state: Input state tensor of shape (state_size,) or (1, state_size)
            
        Returns:
            Action index with highest Q-value
        """
        with torch.no_grad():
            if state.dim() == 1:
                state = state.unsqueeze(0)
            q_values = self.forward(state)
            return q_values.argmax(dim=1).item()


class StandardDQN(nn.Module):
    """
    Standard Deep Q-Network (for comparison).
    
    Architecture: [256, 256, 128] hidden layers with ReLU activation.
    """
    
    def __init__(
        self,
        state_size: int,
        action_size: int,
        hidden_layers: Tuple[int, ...] = (256, 256, 128),
        seed: int = 42
    ):
        """
        Initialize standard DQN network.
        
        Args:
            state_size: Dimension of state space
            action_size: Number of possible actions
            hidden_layers: Tuple of hidden layer sizes
            seed: Random seed for reproducibility
        """
        super(StandardDQN, self).__init__()
        
        torch.manual_seed(seed)
        
        self.state_size = state_size
        self.action_size = action_size
        
        # Build sequential network
        layers = []
        input_dim = state_size
        
        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(input_dim, action_size))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            state: Input state tensor of shape (batch_size, state_size)
            
        Returns:
            Q-values for all actions, shape (batch_size, action_size)
        """
        return self.network(state)
    
    def get_action(self, state: torch.Tensor) -> int:
        """
        Get greedy action for a single state.
        
        Args:
            state: Input state tensor of shape (state_size,) or (1, state_size)
            
        Returns:
            Action index with highest Q-value
        """
        with torch.no_grad():
            if state.dim() == 1:
                state = state.unsqueeze(0)
            q_values = self.forward(state)
            return q_values.argmax(dim=1).item()


def test_network():
    """Test function for network architectures."""
    print("Testing Dueling DQN Network...")
    
    # Create dummy data
    state_size = 50
    action_size = 4
    batch_size = 32
    
    # Initialize network
    dueling_net = DuelingDQN(state_size, action_size)
    standard_net = StandardDQN(state_size, action_size)
    
    # Create random state
    dummy_state = torch.randn(batch_size, state_size)
    
    # Forward pass
    dueling_output = dueling_net(dummy_state)
    standard_output = standard_net(dummy_state)
    
    print(f"Dueling DQN output shape: {dueling_output.shape}")
    print(f"Standard DQN output shape: {standard_output.shape}")
    
    # Test single state action selection
    single_state = torch.randn(state_size)
    dueling_action = dueling_net.get_action(single_state)
    standard_action = standard_net.get_action(single_state)
    
    print(f"Dueling DQN selected action: {dueling_action}")
    print(f"Standard DQN selected action: {standard_action}")
    
    # Count parameters
    dueling_params = sum(p.numel() for p in dueling_net.parameters())
    standard_params = sum(p.numel() for p in standard_net.parameters())
    
    print(f"\nDueling DQN parameters: {dueling_params:,}")
    print(f"Standard DQN parameters: {standard_params:,}")
    
    print("\n✓ Network tests passed!")


if __name__ == "__main__":
    test_network()
