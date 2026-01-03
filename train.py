"""
Training Script for Dueling DQN Traffic Signal Control

Trains the agent on SUMO simulation environment.
Logs metrics and saves checkpoints periodically.
"""

import os
import sys
import argparse
import numpy as np
import torch
from tqdm import tqdm
from datetime import datetime
import json

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.sumo_env import make_sumo_env
from env.multi_tls_env import make_multi_tls_env
from agents.agent import DQNAgent


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train Dueling DQN for Traffic Signal Control')
    
    # Environment parameters
    parser.add_argument('--net-file', type=str, default='net/intersection.net.xml',
                        help='Path to SUMO network file')
    parser.add_argument('--route-file', type=str, default='routes/traffic.rou.xml',
                        help='Path to SUMO route file')
    parser.add_argument('--config-file', type=str, default=None,
                        help='Path to SUMO config file (optional)')
    parser.add_argument('--gui', action='store_true',
                        help='Use SUMO GUI')
    parser.add_argument('--multi-intersection', action='store_true',
                        help='Use multi-intersection environment (3 TLS)')
    
    # Training parameters
    parser.add_argument('--episodes', type=int, default=500,
                        help='Number of training episodes')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99,
                        help='Discount factor')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Training batch size')
    parser.add_argument('--buffer-size', type=int, default=10000,
                        help='Replay buffer size')
    parser.add_argument('--epsilon-start', type=float, default=1.0,
                        help='Initial exploration rate')
    parser.add_argument('--epsilon-end', type=float, default=0.01,
                        help='Final exploration rate')
    parser.add_argument('--epsilon-decay', type=float, default=0.995,
                        help='Epsilon decay rate per episode')
    parser.add_argument('--target-update', type=int, default=1000,
                        help='Target network update frequency')
    
    # Checkpointing
    parser.add_argument('--save-dir', type=str, default='models',
                        help='Directory to save models')
    parser.add_argument('--save-freq', type=int, default=50,
                        help='Save checkpoint every N episodes')
    parser.add_argument('--log-dir', type=str, default='logs',
                        help='Directory to save training logs')
    
    # Agent architecture
    parser.add_argument('--use-dueling', action='store_true', default=True,
                        help='Use Dueling DQN architecture')
    parser.add_argument('--use-double-dqn', action='store_true', default=True,
                        help='Use Double DQN')
    
    # Misc
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda, mps, cpu)')
    
    return parser.parse_args()


def train(args):
    """Main training loop."""
    
    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    # Create timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"dueling_dqn_{timestamp}"
    
    # Save hyperparameters
    with open(os.path.join(args.log_dir, f"{run_name}_config.json"), 'w') as f:
        json.dump(vars(args), f, indent=4)
    
    print("=" * 80)
    print(f"Training Dueling DQN for Traffic Signal Control")
    print(f"Run: {run_name}")
    print("=" * 80)
    print(f"Multi-intersection: {args.multi_intersection}")
    print(f"Network file: {args.net_file}")
    print(f"Route file: {args.route_file}")
    print(f"Config file: {args.config_file}")
    print(f"Episodes: {args.episodes}")
    print(f"Learning rate: {args.lr}")
    print(f"Gamma: {args.gamma}")
    print(f"Batch size: {args.batch_size}")
    print(f"Buffer size: {args.buffer_size}")
    print(f"Epsilon: {args.epsilon_start} → {args.epsilon_end} (decay: {args.epsilon_decay})")
    print(f"Use Dueling: {args.use_dueling}")
    print(f"Use Double DQN: {args.use_double_dqn}")
    print("=" * 80)
    
    # Create environment
    print("\nInitializing SUMO environment...")
    
    if args.multi_intersection:
        # Use multi-intersection environment with 3 TLS
        if args.net_file == 'net/intersection.net.xml':
            args.net_file = 'net/3intersections.net.xml'
        if args.route_file == 'routes/traffic.rou.xml':
            args.route_file = 'routes/traffic_3intersections.rou.xml'
        if args.config_file is None:
            args.config_file = 'config/3intersections.sumocfg'
        
        env = make_multi_tls_env(
            net_file=args.net_file,
            route_file=args.route_file,
            config_file=args.config_file,
            use_gui=args.gui,
            num_seconds=3600,
            sumo_seed=args.seed
        )
        print(f"Multi-TLS environment with {env.num_tls} traffic lights")
    else:
        # Use single intersection environment
        env = make_sumo_env(
            net_file=args.net_file,
            route_file=args.route_file,
            use_gui=args.gui,
            num_seconds=3600,
            sumo_seed=args.seed
        )
    
    state_size = env.observation_space_size
    action_size = env.action_space_size
    
    print(f"State size: {state_size}")
    print(f"Action size: {action_size}")
    
    # Create agent
    print("\nInitializing agent...")
    agent = DQNAgent(
        state_size=state_size,
        action_size=action_size,
        learning_rate=args.lr,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay=args.epsilon_decay,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        target_update_freq=args.target_update,
        use_dueling=args.use_dueling,
        use_double_dqn=args.use_double_dqn,
        device=args.device,
        seed=args.seed
    )
    
    # Training metrics
    episode_rewards = []
    episode_waiting_times = []
    episode_queue_lengths = []
    episode_throughputs = []
    episode_losses = []
    
    best_reward = -float('inf')
    
    # Training loop
    print("\nStarting training...\n")
    
    for episode in range(1, args.episodes + 1):
        # Reset environment
        state = env.reset()
        episode_reward = 0
        episode_loss = []
        steps = 0
        
        # Episode loop
        done = False
        with tqdm(total=3600, desc=f"Episode {episode}/{args.episodes}", leave=False) as pbar:
            while not done:
                # Select action
                action = agent.select_action(state, training=True)
                
                # Take step
                next_state, reward, done, info = env.step(action)
                
                # Store transition
                agent.store_transition(state, action, reward, next_state, done)
                
                # Train agent
                loss = agent.train_step()
                if loss is not None:
                    episode_loss.append(loss)
                
                # Update state and metrics
                state = next_state
                episode_reward += reward
                steps += 1
                
                # Update progress bar
                pbar.update(info['step'] - pbar.n)
                pbar.set_postfix({
                    'reward': f'{episode_reward:.1f}',
                    'waiting': f'{info["waiting_time"]:.1f}',
                    'queue': info["queue_length"],
                    'ε': f'{agent.epsilon:.3f}'
                })
        
        # Get final metrics
        metrics = env.get_metrics()
        
        # Decay epsilon
        agent.decay_epsilon()
        
        # Record metrics
        episode_rewards.append(episode_reward)
        episode_waiting_times.append(metrics['total_waiting_time'])
        episode_queue_lengths.append(metrics['total_queue_length'])
        episode_throughputs.append(metrics['throughput'])
        episode_losses.append(np.mean(episode_loss) if episode_loss else 0.0)
        
        # Print episode summary
        print(f"\nEpisode {episode}/{args.episodes}")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Waiting Time: {metrics['total_waiting_time']:.2f}s")
        print(f"  Queue Length: {metrics['total_queue_length']:.1f}")
        print(f"  Throughput: {metrics['throughput']} vehicles")
        print(f"  Loss: {episode_losses[-1]:.4f}")
        print(f"  Epsilon: {agent.epsilon:.4f}")
        print(f"  Buffer: {len(agent.memory)}/{args.buffer_size}")
        
        # Save checkpoint
        if episode % args.save_freq == 0:
            checkpoint_path = os.path.join(args.save_dir, f"{run_name}_ep{episode}.pth")
            agent.save(checkpoint_path)
            print(f"  ✓ Checkpoint saved: {checkpoint_path}")
        
        # Save best model
        if episode_reward > best_reward:
            best_reward = episode_reward
            best_path = os.path.join(args.save_dir, f"{run_name}_best.pth")
            agent.save(best_path)
            print(f"  ✓ New best model saved: {best_path} (reward: {best_reward:.2f})")
        
        # Save training metrics
        if episode % 10 == 0:
            metrics_path = os.path.join(args.log_dir, f"{run_name}_metrics.npz")
            np.savez(
                metrics_path,
                episode_rewards=episode_rewards,
                episode_waiting_times=episode_waiting_times,
                episode_queue_lengths=episode_queue_lengths,
                episode_throughputs=episode_throughputs,
                episode_losses=episode_losses
            )
        
        print()
    
    # Close environment
    env.close()
    
    # Save final metrics
    final_metrics_path = os.path.join(args.log_dir, f"{run_name}_final_metrics.npz")
    np.savez(
        final_metrics_path,
        episode_rewards=episode_rewards,
        episode_waiting_times=episode_waiting_times,
        episode_queue_lengths=episode_queue_lengths,
        episode_throughputs=episode_throughputs,
        episode_losses=episode_losses
    )
    
    print("=" * 80)
    print("Training completed!")
    print(f"Best reward: {best_reward:.2f}")
    print(f"Final epsilon: {agent.epsilon:.4f}")
    print(f"Models saved to: {args.save_dir}")
    print(f"Logs saved to: {args.log_dir}")
    print("=" * 80)
    
    # Print final statistics
    print("\nFinal Statistics (last 50 episodes):")
    print(f"  Avg Reward: {np.mean(episode_rewards[-50:]):.2f}")
    print(f"  Avg Waiting Time: {np.mean(episode_waiting_times[-50:]):.2f}s")
    print(f"  Avg Queue Length: {np.mean(episode_queue_lengths[-50:]):.1f}")
    print(f"  Avg Throughput: {np.mean(episode_throughputs[-50:]):.0f} vehicles")
    

if __name__ == "__main__":
    args = parse_args()
    
    try:
        train(args)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
