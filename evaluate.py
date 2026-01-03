"""
Evaluation Script for Traffic Signal Control

Evaluates trained RL agent and baseline controllers.
Compares performance metrics and generates results.
"""

import os
import sys
import argparse
import numpy as np
import torch
# --- tqdm wrapper to reliably disable progress bars when needed ---
import sys
from tqdm import tqdm as _tqdm

def tqdm(*args, **kwargs):
    # force-disable when stderr is not a TTY (i.e. redirected to file) or if env var set
    if not sys.stderr.isatty() or os.environ.get("DISABLE_TQDM", "0") == "1":
        kwargs.setdefault('disable', True)
    return _tqdm(*args, **kwargs)
# -----------------------------------------------------------------


import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.sumo_env import make_sumo_env
from env.multi_tls_env import make_multi_tls_env
from agents.agent import DQNAgent
from baselines.controllers import FixedTimeController, ActuatedController


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Evaluate Traffic Signal Controllers')
    
    # Environment
    parser.add_argument('--net-file', type=str, default='net/intersection.net.xml')
    parser.add_argument('--route-file', type=str, default='routes/traffic.rou.xml')
    parser.add_argument('--config-file', type=str, default=None,
                        help='Path to SUMO config file (optional)')
    parser.add_argument('--gui', action='store_true', help='Use SUMO GUI')
    parser.add_argument('--multi-intersection', action='store_true',
                        help='Use multi-intersection environment (3 TLS)')
    
    # Evaluation
    parser.add_argument('--episodes', type=int, default=100,
                        help='Number of evaluation episodes')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to trained RL model')
    parser.add_argument('--baseline', type=str, default='both',
                        choices=['fixed', 'actuated', 'both', 'none'],
                        help='Which baseline(s) to evaluate')
    
    # Output
    parser.add_argument('--output-dir', type=str, default='results',
                        help='Directory to save evaluation results')
    parser.add_argument('--seed', type=int, default=42)
    
    return parser.parse_args()


def evaluate_controller(env, controller, controller_type, num_episodes, desc="Evaluating"):
    """
    Evaluate a controller for multiple episodes.
    
    Args:
        env: SUMO environment
        controller: Controller instance (RL agent or baseline)
        controller_type: Type of controller ('rl', 'fixed', 'actuated')
        num_episodes: Number of episodes to evaluate
        desc: Description for progress bar
        
    Returns:
        Dictionary with evaluation metrics
    """
    episode_rewards = []
    episode_waiting_times = []
    episode_queue_lengths = []
    episode_throughputs = []
    episode_avg_speeds = []
    
    for episode in range(num_episodes):
        state = env.reset()
        
        if controller_type in ['fixed', 'actuated']:
            controller.reset()
        
        episode_reward = 0
        done = False
        
        with tqdm(total=3600, desc=f"{desc} (Episode {episode+1}/{num_episodes})", leave=False) as pbar:
            while not done:
                # Get action from controller
                if controller_type == 'rl':
                    action = controller.select_action(state, training=False)
                elif controller_type == 'fixed':
                    action = controller.get_action()
                    controller.step(delta_time=5)  # Advance fixed-time controller
                elif controller_type == 'actuated':
                    action = controller.get_action(state)
                    controller.step(action, delta_time=5)
                
                # Take step in environment
                next_state, reward, done, info = env.step(action)
                
                state = next_state
                episode_reward += reward
                
                pbar.update(info['step'] - pbar.n)
                pbar.set_postfix({
                    'reward': f'{episode_reward:.1f}',
                    'waiting': f'{info["waiting_time"]:.1f}',
                    'queue': info["queue_length"]
                })
        
        # Collect episode metrics
        metrics = env.get_metrics()
        episode_rewards.append(episode_reward)
        episode_waiting_times.append(metrics['total_waiting_time'])
        episode_queue_lengths.append(metrics['total_queue_length'])
        episode_throughputs.append(metrics['throughput'])
    
    # Aggregate results
    results = {
        'avg_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'avg_waiting_time': np.mean(episode_waiting_times),
        'std_waiting_time': np.std(episode_waiting_times),
        'avg_queue_length': np.mean(episode_queue_lengths),
        'std_queue_length': np.std(episode_queue_lengths),
        'avg_throughput': np.mean(episode_throughputs),
        'std_throughput': np.std(episode_throughputs),
        'episodes': num_episodes
    }
    
    return results


def print_results(results, name):
    """Print evaluation results."""
    print(f"\n{'=' * 60}")
    print(f"{name} Results")
    print(f"{'=' * 60}")
    print(f"Episodes: {results['episodes']}")
    print(f"Average Reward: {results['avg_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"Average Waiting Time: {results['avg_waiting_time']:.2f} ± {results['std_waiting_time']:.2f} s")
    print(f"Average Queue Length: {results['avg_queue_length']:.2f} ± {results['std_queue_length']:.2f} vehicles")
    print(f"Average Throughput: {results['avg_throughput']:.0f} ± {results['std_throughput']:.0f} vehicles")
    print(f"{'=' * 60}")


def compare_results(rl_results, fixed_results, actuated_results):
    """Compare RL agent with baselines."""
    print(f"\n{'=' * 80}")
    print("COMPARISON SUMMARY")
    print(f"{'=' * 80}")
    print(f"{'Metric':<25} {'Fixed-Time':<15} {'Actuated':<15} {'RL-DQN':<15}")
    print(f"{'-' * 80}")
    
    # Waiting Time
    print(f"{'Waiting Time (s)':<25} "
          f"{fixed_results['avg_waiting_time']:>10.2f}     "
          f"{actuated_results['avg_waiting_time']:>10.2f}     "
          f"{rl_results['avg_waiting_time']:>10.2f}")
    
    # Queue Length
    print(f"{'Queue Length (veh)':<25} "
          f"{fixed_results['avg_queue_length']:>10.2f}     "
          f"{actuated_results['avg_queue_length']:>10.2f}     "
          f"{rl_results['avg_queue_length']:>10.2f}")
    
    # Throughput
    print(f"{'Throughput (veh/h)':<25} "
          f"{fixed_results['avg_throughput']:>10.0f}     "
          f"{actuated_results['avg_throughput']:>10.0f}     "
          f"{rl_results['avg_throughput']:>10.0f}")
    
    print(f"{'-' * 80}")
    
    # Calculate improvements
    wait_improvement = ((fixed_results['avg_waiting_time'] - rl_results['avg_waiting_time']) / 
                       fixed_results['avg_waiting_time'] * 100)
    queue_improvement = ((fixed_results['avg_queue_length'] - rl_results['avg_queue_length']) / 
                        fixed_results['avg_queue_length'] * 100)
    throughput_improvement = ((rl_results['avg_throughput'] - fixed_results['avg_throughput']) / 
                             fixed_results['avg_throughput'] * 100)
    
    print(f"\nRL-DQN Improvements vs Fixed-Time:")
    print(f"  Waiting Time: {wait_improvement:+.1f}%")
    print(f"  Queue Length: {queue_improvement:+.1f}%")
    print(f"  Throughput: {throughput_improvement:+.1f}%")
    print(f"{'=' * 80}\n")


def main(args):
    """Main evaluation function."""
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 80)
    print("Traffic Signal Control Evaluation")
    print("=" * 80)
    print(f"Multi-intersection: {args.multi_intersection}")
    print(f"Episodes per controller: {args.episodes}")
    print(f"Network file: {args.net_file}")
    print(f"Route file: {args.route_file}")
    print(f"Config file: {args.config_file}")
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
    
    all_results = {}
    
    # Evaluate RL agent if model provided
    if args.model:
        print("\n" + "=" * 80)
        print("Evaluating RL-DQN Agent")
        print("=" * 80)
        print(f"Loading model from: {args.model}")
        
        agent = DQNAgent(
            state_size=state_size,
            action_size=action_size,
            seed=args.seed
        )
        agent.load(args.model)
        
        rl_results = evaluate_controller(
            env, agent, 'rl', args.episodes, desc="RL-DQN"
        )
        print_results(rl_results, "RL-DQN Agent")
        all_results['rl'] = rl_results
    
    # Evaluate Fixed-Time baseline
    if args.baseline in ['fixed', 'both']:
        print("\n" + "=" * 80)
        print("Evaluating Fixed-Time Controller")
        print("=" * 80)
        
        fixed_controller = FixedTimeController()
        fixed_results = evaluate_controller(
            env, fixed_controller, 'fixed', args.episodes, desc="Fixed-Time"
        )
        print_results(fixed_results, "Fixed-Time Controller")
        all_results['fixed'] = fixed_results
    
    # Evaluate Actuated baseline
    if args.baseline in ['actuated', 'both']:
        print("\n" + "=" * 80)
        print("Evaluating Actuated Controller")
        print("=" * 80)
        
        actuated_controller = ActuatedController()
        actuated_results = evaluate_controller(
            env, actuated_controller, 'actuated', args.episodes, desc="Actuated"
        )
        print_results(actuated_results, "Actuated Controller")
        all_results['actuated'] = actuated_results
    
    # Compare results
    if 'rl' in all_results and 'fixed' in all_results and 'actuated' in all_results:
        compare_results(all_results['rl'], all_results['fixed'], all_results['actuated'])
    
    # Save results
    results_file = os.path.join(args.output_dir, 'evaluation_results.json')
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=4)
    
    print(f"\nResults saved to: {results_file}")
    
    # Close environment
    env.close()
    
    print("\n✓ Evaluation completed!")


if __name__ == "__main__":
    args = parse_args()
    
    try:
        main(args)
    except KeyboardInterrupt:
        print("\n\nEvaluation interrupted by user.")
    except Exception as e:
        print(f"\n\nError during evaluation: {e}")
        import traceback
        traceback.print_exc()
