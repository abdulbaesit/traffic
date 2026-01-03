"""
Plotting Utilities for Training and Evaluation Results

Generates publication-quality plots for comparing controllers.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from typing import Dict, List
import argparse


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11


def plot_training_metrics(log_dir: str, save_dir: str = "plots"):
    """
    Plot training metrics from saved logs.
    
    Args:
        log_dir: Directory containing training logs
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Find metrics file
    metrics_files = [f for f in os.listdir(log_dir) if f.endswith('_final_metrics.npz')]
    if not metrics_files:
        print(f"No metrics files found in {log_dir}")
        return
    
    metrics_file = os.path.join(log_dir, metrics_files[0])
    data = np.load(metrics_file)
    
    episodes = np.arange(1, len(data['episode_rewards']) + 1)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Progress - Dueling DQN', fontsize=16, fontweight='bold')
    
    # 1. Episode Rewards
    ax = axes[0, 0]
    ax.plot(episodes, data['episode_rewards'], alpha=0.6, label='Episode Reward')
    # Moving average
    window = 20
    if len(episodes) >= window:
        ma = np.convolve(data['episode_rewards'], np.ones(window)/window, mode='valid')
        ax.plot(episodes[window-1:], ma, linewidth=2, label=f'{window}-Episode MA')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Reward')
    ax.set_title('Episode Rewards Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Waiting Time
    ax = axes[0, 1]
    ax.plot(episodes, data['episode_waiting_times'], alpha=0.6, label='Waiting Time', color='orange')
    if len(episodes) >= window:
        ma = np.convolve(data['episode_waiting_times'], np.ones(window)/window, mode='valid')
        ax.plot(episodes[window-1:], ma, linewidth=2, label=f'{window}-Episode MA', color='red')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total Waiting Time (s)')
    ax.set_title('Average Waiting Time Over Training')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Queue Length
    ax = axes[1, 0]
    ax.plot(episodes, data['episode_queue_lengths'], alpha=0.6, label='Queue Length', color='green')
    if len(episodes) >= window:
        ma = np.convolve(data['episode_queue_lengths'], np.ones(window)/window, mode='valid')
        ax.plot(episodes[window-1:], ma, linewidth=2, label=f'{window}-Episode MA', color='darkgreen')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Average Queue Length')
    ax.set_title('Queue Length Over Training')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Throughput
    ax = axes[1, 1]
    ax.plot(episodes, data['episode_throughputs'], alpha=0.6, label='Throughput', color='purple')
    if len(episodes) >= window:
        ma = np.convolve(data['episode_throughputs'], np.ones(window)/window, mode='valid')
        ax.plot(episodes[window-1:], ma, linewidth=2, label=f'{window}-Episode MA', color='indigo')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Vehicles Completed')
    ax.set_title('Throughput Over Training')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_progress.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Training progress plot saved to {save_dir}/training_progress.png")
    plt.close()
    
    # Loss plot
    if 'episode_losses' in data:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(episodes, data['episode_losses'], alpha=0.7, label='Training Loss')
        if len(episodes) >= window:
            ma = np.convolve(data['episode_losses'], np.ones(window)/window, mode='valid')
            ax.plot(episodes[window-1:], ma, linewidth=2, label=f'{window}-Episode MA', color='red')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'training_loss.png'), dpi=300, bbox_inches='tight')
        print(f"✓ Training loss plot saved to {save_dir}/training_loss.png")
        plt.close()


def plot_evaluation_comparison(results_file: str, save_dir: str = "plots"):
    """
    Plot comparison of different controllers.
    
    Args:
        results_file: Path to evaluation results JSON
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Load results
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    # Extract data
    controllers = []
    waiting_times = []
    waiting_stds = []
    queue_lengths = []
    queue_stds = []
    throughputs = []
    throughput_stds = []
    
    name_mapping = {
        'fixed': 'Fixed-Time',
        'actuated': 'Actuated',
        'rl': 'RL-DQN'
    }
    
    for key in ['fixed', 'actuated', 'rl']:
        if key in results:
            controllers.append(name_mapping[key])
            waiting_times.append(results[key]['avg_waiting_time'])
            waiting_stds.append(results[key]['std_waiting_time'])
            queue_lengths.append(results[key]['avg_queue_length'])
            queue_stds.append(results[key]['std_queue_length'])
            throughputs.append(results[key]['avg_throughput'])
            throughput_stds.append(results[key]['std_throughput'])
    
    # Create comparison plots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Performance Comparison: Traffic Signal Controllers', fontsize=16, fontweight='bold')
    
    x_pos = np.arange(len(controllers))
    colors = ['#ff7f0e', '#2ca02c', '#1f77b4']  # Orange, Green, Blue
    
    # 1. Waiting Time
    ax = axes[0]
    bars = ax.bar(x_pos, waiting_times, yerr=waiting_stds, capsize=5, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Average Waiting Time (seconds)', fontweight='bold')
    ax.set_title('Average Waiting Time', fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(controllers)
    ax.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, val, std) in enumerate(zip(bars, waiting_times, waiting_stds)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}±{std:.1f}s',
                ha='center', va='bottom', fontweight='bold')
    
    # 2. Queue Length
    ax = axes[1]
    bars = ax.bar(x_pos, queue_lengths, yerr=queue_stds, capsize=5, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Average Queue Length (vehicles)', fontweight='bold')
    ax.set_title('Average Queue Length', fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(controllers)
    ax.grid(True, axis='y', alpha=0.3)
    
    for i, (bar, val, std) in enumerate(zip(bars, queue_lengths, queue_stds)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}±{std:.1f}',
                ha='center', va='bottom', fontweight='bold')
    
    # 3. Throughput
    ax = axes[2]
    bars = ax.bar(x_pos, throughputs, yerr=throughput_stds, capsize=5, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Throughput (vehicles/hour)', fontweight='bold')
    ax.set_title('Vehicle Throughput', fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(controllers)
    ax.grid(True, axis='y', alpha=0.3)
    
    for i, (bar, val, std) in enumerate(zip(bars, throughputs, throughput_stds)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.0f}±{std:.0f}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'controller_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Controller comparison plot saved to {save_dir}/controller_comparison.png")
    plt.close()
    
    # Improvement table plot
    if 'fixed' in results and 'rl' in results:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.axis('tight')
        ax.axis('off')
        
        # Calculate improvements
        wait_improve = ((results['fixed']['avg_waiting_time'] - results['rl']['avg_waiting_time']) / 
                       results['fixed']['avg_waiting_time'] * 100)
        queue_improve = ((results['fixed']['avg_queue_length'] - results['rl']['avg_queue_length']) / 
                        results['fixed']['avg_queue_length'] * 100)
        throughput_improve = ((results['rl']['avg_throughput'] - results['fixed']['avg_throughput']) / 
                             results['fixed']['avg_throughput'] * 100)
        
        table_data = [
            ['Metric', 'Fixed-Time', 'Actuated', 'RL-DQN', 'Improvement vs Fixed'],
            ['Waiting Time (s)', 
             f"{results['fixed']['avg_waiting_time']:.1f}", 
             f"{results['actuated']['avg_waiting_time']:.1f}" if 'actuated' in results else 'N/A',
             f"{results['rl']['avg_waiting_time']:.1f}",
             f"{wait_improve:+.1f}%"],
            ['Queue Length (veh)', 
             f"{results['fixed']['avg_queue_length']:.1f}", 
             f"{results['actuated']['avg_queue_length']:.1f}" if 'actuated' in results else 'N/A',
             f"{results['rl']['avg_queue_length']:.1f}",
             f"{queue_improve:+.1f}%"],
            ['Throughput (veh/h)', 
             f"{results['fixed']['avg_throughput']:.0f}", 
             f"{results['actuated']['avg_throughput']:.0f}" if 'actuated' in results else 'N/A',
             f"{results['rl']['avg_throughput']:.0f}",
             f"{throughput_improve:+.1f}%"]
        ]
        
        table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                        colWidths=[0.25, 0.15, 0.15, 0.15, 0.25])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2)
        
        # Style header row
        for i in range(5):
            table[(0, i)].set_facecolor('#4472C4')
            table[(0, i)].set_text_props(weight='bold', color='white')
        
        # Style data rows
        for i in range(1, 4):
            for j in range(5):
                if j == 4:  # Improvement column
                    table[(i, j)].set_facecolor('#E7E6E6')
                table[(i, j)].set_edgecolor('black')
        
        plt.title('Performance Comparison Table', fontsize=14, fontweight='bold', pad=20)
        plt.savefig(os.path.join(save_dir, 'comparison_table.png'), dpi=300, bbox_inches='tight')
        print(f"✓ Comparison table saved to {save_dir}/comparison_table.png")
        plt.close()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Plot training and evaluation results')
    parser.add_argument('--log-dir', type=str, default='logs',
                        help='Directory containing training logs')
    parser.add_argument('--results-file', type=str, default='results/evaluation_results.json',
                        help='Path to evaluation results JSON')
    parser.add_argument('--save-dir', type=str, default='plots',
                        help='Directory to save plots')
    parser.add_argument('--training', action='store_true',
                        help='Plot training metrics')
    parser.add_argument('--evaluation', action='store_true',
                        help='Plot evaluation comparison')
    return parser.parse_args()


def main():
    """Main plotting function."""
    args = parse_args()
    
    print("=" * 60)
    print("Plotting Results")
    print("=" * 60)
    
    if args.training or (not args.training and not args.evaluation):
        if os.path.exists(args.log_dir):
            print(f"\nPlotting training metrics from: {args.log_dir}")
            plot_training_metrics(args.log_dir, args.save_dir)
        else:
            print(f"\nWarning: Log directory not found: {args.log_dir}")
    
    if args.evaluation or (not args.training and not args.evaluation):
        if os.path.exists(args.results_file):
            print(f"\nPlotting evaluation comparison from: {args.results_file}")
            plot_evaluation_comparison(args.results_file, args.save_dir)
        else:
            print(f"\nWarning: Results file not found: {args.results_file}")
    
    print("\n✓ Plotting completed!")
    print(f"Plots saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
