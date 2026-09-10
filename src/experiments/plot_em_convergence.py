"""
EM Convergence Visualization

This script plots EM convergence metrics for HMM models, showing:
- Log-likelihood vs EM iteration
- Convergence status
- Final log-likelihood values

This is important for demonstrating model training quality and convergence behavior.
"""

import matplotlib.pyplot as plt
import numpy as np
import json
import os
from pathlib import Path


def plot_em_convergence(convergence_info: dict, asset_name: str, save_dir: str):
    """
    Plot EM convergence for a single model.
    
    Args:
        convergence_info: Dictionary with convergence metrics
        asset_name: Name of the asset
        save_dir: Directory to save the plot
    """
    iterations = convergence_info['iterations']
    log_likelihoods = convergence_info['log_likelihoods']
    converged = convergence_info['converged']
    final_iter = convergence_info['final_iteration']
    final_ll = convergence_info['final_log_likelihood']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot log-likelihood vs iteration
    ax.plot(iterations, log_likelihoods, 'b-', linewidth=2, label='Log-Likelihood')
    
    # Mark convergence point if converged
    if converged:
        ax.axvline(x=final_iter, color='r', linestyle='--', alpha=0.7, 
                   label=f'Converged at iteration {final_iter}')
        ax.scatter([final_iter], [final_ll], color='r', s=100, zorder=5)
    
    # Formatting
    ax.set_xlabel('EM Iteration', fontsize=12)
    ax.set_ylabel('Log-Likelihood', fontsize=12)
    ax.set_title(f'EM Convergence - {asset_name}\n'
                 f'States: {convergence_info["n_states"]}, '
                 f'Covariance: {convergence_info["covariance_type"]}, '
                 f'Converged: {converged}', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    # Add convergence info text box
    info_text = f"Final Iteration: {final_iter}\n"
    info_text += f"Final Log-Likelihood: {final_ll:.4f}\n"
    info_text += f"Converged: {converged}\n"
    info_text += f"Max Iterations: {convergence_info['n_iter']}"
    
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{asset_name.lower().replace('-', '_')}_em_convergence.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   → Saved EM convergence plot: {save_path}")


def plot_multi_asset_convergence(results: dict, save_dir: str):
    """
    Plot EM convergence for multiple assets on the same figure.
    
    Args:
        results: Dictionary with asset results containing em_convergence
        save_dir: Directory to save the plot
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    
    colors = ['blue', 'green', 'red', 'orange', 'purple']
    
    for idx, (asset_name, asset_data) in enumerate(results.items()):
        if 'em_convergence' in asset_data:
            conv_info = asset_data['em_convergence']
            iterations = conv_info['iterations']
            log_likelihoods = conv_info['log_likelihoods']
            converged = conv_info['converged']
            final_iter = conv_info['final_iteration']
            final_ll = conv_info['final_log_likelihood']
            
            color = colors[idx % len(colors)]
            ax.plot(iterations, log_likelihoods, color=color, linewidth=2, 
                    label=f'{asset_name} (N={conv_info["n_states"]})')
            
            if converged:
                ax.scatter([final_iter], [final_ll], color=color, s=100, 
                          marker='o', zorder=5)
    
    ax.set_xlabel('EM Iteration', fontsize=12)
    ax.set_ylabel('Log-Likelihood', fontsize=12)
    ax.set_title('EM Convergence Comparison Across Assets', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "multi_asset_em_convergence.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"   → Saved multi-asset EM convergence plot: {save_path}")


def load_and_plot_convergence(results_file: str, save_dir: str):
    """
    Load results from JSON file and plot EM convergence.
    
    Args:
        results_file: Path to JSON results file
        save_dir: Directory to save plots
    """
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    # Plot individual asset convergence
    for asset_name, asset_data in results.items():
        if 'em_convergence' in asset_data:
            plot_em_convergence(asset_data['em_convergence'], asset_name, save_dir)
    
    # Plot multi-asset comparison
    plot_multi_asset_convergence(results, save_dir)


if __name__ == "__main__":
    # Example usage
    results_file = "reports/master_experiment/master_experiment_results.json"
    save_dir = "reports/master_experiment/em_convergence_plots"
    
    if os.path.exists(results_file):
        print("Loading master experiment results and plotting EM convergence...")
        load_and_plot_convergence(results_file, save_dir)
        print("EM convergence plots generated successfully!")
    else:
        print(f"Results file not found: {results_file}")
        print("Please run the master experiment first to generate results with EM convergence data.")
