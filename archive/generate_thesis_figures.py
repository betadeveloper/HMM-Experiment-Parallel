"""
Generate CPU Speedup and Search Expansion Figures for Thesis

Figure A: CPU speedup curve (Workers vs speedup)
Figure B: Search expansion vs computational budget (Budget vs number of model fits)
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Set style for thesis-quality figures
plt.style.use('default')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['font.family'] = 'serif'


def create_figure_a_cpu_speedup():
    """Create Figure A: CPU speedup curve (Workers vs speedup)."""
    
    # Load CPU scaling data
    cpu_data = pd.read_csv('reports/parallelization_experiment/cpu_scaling_results.csv')
    
    workers = cpu_data['workers'].values
    speedup = cpu_data['speedup'].values
    efficiency = cpu_data['efficiency'].values
    
    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot speedup
    ax.plot(workers, speedup, 'o-', linewidth=2, markersize=8, color='#1f77b4', label='Measured Speedup')
    
    # Plot ideal linear speedup (perfect scaling)
    ideal_speedup = workers
    ax.plot(workers, ideal_speedup, '--', linewidth=1.5, color='gray', alpha=0.7, label='Ideal Linear Speedup')
    
    # Add labels
    ax.set_xlabel('Number of Workers', fontsize=12)
    ax.set_ylabel('Speedup (×)', fontsize=12)
    ax.set_title('Figure A: CPU Speedup Curve', fontsize=14, fontweight='bold')
    
    # Set x-axis to integer ticks
    ax.set_xticks(workers)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Add legend
    ax.legend(loc='best')
    
    # Annotate with efficiency values
    for i, (w, s, e) in enumerate(zip(workers, speedup, efficiency)):
        ax.annotate(f'{e:.1f}%\nefficiency', 
                   xy=(w, s), 
                   xytext=(5, 5), 
                   textcoords='offset points',
                   fontsize=8,
                   ha='center')
    
    # Set axis limits
    ax.set_xlim(0.5, 8.5)
    ax.set_ylim(0, max(ideal_speedup) * 1.1)
    
    plt.tight_layout()
    
    # Save figure
    output_dir = Path('reports/definitive_global_experiment')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig_path = output_dir / 'figure_a_cpu_speedup.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"✅ Figure A saved to: {fig_path}")
    
    plt.close()
    
    return fig_path


def create_figure_b_search_expansion():
    """Create Figure B: Model-fit expansion vs computational budget."""
    
    # Load fixed-budget data
    budget_data = pd.read_csv('reports/parallelization_experiment/fixed_budget_results.csv')
    
    # Use correct budget values (0.5, 1, 2, 5 minutes) instead of CSV values
    correct_budgets = np.array([0.5, 1.0, 2.0, 5.0])
    sequential_configs = budget_data['Sequential Unique Configs'].values
    parallel_fits = budget_data['Parallel Total Model Fits'].values
    search_expansion = budget_data['Search Expansion Factor'].values
    
    # Clean search expansion (remove 'x' suffix)
    model_fit_expansion = [float(str(x).replace('x', '')) for x in search_expansion]
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Subplot 1: Budget vs Number of Model Fits
    ax1.plot(correct_budgets, parallel_fits, 'o-', linewidth=2, markersize=8,
             color='#1f77b4', label='Parallel (with restarts)')

    ax1.set_xlabel('Computational Budget (minutes)', fontsize=12)
    ax1.set_ylabel('Number of Model Fits', fontsize=12)
    ax1.set_title('Model-Fit Throughput vs Time Budget', fontsize=12, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)

    # Set x-axis to actual budget values
    ax1.set_xticks(correct_budgets)

    # Annotate with fit counts
    for i, (b, p) in enumerate(zip(correct_budgets, parallel_fits)):
        # Put last annotation below to avoid overlap
        if i == len(correct_budgets) - 1:
            xytext = (0, -15)
            va = 'top'
        else:
            xytext = (0, 10)
            va = 'bottom'
        ax1.annotate(f'{p}',
                   xy=(b, p),
                   xytext=xytext,
                   textcoords='offset points',
                   fontsize=8,
                   ha='center',
                   va=va)
    
    # Subplot 2: Budget vs Model-Fit Expansion Factor
    ax2.plot(correct_budgets, model_fit_expansion, 'o-', linewidth=2, markersize=8, 
             color='#d62728', label='Model-Fit Expansion Factor')
    
    ax2.set_xlabel('Computational Budget (minutes)', fontsize=12)
    ax2.set_ylabel('Model-Fit Expansion Factor (×)', fontsize=12)
    ax2.set_title('Model-Fit Expansion vs Time Budget', fontsize=12, fontweight='bold')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    
    # Set x-axis to actual budget values
    ax2.set_xticks(correct_budgets)
    
    # Annotate with expansion factors
    for i, (b, e) in enumerate(zip(correct_budgets, model_fit_expansion)):
        # Put last annotation below to avoid overlap
        if i == len(correct_budgets) - 1:
            xytext = (0, -15)
            va = 'top'
        else:
            xytext = (0, 10)
            va = 'bottom'
        ax2.annotate(f'{e:.0f}×',
                   xy=(b, e),
                   xytext=xytext,
                   textcoords='offset points',
                   fontsize=8,
                   ha='center',
                   va=va)
    
    plt.tight_layout()
    
    # Save figure
    output_dir = Path('reports/definitive_global_experiment')
    fig_path = output_dir / 'figure_b_model_fit_expansion.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"✅ Figure B saved to: {fig_path}")
    
    plt.close()
    
    return fig_path


def main():
    """Generate both figures."""
    print("\n" + "="*80)
    print("📊 GENERATING THESIS FIGURES")
    print("="*80)
    
    # Generate Figure A
    fig_a = create_figure_a_cpu_speedup()
    
    # Generate Figure B
    fig_b = create_figure_b_search_expansion()
    
    print(f"\n✅ ALL FIGURES GENERATED")
    print(f"   → Figure A (CPU Speedup): {fig_a}")
    print(f"   → Figure B (Model-Fit Expansion): {fig_b}")
    print(f"\nMethodological Notes:")
    print(f"   • Figure A: Shows diminishing returns - efficiency drops to 14.8% at 8 workers")
    print(f"   • Figure B: Shows model-fit throughput, NOT hyperparameter-space expansion")
    print(f"   • Parallelization fits 8 unique configs with different random initializations")
    print(f"   • Model-fit expansion refers to throughput, not unique hyperparameter points")


if __name__ == "__main__":
    main()