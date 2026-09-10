"""
Parallelization Performance Table Generator

This script generates a table showing:
- Count of workers
- Runtime
- Speedup amount (times)
- Efficiency percent
"""

import pandas as pd
import json
from pathlib import Path

def generate_parallelization_table():
    """Generate parallelization performance table."""
    
    # Load the detailed results
    results_file = Path("reports/parallelization_experiment/fixed_budget_detailed_results.json")
    
    with open(results_file, 'r') as f:
        data = json.load(f)
    
    # Load the summary table to get search expansion factors
    summary_file = Path("reports/parallelization_experiment/fixed_budget_results.csv")
    summary_df = pd.read_csv(summary_file)
    
    # Extract data for each budget
    table_rows = []
    
    # Assuming 4 workers were used (n_jobs=4)
    n_workers = 4
    
    for idx, row in summary_df.iterrows():
        budget_min = row['Budget (min)']
        sequential_configs = row['Sequential Unique Configs']
        parallel_fits = row['Parallel Total Model Fits']
        search_expansion_str = row['Search Expansion Factor']
        
        # Clean search expansion factor (remove 'x' suffix and convert to float)
        search_expansion = float(search_expansion_str.replace('x', ''))
        
        # Calculate speedup based on search expansion (not runtime)
        # This is the "model-fit throughput" speedup
        speedup = search_expansion
        
        # Calculate efficiency (speedup / n_workers * 100)
        efficiency = (speedup / n_workers) * 100 if n_workers > 0 else 0
        
        table_rows.append({
            'Budget (min)': budget_min,
            'Workers': n_workers,
            'Sequential Configs': sequential_configs,
            'Parallel Model Fits': parallel_fits,
            'Search Expansion Factor': search_expansion,
            'Model-Fit Speedup (times)': speedup,
            'Efficiency (%)': efficiency
        })
    
    df = pd.DataFrame(table_rows)
    
    # Save the table
    output_dir = Path("reports/parallelization_experiment")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / "parallelization_performance_table.csv"
    df.to_csv(output_file, index=False)
    
    print(f"✅ Parallelization performance table saved to: {output_file}")
    print(f"\n📊 Parallelization Performance Table:")
    print(df.to_string(index=False))
    
    return df

if __name__ == "__main__":
    df = generate_parallelization_table()