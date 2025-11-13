"""
Automatic Statistical Validation of Model Predictions

Automatically analyzes all prediction files in data/*_optuna/ directories and:
1. Compares models statistically (Wilcoxon + t-test)
2. Tests if differences are significant (p < 0.05)
3. Generates clear reports and visualizations

Fully automated - no manual configuration needed.
"""

import os
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")


def load_all_predictions():
    """
    Automatically load all prediction files.
    - For 2021: ALL models from data/{year}/basic/ or data/{year}/full/ (non-optuna)
    - For other years: ALL models from data/*_optuna/ directories
    - Real values ALWAYS loaded from datasets/data_total.csv for accurate comparison
    - Applies 36-point offset correction in calculate_metrics function
    """
    print("\n" + "="*80)
    print("AUTOMATIC DATA LOADING")
    print("="*80 + "\n")
    
    all_data = {}
    OFFSET = 36  # Standard offset for all models
    
    # Load main dataset to get real values
    print("Loading main dataset for real values...")
    dataset = pd.read_csv('./datasets/data_total.csv')
    dataset['value'] = dataset['value'].replace(0, np.nan)
    dataset['value'] = dataset['value'].interpolate(method='linear')
    timestamps_main = dataset['datetime']
    demand_main = dataset['value']
    
    # Find all optuna prediction files
    pattern = "data/*_optuna/predictions_gpu_ALL_MODELS_*.csv"
    files = glob.glob(pattern)
    
    if not files:
        print("❌ No prediction files found!")
        print(f"   Looking for: {pattern}")
        return None
    
    print(f"Found {len(files)} optuna prediction files:\n")
    
    for filepath in sorted(files):
        # Extract year and mode from filename
        filename = os.path.basename(filepath)
        parts = filename.replace('predictions_gpu_ALL_MODELS_', '').replace('.csv', '')
        
        # Determine year and mode
        if '_full' in parts:
            year = parts.replace('_full', '')
            mode = 'FULL'
            mode_folder = 'full'
        else:
            year = parts
            mode = 'BASIC'
            mode_folder = 'basic'
        
        # Load optuna data (contains predictions, but we'll use real from data_total.csv)
        df_optuna = pd.read_csv(filepath)
        
        # Get real values from main dataset for this year
        train_end_target = f'{int(year)-1}-12-31 23:00:00'
        test_end_target = f'{year}-12-31 23:00:00'
        
        train_end_idx = None
        test_end_idx = None
        
        for idx, timestamp in enumerate(timestamps_main):
            if str(timestamp) == train_end_target:
                train_end_idx = idx
            if str(timestamp) == test_end_target:
                test_end_idx = idx
        
        if train_end_idx is None or test_end_idx is None:
            print(f"  ⚠️  Could not find temporal periods for {year}, skipping")
            continue
        
        # Extract real values for test period
        test_demand = demand_main[train_end_idx:test_end_idx].values
        
        # Replace optuna 'real' with data_total real values
        df_optuna['real'] = test_demand[:len(df_optuna)]
        
        # DON'T apply offset to dataframe - we'll apply it in calculate_metrics
        # This matches the behavior of matplotlib_model_analysis.py
        
        # For 2021, load ALL models from non-optuna folder
        if year == "2021":
            # Load RF
            rf_file = f"data/{year}/{mode_folder}/predictions_rf_{mode_folder}_{year}.csv"
            if os.path.exists(rf_file):
                df_rf = pd.read_csv(rf_file)
                if 'value' in df_rf.columns:
                    df_optuna['pred_randomforest'] = df_rf['value'].values[:len(df_optuna)]
                    print(f"  → RF loaded from non-optuna")
            
            # Load MLP (perceptron)
            mlp_file = f"data/{year}/{mode_folder}/predictions_perceptron_{mode_folder}_{year}.csv"
            if os.path.exists(mlp_file):
                df_mlp = pd.read_csv(mlp_file)
                if 'value' in df_mlp.columns:
                    df_optuna['pred_mlp'] = df_mlp['value'].values[:len(df_optuna)]
                    print(f"  → MLP loaded from non-optuna")
            
            # Load LSTM
            lstm_file = f"data/{year}/{mode_folder}/predictions_lstm_{mode_folder}_{year}.csv"
            if os.path.exists(lstm_file):
                df_lstm = pd.read_csv(lstm_file)
                if 'value' in df_lstm.columns:
                    # LSTM files don't have the initial NaN values
                    # Need to pad them with 36 NaN values to match structure
                    padding = np.full(OFFSET, np.nan)
                    lstm_values = np.concatenate([padding, df_lstm['value'].values])
                    df_optuna['pred_lstm'] = lstm_values[:len(df_optuna)]
                    print(f"  → LSTM loaded from non-optuna (with {OFFSET} NaN padding)")
            
            lstm_source = "non-optuna (ALL models)"
        else:
            lstm_source = "optuna"
        
        # Get model columns
        model_cols = [col for col in df_optuna.columns if 'pred_' in col.lower()]
        
        key = f"{year}_{mode}"
        all_data[key] = {
            'df': df_optuna,
            'year': year,
            'mode': mode,
            'models': model_cols,
            'filepath': filepath,
            'lstm_source': lstm_source,
            'offset_applied': OFFSET
        }
        
        print(f"  ✓ {year} {mode:5s} | {len(df_optuna):,} rows | Models: {', '.join(model_cols)} | LSTM: {lstm_source} | Offset will be applied in metrics")
    
    print()
    return all_data


def calculate_metrics(real, pred, offset=36):
    """Calculate error metrics, handling NaN values and applying offset."""
    # Apply offset to both real and pred
    real = real[offset:]
    pred = pred[offset:]
    
    mask = ~(np.isnan(real) | np.isnan(pred))
    real_clean = real[mask]
    pred_clean = pred[mask]
    
    if len(real_clean) == 0:
        return None
    
    errors = pred_clean - real_clean
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors**2))
    mape = np.mean(np.abs(errors / real_clean) * 100)
    
    return {
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'n': len(real_clean),
        'errors': errors
    }


def statistical_test(errors1, errors2):
    """Perform Wilcoxon and t-test on absolute errors."""
    abs_errors1 = np.abs(errors1)
    abs_errors2 = np.abs(errors2)
    
    # Wilcoxon signed-rank test (non-parametric)
    try:
        w_stat, w_pval = stats.wilcoxon(abs_errors1, abs_errors2)
    except:
        w_stat, w_pval = None, None
    
    # Paired t-test (parametric)
    try:
        t_stat, t_pval = stats.ttest_rel(abs_errors1, abs_errors2)
    except:
        t_stat, t_pval = None, None
    
    return w_pval, t_pval


def format_pvalue(p):
    """Format p-value with significance markers."""
    if p is None:
        return "N/A"
    elif p < 0.001:
        return f"{p:.4f} ***"
    elif p < 0.01:
        return f"{p:.4f} **"
    elif p < 0.05:
        return f"{p:.4f} *"
    else:
        return f"{p:.4f} ns"


def analyze_single_config(data_info):
    """Analyze models within a single year/mode configuration."""
    df = data_info['df']
    year = data_info['year']
    mode = data_info['mode']
    
    print(f"\n{'='*80}")
    print(f"ANALYSIS: Year {year} - {mode} Mode")
    print(f"{'='*80}\n")
    
    # Check for real column
    if 'real' not in df.columns:
        print("❌ No 'real' column found!")
        return None
    
    real = df['real'].values
    
    # Calculate metrics for each model
    results = {}
    for model_col in data_info['models']:
        pred = df[model_col].values
        metrics = calculate_metrics(real, pred)
        
        if metrics:
            model_name = model_col.replace('pred_', '').upper().replace('RANDOMFOREST', 'RF')
            results[model_name] = metrics
            print(f"{model_name:10s} | MAE: {metrics['mae']:8.2f} | "
                  f"RMSE: {metrics['rmse']:8.2f} | MAPE: {metrics['mape']:6.2f}%")
    
    if len(results) < 2:
        print("\n⚠️  Need at least 2 models for comparison")
        return results
    
    # Pairwise comparisons
    print(f"\n{'-'*80}")
    print("STATISTICAL TESTS (Wilcoxon + t-test)")
    print(f"{'-'*80}\n")
    
    model_names = list(results.keys())
    comparisons = []
    
    for i, model1 in enumerate(model_names):
        for model2 in model_names[i+1:]:
            errors1 = results[model1]['errors']
            errors2 = results[model2]['errors']
            
            # Ensure same length
            min_len = min(len(errors1), len(errors2))
            errors1 = errors1[:min_len]
            errors2 = errors2[:min_len]
            
            w_pval, t_pval = statistical_test(errors1, errors2)
            
            # Determine which is better
            if results[model1]['mae'] < results[model2]['mae']:
                better = model1
                diff_pct = (results[model2]['mae'] - results[model1]['mae']) / results[model2]['mae'] * 100
            else:
                better = model2
                diff_pct = (results[model1]['mae'] - results[model2]['mae']) / results[model1]['mae'] * 100
            
            print(f"{model1} vs {model2}:")
            print(f"  MAE: {results[model1]['mae']:.2f} vs {results[model2]['mae']:.2f} "
                  f"({diff_pct:.1f}% difference)")
            print(f"  Wilcoxon p-value: {format_pvalue(w_pval)}")
            print(f"  t-test p-value:   {format_pvalue(t_pval)}")
            
            if w_pval is not None and w_pval < 0.05:
                print(f"  → {better} is SIGNIFICANTLY better (p < 0.05) ✓")
            else:
                print(f"  → No significant difference")
            print()
            
            comparisons.append({
                'year': year,
                'mode': mode,
                'model1': model1,
                'model2': model2,
                'model1_mae': results[model1]['mae'],
                'model2_mae': results[model2]['mae'],
                'better': better,
                'diff_pct': diff_pct,
                'wilcoxon_p': w_pval,
                'ttest_p': t_pval
            })
    
    return {'results': results, 'comparisons': comparisons}


def compare_modes(all_data):
    """Compare BASIC vs FULL modes for same year/model."""
    print(f"\n{'='*80}")
    print("MODE COMPARISON: BASIC vs FULL")
    print(f"{'='*80}\n")
    
    mode_comparisons = []
    
    # Group by year
    years = set(info['year'] for info in all_data.values())
    
    for year in sorted(years):
        basic_key = f"{year}_BASIC"
        full_key = f"{year}_FULL"
        
        if basic_key not in all_data or full_key not in all_data:
            print(f"⚠️  {year}: Missing BASIC or FULL mode, skipping")
            continue
        
        print(f"\nYear {year}:")
        print("-" * 40)
        
        df_basic = all_data[basic_key]['df']
        df_full = all_data[full_key]['df']
        real = df_basic['real'].values
        
        # Find common models
        models_basic = set(all_data[basic_key]['models'])
        models_full = set(all_data[full_key]['models'])
        common_models = models_basic & models_full
        
        for model_col in common_models:
            model_name = model_col.replace('pred_', '').upper().replace('RANDOMFOREST', 'RF')
            
            pred_basic = df_basic[model_col].values
            pred_full = df_full[model_col].values
            
            metrics_basic = calculate_metrics(real, pred_basic)
            metrics_full = calculate_metrics(real, pred_full)
            
            if not metrics_basic or not metrics_full:
                continue
            
            # Statistical test
            min_len = min(len(metrics_basic['errors']), len(metrics_full['errors']))
            w_pval, t_pval = statistical_test(
                metrics_basic['errors'][:min_len],
                metrics_full['errors'][:min_len]
            )
            
            # Calculate improvement
            improvement = (metrics_basic['mae'] - metrics_full['mae']) / metrics_basic['mae'] * 100
            better_mode = "FULL" if metrics_full['mae'] < metrics_basic['mae'] else "BASIC"
            
            print(f"\n{model_name}:")
            print(f"  BASIC: MAE={metrics_basic['mae']:.2f}, MAPE={metrics_basic['mape']:.2f}%")
            print(f"  FULL:  MAE={metrics_full['mae']:.2f}, MAPE={metrics_full['mape']:.2f}%")
            print(f"  Change: {improvement:+.1f}% ({'improvement' if improvement > 0 else 'degradation'})")
            print(f"  Wilcoxon p-value: {format_pvalue(w_pval)}")
            
            if w_pval is not None and w_pval < 0.05:
                print(f"  → {better_mode} is SIGNIFICANTLY better (p < 0.05) ✓")
            else:
                print(f"  → No significant difference")
            
            mode_comparisons.append({
                'year': year,
                'model': model_name,
                'basic_mae': metrics_basic['mae'],
                'full_mae': metrics_full['mae'],
                'improvement_pct': improvement,
                'better_mode': better_mode,
                'wilcoxon_p': w_pval
            })
    
    return mode_comparisons


def create_visualizations(all_analysis, mode_comparisons, output_dir='statistical_results'):
    """Create visualization plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print("GENERATING VISUALIZATIONS")
    print(f"{'='*80}\n")
    
    # Collect all results for plotting
    plot_data = []
    for key, analysis in all_analysis.items():
        if analysis and 'results' in analysis:
            for model, metrics in analysis['results'].items():
                year = all_data[key]['year']
                mode = all_data[key]['mode']
                plot_data.append({
                    'Year': year,
                    'Mode': mode,
                    'Model': model,
                    'MAE': metrics['mae'],
                    'MAPE': metrics['mape']
                })
    
    df_plot = pd.DataFrame(plot_data)
    
    # Plot 1: MAE by Year and Mode
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    for idx, mode in enumerate(['BASIC', 'FULL']):
        df_mode = df_plot[df_plot['Mode'] == mode]
        if df_mode.empty:
            continue
        
        years = sorted(df_mode['Year'].unique())
        models = sorted(df_mode['Model'].unique())
        
        x = np.arange(len(years))
        width = 0.8 / len(models)
        
        for i, model in enumerate(models):
            df_model = df_mode[df_mode['Model'] == model]
            mae_values = [df_model[df_model['Year'] == year]['MAE'].values[0] 
                         if len(df_model[df_model['Year'] == year]) > 0 else 0 
                         for year in years]
            axes[idx].bar(x + i * width, mae_values, width, label=model, alpha=0.8)
        
        axes[idx].set_xlabel('Year', fontsize=12)
        axes[idx].set_ylabel('MAE', fontsize=12)
        axes[idx].set_title(f'Mean Absolute Error - {mode} Mode', fontsize=14, fontweight='bold')
        axes[idx].set_xticks(x + width * (len(models) - 1) / 2)
        axes[idx].set_xticklabels(years)
        axes[idx].legend()
        axes[idx].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/mae_comparison.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/mae_comparison.pdf', bbox_inches='tight')
    print(f"✓ Saved: {output_dir}/mae_comparison.png")
    plt.close()
    
    # Plot 2: Mode Improvement
    if mode_comparisons:
        df_mode_comp = pd.DataFrame(mode_comparisons)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        years = sorted(df_mode_comp['year'].unique())
        models = sorted(df_mode_comp['model'].unique())
        
        x = np.arange(len(years))
        width = 0.8 / len(models)
        
        for i, model in enumerate(models):
            df_model = df_mode_comp[df_mode_comp['model'] == model]
            improvements = [df_model[df_model['year'] == year]['improvement_pct'].values[0] 
                           if len(df_model[df_model['year'] == year]) > 0 else 0 
                           for year in years]
            
            colors = ['green' if x > 0 else 'red' for x in improvements]
            ax.bar(x + i * width, improvements, width, label=model, alpha=0.8)
        
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        ax.set_xlabel('Year', fontsize=12)
        ax.set_ylabel('Improvement (%)', fontsize=12)
        ax.set_title('FULL vs BASIC Mode: Performance Change\n(Positive = FULL is better)', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x + width * (len(models) - 1) / 2)
        ax.set_xticklabels(years)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/mode_improvement.png', dpi=300, bbox_inches='tight')
        plt.savefig(f'{output_dir}/mode_improvement.pdf', bbox_inches='tight')
        print(f"✓ Saved: {output_dir}/mode_improvement.png")
        plt.close()


def save_summary(all_analysis, mode_comparisons, output_dir='statistical_results'):
    """Save summary reports."""
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print("SAVING REPORTS")
    print(f"{'='*80}\n")
    
    # Summary text file
    with open(f'{output_dir}/SUMMARY.txt', 'w') as f:
        f.write("="*80 + "\n")
        f.write("STATISTICAL VALIDATION SUMMARY\n")
        f.write("="*80 + "\n\n")
        f.write("Significance levels:\n")
        f.write("  *** p < 0.001 (highly significant)\n")
        f.write("  **  p < 0.01  (very significant)\n")
        f.write("  *   p < 0.05  (significant)\n")
        f.write("  ns           (not significant)\n\n")
        
        f.write("="*80 + "\n")
        f.write("MODEL COMPARISONS\n")
        f.write("="*80 + "\n\n")
        
        for key, analysis in all_analysis.items():
            if not analysis or 'comparisons' not in analysis:
                continue
            
            year = all_data[key]['year']
            mode = all_data[key]['mode']
            
            f.write(f"\n{year} - {mode} Mode\n")
            f.write("-"*40 + "\n")
            
            for comp in analysis['comparisons']:
                f.write(f"\n{comp['model1']} vs {comp['model2']}:\n")
                f.write(f"  MAE: {comp['model1_mae']:.2f} vs {comp['model2_mae']:.2f} ")
                f.write(f"({comp['diff_pct']:.1f}% diff)\n")
                f.write(f"  Wilcoxon: {format_pvalue(comp['wilcoxon_p'])}\n")
                f.write(f"  Winner: {comp['better']}\n")
        
        if mode_comparisons:
            f.write("\n" + "="*80 + "\n")
            f.write("MODE COMPARISONS (BASIC vs FULL)\n")
            f.write("="*80 + "\n\n")
            
            for comp in mode_comparisons:
                f.write(f"\n{comp['year']} - {comp['model']}:\n")
                f.write(f"  BASIC MAE: {comp['basic_mae']:.2f}\n")
                f.write(f"  FULL MAE:  {comp['full_mae']:.2f}\n")
                f.write(f"  Change: {comp['improvement_pct']:+.1f}%\n")
                f.write(f"  Wilcoxon: {format_pvalue(comp['wilcoxon_p'])}\n")
                f.write(f"  Winner: {comp['better_mode']}\n")
    
    print(f"✓ Saved: {output_dir}/SUMMARY.txt")
    
    # CSV with all comparisons
    all_comps = []
    for key, analysis in all_analysis.items():
        if analysis and 'comparisons' in analysis:
            all_comps.extend(analysis['comparisons'])
    
    if all_comps:
        pd.DataFrame(all_comps).to_csv(f'{output_dir}/model_comparisons.csv', index=False)
        print(f"✓ Saved: {output_dir}/model_comparisons.csv")
    
    if mode_comparisons:
        pd.DataFrame(mode_comparisons).to_csv(f'{output_dir}/mode_comparisons.csv', index=False)
        print(f"✓ Saved: {output_dir}/mode_comparisons.csv")


def main():
    """Main execution function."""
    global all_data
    
    print("\n" + "="*80)
    print("AUTOMATIC STATISTICAL VALIDATION")
    print("="*80)
    print("\nThis script automatically:")
    print("  1. Finds all prediction files in data/*_optuna/")
    print("  2. Compares models using Wilcoxon + t-test")
    print("  3. Tests BASIC vs FULL modes")
    print("  4. Generates reports and visualizations")
    print("\n" + "="*80)
    
    # Load all data automatically
    all_data = load_all_predictions()
    
    if not all_data:
        print("\n❌ No data found! Exiting.")
        return
    
    # Analyze each configuration
    all_analysis = {}
    for key, data_info in all_data.items():
        all_analysis[key] = analyze_single_config(data_info)
    
    # Compare modes
    mode_comparisons = compare_modes(all_data)
    
    # Generate visualizations
    create_visualizations(all_analysis, mode_comparisons)
    
    # Save reports
    save_summary(all_analysis, mode_comparisons)
    
    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*80}")
    print("\nAll results saved in: ./statistical_results/")
    print("  - SUMMARY.txt (readable summary)")
    print("  - model_comparisons.csv (detailed data)")
    print("  - mode_comparisons.csv (BASIC vs FULL)")
    print("  - mae_comparison.png (visualizations)")
    print("  - mode_improvement.png (mode analysis)")
    print()


if __name__ == "__main__":
    main()
