import warnings
from seizure_prediction.data.loader import get_all_datasets
from seizure_prediction.models.baselines import run_baseline_experiments
from seizure_prediction.models.experiments import run_overfitting_underfitting, run_regularisation_study, run_imbalance_handling
from seizure_prediction.report import generate_comparative_analysis

def main():
    # Suppress warnings for cleaner output
    warnings.filterwarnings("ignore")
    
    print("="*60)
    print("EPILEPTIC SEIZURE PREDICTION STUDY".center(60))
    print("="*60 + "\n")
    
    print("="*60 + "\nSECTION 1 & 2: DATASETS AND PREPROCESSING\n" + "="*60)
    datasets = get_all_datasets()
    
    # Section 3
    baseline_results = run_baseline_experiments(datasets)
    
    # Section 4
    run_overfitting_underfitting(datasets)
    
    # Section 5
    reg_results = run_regularisation_study(datasets)
    
    # Section 6
    imb_results = run_imbalance_handling(datasets)
    
    # Section 7 + Final Summary
    generate_comparative_analysis(datasets, baseline_results, reg_results, imb_results)
    
    print("\nPipeline execution complete. All results saved to the 'results/' directory.")

if __name__ == "__main__":
    main()
