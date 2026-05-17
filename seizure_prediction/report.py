import pandas as pd
import numpy as np
from scipy.stats import ttest_rel
from tabulate import tabulate
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from seizure_prediction.evaluation.metrics import calculate_metrics
from seizure_prediction.evaluation.plotting import plot_grouped_bar, plot_heatmap
from seizure_prediction.preprocessing.pipelines import get_pipeline_a

def generate_comparative_analysis(datasets, baseline_results, reg_results, imb_results):
    """
    SECTION 7: Comparative Analysis
    """
    print("="*60 + "\nSECTION 7: COMPARATIVE ANALYSIS\n" + "="*60)
    
    # 1. Pipeline A vs B
    print("\n--- Pipeline A vs Pipeline B ---")
    df_base = pd.DataFrame(baseline_results)
    df_base['F1_Binary'] = df_base['F1_Binary'].astype(float)
    
    plot_grouped_bar(
        df_base, x_col='Dataset', y_col='F1_Binary', hue_col='Pipeline',
        title='Pipeline Comparison (F1 Score)', ylabel='F1 Score',
        filepath='seizure_prediction/results/pipeline_comparison.png'
    )
    print("Saved pipeline comparison bar chart to seizure_prediction/results/pipeline_comparison.png")
    
    # 2. Regularisation Generalisation
    print("\n--- Regularisation Generalisation ---")
    reg_summary = reg_results.groupby('Regulariser')['F1'].agg(['mean', 'std']).reset_index()
    print(tabulate(reg_summary, headers='keys', tablefmt='grid', showindex=False))
    
    # 3. Paired t-test
    print("\n--- Statistical Significance (ElasticNet vs L1/L2) ---")
    en_f1 = reg_results[reg_results['Regulariser'] == 'ElasticNet']['CV_F1_Mean'].values
    l1_f1 = reg_results[reg_results['Regulariser'] == 'L1']['CV_F1_Mean'].values
    l2_f1 = reg_results[reg_results['Regulariser'] == 'L2']['CV_F1_Mean'].values
    
    if len(en_f1) > 1:
        t_l1, p_l1 = ttest_rel(en_f1, l1_f1)
        t_l2, p_l2 = ttest_rel(en_f1, l2_f1)
        print(f"ElasticNet vs L1: p-value = {p_l1:.4f}")
        print(f"ElasticNet vs L2: p-value = {p_l2:.4f}")
    else:
        print("Not enough data points for paired t-test.")
    
    # 4. Interaction Heatmap (EEG-NPZ)
    print("\n--- Interaction Heatmap (Regulariser x Imbalance) ---")
    print("Running 3x3 grid on EEG-NPZ...")
    
    X_kag, y_kag = datasets["EEG-NPZ"]
    X_train, X_test, y_train, y_test = train_test_split(
        X_kag, y_kag, test_size=0.2, random_state=42, stratify=y_kag
    )
    
    pipe = get_pipeline_a(X_train.shape[1])
    X_train_trans = pipe.fit_transform(X_train, y_train)
    X_test_trans = pipe.transform(X_test)
    
    regularisers = {
        'L1': LogisticRegression(penalty='l1', C=1.0, solver='liblinear', random_state=42, max_iter=1000),
        'L2': LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', random_state=42, max_iter=1000),
        'ElasticNet': LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, C=1.0, random_state=42, max_iter=1000)
    }
    
    samplers = {
        'SMOTE': SMOTE(random_state=42),
        'RandomUnderSampler': RandomUnderSampler(random_state=42),
        'ClassWeight': 'balanced'
    }
    
    heatmap_data = []
    
    import warnings
    for reg_name, clf_base in regularisers.items():
        for samp_name, sampler in samplers.items():
            
            # Recreate model to avoid modifying the base ones
            if reg_name == 'L1':
                clf = LogisticRegression(penalty='l1', C=1.0, solver='liblinear', random_state=42, max_iter=1000)
            elif reg_name == 'L2':
                clf = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', random_state=42, max_iter=1000)
            else:
                clf = LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, C=1.0, random_state=42, max_iter=1000)
            
            if samp_name == 'ClassWeight':
                clf.set_params(class_weight='balanced')
                X_res, y_res = X_train_trans, y_train
            else:
                X_res, y_res = sampler.fit_resample(X_train_trans, y_train)
            
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(X_res, y_res)
                
            y_prob = clf.predict_proba(X_test_trans)[:, 1]
            y_pred = clf.predict(X_test_trans)
            metrics = calculate_metrics(y_test, y_pred, y_prob)
            
            heatmap_data.append({
                'Regulariser': reg_name,
                'Imbalance': samp_name,
                'PR-AUC': metrics['pr_auc']
            })
            
    df_heatmap = pd.DataFrame(heatmap_data)
    plot_heatmap(
        df_heatmap, index='Regulariser', columns='Imbalance', values='PR-AUC',
        title='PR-AUC: Regulariser vs Imbalance (EEG-NPZ)',
        filepath='seizure_prediction/results/interaction_heatmap.png'
    )
    print("Saved interaction heatmap to seizure_prediction/results/interaction_heatmap.png")
    
    # 5. Final Ranked Summary Table
    print_final_summary(datasets.keys(), df_base, reg_results, imb_results, df_heatmap)

def print_final_summary(dataset_names, df_base, df_reg, df_imb, df_heatmap):
    """
    Prints the best configuration per dataset.
    """
    print("\n" + "="*60 + "\nFINAL OUTPUT: BEST CONFIGURATIONS\n" + "="*60)
    
    summary = []
    
    for db in dataset_names:
        # Best Pipeline
        base_db = df_base[df_base['Dataset'] == db]
        best_pipe = base_db.loc[base_db['PR-AUC'].astype(float).idxmax()]['Pipeline'] if not base_db.empty else 'N/A'
        
        # Best Regulariser (Model)
        reg_db = df_reg[df_reg['Dataset'] == db]
        best_reg = reg_db.loc[reg_db['PR-AUC'].astype(float).idxmax()]['Regulariser'] if not reg_db.empty else 'N/A'
        
        # Best Imbalance
        imb_db = df_imb[df_imb['Dataset'] == db]
        best_imb = imb_db.loc[imb_db['PR-AUC'].astype(float).idxmax()]['Strategy'] if not imb_db.empty else 'N/A'
        
        # We will just take the max PR-AUC from any of the experiments as the 'Best PR-AUC' for this summary
        max_auc = 0.0
        if not base_db.empty: max_auc = max(max_auc, base_db['PR-AUC'].astype(float).max())
        if not df_reg.empty: max_auc = max(max_auc, df_reg[df_reg['Dataset'] == db]['PR-AUC'].astype(float).max())
        if not imb_db.empty: max_auc = max(max_auc, imb_db['PR-AUC'].astype(float).max())
        if db == "EEG-NPZ" and not df_heatmap.empty: max_auc = max(max_auc, df_heatmap['PR-AUC'].astype(float).max())
            
        # Format Best Pipeline
        pipe_str = "A" if "Pipeline A" in best_pipe else "B"
        
        summary.append({
            'Dataset': db,
            'Best Pipeline': pipe_str,
            'Best Model': best_reg,
            'Best Imbalance Method': best_imb,
            'Best PR-AUC': f"{max_auc:.3f}"
        })
        
    print(tabulate(summary, headers='keys', tablefmt='pipe', showindex=False))
