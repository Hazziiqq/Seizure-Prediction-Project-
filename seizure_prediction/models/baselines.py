from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from seizure_prediction.preprocessing.pipelines import get_pipeline_a, get_pipeline_b
from seizure_prediction.evaluation.metrics import calculate_metrics, print_and_save_results

def run_baseline_experiments(datasets):
    """
    Runs baseline logistic regression on all combinations of datasets and pipelines.
    Uses stratified splitting due to class imbalance.
    """
    print("="*60 + "\nSECTION 3: BASELINE RESULTS\n" + "="*60)
    
    results = []
    
    for db_name, (X, y) in datasets.items():
        # Stratified train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        pipelines = {
            'Pipeline A': get_pipeline_a(X_train.shape[1]),
            'Pipeline B': get_pipeline_b()
        }
        
        for pipe_name, pipeline in pipelines.items():
            print(f"Running Baseline: {db_name} with {pipe_name}...")
            
            # Fit pipeline
            X_train_trans = pipeline.fit_transform(X_train, y_train)
            X_test_trans = pipeline.transform(X_test)
            
            # Print transformed shape
            print(f"Transformed shape ({pipe_name}): {X_train_trans.shape}")
            
            # Baseline model
            clf = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=42)
            clf.fit(X_train_trans, y_train)
            
            # Predictions
            y_pred = clf.predict(X_test_trans)
            y_prob = clf.predict_proba(X_test_trans)[:, 1]
            
            # Metrics
            metrics = calculate_metrics(y_test, y_pred, y_prob)
            
            print(f"Classification Report:\n{metrics['report']}\n")
            
            results.append({
                'Dataset': db_name,
                'Pipeline': pipe_name,
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'F1_Macro': f"{metrics['f1_macro']:.4f}",
                'F1_Binary': f"{metrics['f1_binary']:.4f}",
                'PR-AUC': f"{metrics['pr_auc']:.4f}",
                'ROC-AUC': f"{metrics['roc_auc']:.4f}"
            })
            
    headers = ['Dataset', 'Pipeline', 'Accuracy', 'F1_Macro', 'F1_Binary', 'PR-AUC', 'ROC-AUC']
    print_and_save_results(results, "seizure_prediction/results/baseline_results.csv", headers)
    
    return results
