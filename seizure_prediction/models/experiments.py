import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import validation_curve, learning_curve, train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from seizure_prediction.evaluation.metrics import calculate_metrics, print_and_save_results
from seizure_prediction.evaluation.plotting import plot_validation_curve, plot_learning_curve, plot_grouped_bar, plot_pr_curves, plot_heatmap
from seizure_prediction.preprocessing.pipelines import get_pipeline_a
import warnings

def run_overfitting_underfitting(datasets):
    """
    SECTION 4: Overfitting and Underfitting.
    Runs on all datasets using variants of Pipeline A.
    """
    print("="*60 + "\nSECTION 4: OVERFITTING AND UNDERFITTING\n" + "="*60)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    param_range = np.logspace(-3, 4, 8) # [0.001, 0.01, 0.1, 1, 10, 100, 1000, 10000]
    
    for db_name, (X, y) in datasets.items():
        print(f"\n--- Running Overfitting/Underfitting Study on {db_name} ---")
        n_features = X.shape[1]
        
        # Underfitting
        under_pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('var_thresh', VarianceThreshold(threshold=0.01)),
            ('selector', SelectKBest(score_func=f_classif, k=min(5, n_features))),
            ('clf', LogisticRegression(C=0.001, solver='lbfgs', max_iter=1000, random_state=42))
        ])
        
        # Baseline
        base_pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('var_thresh', VarianceThreshold(threshold=0.01)),
            ('selector', SelectKBest(score_func=f_classif, k=min(50, n_features))),
            ('clf', LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000, random_state=42))
        ])
        
        # Overfitting
        over_pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('var_thresh', VarianceThreshold(threshold=0.01)),
            ('selector', SelectKBest(score_func=f_classif, k=min(20, n_features))),
            ('poly', PolynomialFeatures(degree=2)),
            ('clf', LogisticRegression(C=10000, solver='lbfgs', max_iter=5000, random_state=42))
        ])
        
        scenarios = {
            'Underfitting': under_pipe,
            'Baseline': base_pipe,
            'Overfitting': over_pipe
        }
        
        for name, pipe in scenarios.items():
            print(f"Running {db_name} - {name} validation curve...")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                train_scores, test_scores = validation_curve(
                    pipe, X, y, param_name="clf__C", param_range=param_range,
                    cv=cv, scoring="f1", n_jobs=-1
                )
            plot_validation_curve(
                train_scores, test_scores, param_range, "log(C)",
                f"Validation Curve ({db_name} - {name})",
                f"seizure_prediction/results/validation_curve_{db_name.lower()}_{name.lower()}.png"
            )
            
            print(f"Running {db_name} - {name} learning curve...")
            train_sizes = np.linspace(0.1, 1.0, 8)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                train_sizes_abs, train_scores_lc, test_scores_lc = learning_curve(
                    pipe, X, y, train_sizes=train_sizes,
                    cv=cv, scoring="f1", n_jobs=-1
                )
            plot_learning_curve(
                train_sizes_abs, train_scores_lc, test_scores_lc,
                f"Learning Curve ({db_name} - {name})",
                f"seizure_prediction/results/learning_curve_{db_name.lower()}_{name.lower()}.png"
            )

def run_regularisation_study(datasets):
    """
    SECTION 5: Regularisation Study
    """
    print("="*60 + "\nSECTION 5: REGULARISATION STUDY\n" + "="*60)
    
    models = {
        'L1': LogisticRegression(penalty='l1', C=1.0, solver='liblinear', random_state=42, max_iter=1000),
        'L2': LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', random_state=42, max_iter=1000),
        'ElasticNet': LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, C=1.0, random_state=42, max_iter=2000)
    }
    
    results = []
    plot_data = []
    
    for db_name, (X, y) in datasets.items():
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Apply Pipeline A
        pipe = get_pipeline_a(X_train.shape[1])
        X_train_trans = pipe.fit_transform(X_train, y_train)
        X_test_trans = pipe.transform(X_test)
        
        for model_name, clf in models.items():
            # Stability (5-fold CV)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cv_scores = cross_val_score(clf, X_train_trans, y_train, cv=cv, scoring='f1')
            
            # Fit on full train for test eval
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(X_train_trans, y_train)
            y_pred = clf.predict(X_test_trans)
            y_prob = clf.predict_proba(X_test_trans)[:, 1]
            
            metrics = calculate_metrics(y_test, y_pred, y_prob)
            
            # Sparsity
            coefs = clf.coef_
            sparsity = np.mean(np.abs(coefs) < 1e-4)
            
            results.append({
                'Dataset': db_name,
                'Regulariser': model_name,
                'F1': metrics['f1_binary'],
                'PR-AUC': metrics['pr_auc'],
                'Sparsity': sparsity,
                'CV_F1_Mean': np.mean(cv_scores),
                'CV_F1_Std': np.std(cv_scores)
            })
            
            plot_data.append({
                'Dataset': db_name,
                'Regulariser': model_name,
                'F1 Score': metrics['f1_binary']
            })

    # Plot
    df_plot = pd.DataFrame(plot_data)
    plot_grouped_bar(
        df_plot, x_col='Dataset', y_col='F1 Score', hue_col='Regulariser',
        title='Regularisation Comparison (F1 Score)', ylabel='F1 Score',
        filepath='seizure_prediction/results/regularisation_comparison.png'
    )
    
    # Save the full quantitative tabular regularisation results to results/
    df_results = pd.DataFrame(results)
    df_results.to_csv("seizure_prediction/results/regularisation_results.csv", index=False)
    print("Saved regularisation results to seizure_prediction/results/regularisation_results.csv")
    
    return df_results

def run_imbalance_handling(datasets):
    """
    SECTION 6: Class Imbalance Handling
    """
    print("="*60 + "\nSECTION 6: CLASS IMBALANCE HANDLING\n" + "="*60)
    
    results = []
    pr_data_npz = {}
    
    for db_name, (X, y) in datasets.items():
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Apply Pipeline A
        pipe = get_pipeline_a(X_train.shape[1])
        X_train_trans = pipe.fit_transform(X_train, y_train)
        X_test_trans = pipe.transform(X_test)
        
        strategies = {
            'Baseline': (None, LogisticRegression(random_state=42, max_iter=1000)),
            'SMOTE': (SMOTE(random_state=42), LogisticRegression(random_state=42, max_iter=1000)),
            'RandomUnderSampler': (RandomUnderSampler(random_state=42), LogisticRegression(random_state=42, max_iter=1000)),
            'ClassWeight': (None, LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))
        }
        
        for strategy, (sampler, clf) in strategies.items():
            if sampler is not None:
                X_res, y_res = sampler.fit_resample(X_train_trans, y_train)
            else:
                X_res, y_res = X_train_trans, y_train
                
            clf.fit(X_res, y_res)
            y_pred = clf.predict(X_test_trans)
            y_prob = clf.predict_proba(X_test_trans)[:, 1]
            
            metrics = calculate_metrics(y_test, y_pred, y_prob)
            report_dict = classification_report(y_test, y_pred, output_dict=True)
            
            precision = report_dict['1']['precision'] if '1' in report_dict else report_dict['1.0']['precision']
            recall = report_dict['1']['recall'] if '1' in report_dict else report_dict['1.0']['recall']
            
            results.append({
                'Dataset': db_name,
                'Strategy': strategy,
                'Precision': precision,
                'Recall': recall,
                'F1': metrics['f1_binary'],
                'PR-AUC': metrics['pr_auc']
            })
            
            # Save PR curve data for EEG-NPZ
            if db_name == "EEG-NPZ":
                from sklearn.metrics import precision_recall_curve
                prec_arr, rec_arr, _ = precision_recall_curve(y_test, y_prob)
                pr_data_npz[strategy] = (rec_arr, prec_arr, metrics['pr_auc'])
                
    # Plot EEG-NPZ PR curves
    plot_pr_curves(pr_data_npz, "PR Curves (EEG-NPZ)", "seizure_prediction/results/pr_curves.png")
    
    # Save table
    df_res = pd.DataFrame(results)
    df_res.to_csv("seizure_prediction/results/imbalance_results.csv", index=False)
    
    # We will format this into a tabulate print in report.py or main.py
    return df_res
