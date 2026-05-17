import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, average_precision_score, roc_auc_score, classification_report
from tabulate import tabulate
import os

def calculate_metrics(y_true, y_pred, y_prob=None):
    """
    Calculates key evaluation metrics.
    
    Args:
        y_true (array-like): True labels.
        y_pred (array-like): Predicted labels.
        y_prob (array-like, optional): Predicted probabilities for the positive class.
        
    Returns:
        dict: Dictionary containing accuracy, f1_macro, f1_binary, pr_auc, roc_auc, and the classification report string.
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'f1_binary': f1_score(y_true, y_pred, average='binary'),
        'report': classification_report(y_true, y_pred, output_dict=False)
    }
    
    if y_prob is not None:
        metrics['pr_auc'] = average_precision_score(y_true, y_prob)
        metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
    else:
        metrics['pr_auc'] = None
        metrics['roc_auc'] = None
        
    return metrics

def print_and_save_results(results_list, filepath, headers):
    """
    Prints results using tabulate and saves them to a CSV.
    
    Args:
        results_list (list of dicts or list of lists): The results data.
        filepath (str): Path to save the CSV file.
        headers (list of str): The column headers.
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    df = pd.DataFrame(results_list, columns=headers)
    
    print("\n" + tabulate(df, headers='keys', tablefmt='grid', showindex=False))
    
    df.to_csv(filepath, index=False)
    print(f"\nResults saved to {filepath}\n")
