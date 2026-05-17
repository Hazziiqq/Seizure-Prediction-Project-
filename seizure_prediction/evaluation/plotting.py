import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

def plot_validation_curve(train_scores, test_scores, param_range, param_name, title, filepath):
    """
    Plots and saves the validation curve.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)

    plt.figure(figsize=(8, 6))
    plt.title(title)
    plt.xlabel(param_name)
    plt.ylabel("Score (F1)")
    plt.ylim(0.0, 1.1)
    
    # We assume log-scale for C parameter
    plt.semilogx(param_range, train_scores_mean, label="Training score", color="darkorange", lw=2)
    plt.fill_between(param_range, train_scores_mean - train_scores_std, train_scores_mean + train_scores_std, alpha=0.2, color="darkorange", lw=2)
    
    plt.semilogx(param_range, test_scores_mean, label="Cross-validation score", color="navy", lw=2)
    plt.fill_between(param_range, test_scores_mean - test_scores_std, test_scores_mean + test_scores_std, alpha=0.2, color="navy", lw=2)
    
    plt.legend(loc="best")
    plt.grid(True)
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()

def plot_learning_curve(train_sizes, train_scores, test_scores, title, filepath):
    """
    Plots and saves the learning curve.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)

    plt.figure(figsize=(8, 6))
    plt.title(title)
    plt.xlabel("Training examples")
    plt.ylabel("Score (F1)")
    plt.ylim(0.0, 1.1)
    plt.grid(True)
    
    plt.fill_between(train_sizes, train_scores_mean - train_scores_std, train_scores_mean + train_scores_std, alpha=0.1, color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std, test_scores_mean + test_scores_std, alpha=0.1, color="g")
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Cross-validation score")

    plt.legend(loc="best")
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()

def plot_grouped_bar(df, x_col, y_col, hue_col, title, ylabel, filepath):
    """
    Plots a grouped bar chart using Seaborn.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x=x_col, y=y_col, hue=hue_col)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.ylim(0.0, 1.05)
    plt.legend(title=hue_col)
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()

def plot_pr_curves(pr_data, title, filepath):
    """
    Plots multiple PR curves on the same figure.
    pr_data is a dictionary where keys are strategy names, 
    and values are tuples (recall_array, precision_array, pr_auc_score)
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    plt.figure(figsize=(8, 6))
    
    for strategy, (recall, precision, auc) in pr_data.items():
        plt.plot(recall, precision, lw=2, label=f"{strategy} (AUC = {auc:.3f})")
        
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend(loc="best")
    plt.grid(True)
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()

def plot_heatmap(data, index, columns, values, title, filepath):
    """
    Plots a heatmap using Seaborn pivot table.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    pivot = data.pivot(index=index, columns=columns, values=values)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(pivot, annot=True, cmap="YlGnBu", fmt=".3f", vmin=0, vmax=1)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filepath)
    plt.close()
