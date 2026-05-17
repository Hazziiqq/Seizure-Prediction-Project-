import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
import os

# Robust absolute path resolution
DATA_DIR = os.path.dirname(os.path.abspath(__file__))

def load_beed():
    """
    Loads the BEED Bangalore EEG Epilepsy Dataset.
    Binary classification target: y
    y > 0 -> 1 (seizure)
    y = 0 -> 0 (non-seizure)
    """
    csv_path = os.path.join(DATA_DIR, 'BEED_Data.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"BEED dataset not found at {csv_path}")
    
    print("Loading BEED dataset...")
    df = pd.read_csv(csv_path)
    X = df.drop(columns=['y'])
    y = df['y'].apply(lambda val: 1 if val > 0 else 0)
    return X, y

def load_uci():
    """
    Loads the UCI Epileptic Seizure dataset.
    Label mapping:
    Class 1 -> seizure (1)
    Classes 2-5 -> non-seizure (0)
    """
    try:
        # Check local file first to save time and avoid network issues
        csv_path = os.path.join(DATA_DIR, 'local_uci_dataset.csv')
        if os.path.exists(csv_path):
            print("Loading local UCI dataset...")
            df = pd.read_csv(csv_path)
            # Drop ID/Unnamed columns if they exist
            if 'Unnamed: 0' in df.columns:
                df = df.drop(columns=['Unnamed: 0'])
            if 'id' in df.columns.str.lower():
                df = df.drop(columns=[col for col in df.columns if col.lower() == 'id'])
            
            X = df.drop(columns=['y'])
            y = df['y']
        else:
            print("Fetching UCI dataset from ucimlrepo...")
            dataset = fetch_ucirepo(id=388)
            X = dataset.data.features
            y = dataset.data.targets['y']
            if 'id' in X.columns.str.lower():
                X = X.drop(columns=[col for col in X.columns if col.lower() == 'id'])
            
    except Exception as e:
        print(f"Failed to load UCI dataset: {e}. Trying secondary fallback...")
        csv_path = os.path.join(DATA_DIR, 'Epileptic Seizure Recognition.csv')
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"UCI local fallback not found at {csv_path}")
            
        df = pd.read_csv(csv_path)
        if 'Unnamed: 0' in df.columns:
            df = df.drop(columns=['Unnamed: 0'])
        if 'id' in df.columns.str.lower():
            df = df.drop(columns=[col for col in df.columns if col.lower() == 'id'])
            
        X = df.drop(columns=['y'])
        y = df['y']
        
    # Mapping labels: 1 -> 1, 2,3,4,5 -> 0
    y = y.apply(lambda val: 1 if val == 1 else 0)
    return X, y

def load_npz():
    """
    Loads the EEG Seizure Analysis Dataset (.npz).
    train_signals: (samples, channels, time_points)
    train_labels: (samples,)
    """
    npz_path = os.path.join(DATA_DIR, 'eeg-predictive_train.npz')
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"EEG Seizure Analysis dataset not found at {npz_path}")
        
    print("Loading EEG Seizure Analysis dataset...")
    data = np.load(npz_path)
    X_3d = data['train_signals']
    y = pd.Series(data['train_labels'])
    
    # Reshape 3D signal to 2D
    n_samples, n_channels, n_time_points = X_3d.shape
    X_2d = X_3d.reshape(n_samples, n_channels * n_time_points)
    
    X = pd.DataFrame(X_2d, columns=[f"feat_{i}" for i in range(X_2d.shape[1])])
    return X, y

def print_dataset_info(name, X, y, feature_type):
    """
    Prints the shape, class distribution, imbalance ratio, and feature type of a dataset.
    """
    print(f"--- {name} Dataset ---")
    print(f"Shape: {X.shape}")
    
    class_counts = y.value_counts().to_dict()
    majority = max(class_counts.values())
    minority = min(class_counts.values())
    ratio = majority / minority if minority > 0 else float('inf')
    
    print(f"Class Distribution: {class_counts}")
    print(f"Imbalance Ratio: 1:{ratio:.2f}")
    print(f"Feature Type: {feature_type}\n")

def get_all_datasets():
    """
    Returns a dictionary with all three real datasets.
    """
    print("Loading datasets...\n")
    
    datasets = {}
    
    X_beed, y_beed = load_beed()
    print_dataset_info("BEED Bangalore", X_beed, y_beed, "Raw Data")
    datasets["BEED"] = (X_beed, y_beed)
    
    X_uci, y_uci = load_uci()
    print_dataset_info("UCI Epileptic Seizure", X_uci, y_uci, "Raw Time-Series")
    datasets["UCI"] = (X_uci, y_uci)
    
    X_npz, y_npz = load_npz()
    print_dataset_info("EEG Seizure Analysis", X_npz, y_npz, "Raw Signal Data (Flattened)")
    datasets["EEG-NPZ"] = (X_npz, y_npz)
    
    return datasets

