import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.decomposition import PCA
from scipy.stats import skew, kurtosis

class ManualFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Extracts manual features per-sample: mean, std, kurtosis, skewness, 
    and a band power approximation.
    
    Note: The FFT across the feature vector is used as an acceptable proxy 
    for band power in this simulation study. It treats each row 
    (e.g., the 178-dimensional feature row in UCI) as a pseudo-time-series.
    """
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_arr = np.array(X)
        
        # If a single sample is passed (1D), reshape it to 2D
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
            
        mean_vals = np.mean(X_arr, axis=1, keepdims=True)
        std_vals = np.std(X_arr, axis=1, keepdims=True)
        
        # Handle constant features/rows where skew/kurtosis might be NaN
        skew_vals = skew(X_arr, axis=1, nan_policy='omit')
        skew_vals = np.nan_to_num(skew_vals).reshape(-1, 1)
        
        kurt_vals = kurtosis(X_arr, axis=1, nan_policy='omit')
        kurt_vals = np.nan_to_num(kurt_vals).reshape(-1, 1)
        
        # Band power proxy using FFT
        # We take the magnitude spectrum and sum it into two arbitrary "bands" (low and high)
        fft_vals = np.abs(np.fft.rfft(X_arr, axis=1))
        mid = max(1, fft_vals.shape[1] // 2)
        low_band = np.sum(fft_vals[:, :mid], axis=1, keepdims=True)
        high_band = np.sum(fft_vals[:, mid:], axis=1, keepdims=True)
        
        return np.hstack((mean_vals, std_vals, skew_vals, kurt_vals, low_band, high_band))

def get_pipeline_a(n_features):
    """
    Returns Pipeline A (typically for raw EEG).
    StandardScaler -> VarianceThreshold -> SelectKBest (k=50)
    
    Args:
        n_features (int): Number of features in the input dataset to cap k.
    """
    k = min(50, n_features)
    return Pipeline([
        ('scaler', StandardScaler()),
        # small threshold to simulate removing features with near-zero variance (like a bandpass filter removing DC)
        ('var_thresh', VarianceThreshold(threshold=0.01)), 
        ('selector', SelectKBest(score_func=f_classif, k=k))
    ])

def get_pipeline_b():
    """
    Returns Pipeline B (typically for extracted features).
    Manual feature extraction -> MinMaxScaler -> PCA(0.95)
    """
    return Pipeline([
        ('extractor', ManualFeatureExtractor()),
        ('scaler', MinMaxScaler()),
        ('pca', PCA(n_components=0.95, random_state=42))
    ])
