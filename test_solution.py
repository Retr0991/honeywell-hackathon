#!/usr/bin/env python3
"""
Test script to validate the anomaly detection solution.

This script runs comprehensive tests to ensure the solution meets all requirements.
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import sys

def test_solution():
    """Run comprehensive tests on the anomaly detection solution."""
    
    print("=" * 60)
    print("TESTING ANOMALY DETECTION SOLUTION")
    print("=" * 60)
    
    # Test 1: Check if output file exists
    print("\n1. Checking output file existence...")
    if os.path.exists('output_with_anomalies.csv'):
        print("✓ Output file exists")
    else:
        print("✗ Output file not found")
        return False
    
    # Test 2: Load and validate output structure
    print("\n2. Validating output structure...")
    try:
        df = pd.read_csv('output_with_anomalies.csv')
        print(f"✓ Output loaded successfully: {df.shape}")
        
        # Check for required new columns
        required_cols = ['abnormality_score'] + [f'top_feature_{i}' for i in range(1, 8)]
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"✗ Missing columns: {missing_cols}")
            return False
        else:
            print("✓ All required columns present")
            
    except Exception as e:
        print(f"✗ Error loading output: {e}")
        return False
    
    # Test 3: Validate abnormality_score column
    print("\n3. Validating abnormality_score column...")
    scores = df['abnormality_score']
    
    # Check data type
    if not pd.api.types.is_numeric_dtype(scores):
        print("✗ abnormality_score is not numeric")
        return False
    
    # Check range
    if scores.min() < 0 or scores.max() > 100:
        print(f"✗ Score range invalid: {scores.min():.2f} to {scores.max():.2f}")
        return False
    else:
        print(f"✓ Score range valid: {scores.min():.2f} to {scores.max():.2f}")
    
    # Check for NaN values
    if scores.isnull().any():
        print("✗ abnormality_score contains NaN values")
        return False
    else:
        print("✓ No NaN values in scores")
    
    # Test 4: Validate training period constraints
    print("\n4. Validating training period constraints...")
    df['Time'] = pd.to_datetime(df['Time'])
    train_start = pd.to_datetime('1/1/2004 0:00')
    train_end = pd.to_datetime('1/5/2004 23:59')
    train_mask = (df['Time'] >= train_start) & (df['Time'] <= train_end)
    train_scores = scores[train_mask]
    
    train_mean = train_scores.mean()
    train_max = train_scores.max()
    
    print(f"Training period mean: {train_mean:.2f} (target: < 10)")
    print(f"Training period max: {train_max:.2f} (target: < 25)")
    
    if train_mean >= 10:
        print("✗ Training period mean constraint violated")
        return False
    
    if train_max >= 25:
        print("✗ Training period max constraint violated")
        return False
    
    print("✓ Training period constraints satisfied")
    
    # Test 5: Validate top_feature columns
    print("\n5. Validating top_feature columns...")
    feature_cols = [f'top_feature_{i}' for i in range(1, 8)]
    
    # Get original feature names
    original_features = [col for col in df.columns if col not in 
                        ['Time'] + ['abnormality_score'] + feature_cols]
    
    valid_features = True
    for col in feature_cols:
        unique_values = df[col].unique()
        # Remove empty strings for validation
        non_empty_values = [v for v in unique_values if v != '']
        
        # Check if all non-empty values are valid feature names
        invalid_features = [v for v in non_empty_values if v not in original_features]
        if invalid_features:
            print(f"✗ Invalid feature names in {col}: {invalid_features[:5]}")
            valid_features = False
    
    if valid_features:
        print("✓ All feature names are valid")
    else:
        return False
    
    # Test 6: Check for smooth score transitions
    print("\n6. Checking score smoothness...")
    score_diffs = np.abs(np.diff(scores))
    max_jump = score_diffs.max()
    mean_jump = score_diffs.mean()
    
    print(f"Max score jump: {max_jump:.2f}")
    print(f"Mean score jump: {mean_jump:.2f}")
    
    # Reasonable threshold for smoothness
    if max_jump > 50:  # No sudden jumps > 50 points
        print("✗ Scores have sudden jumps")
        return False
    else:
        print("✓ Score transitions are smooth")
    
    # Test 7: Validate data completeness
    print("\n7. Validating data completeness...")
    original_df = pd.read_csv('TEP_Train_Test.csv')
    
    if len(df) != len(original_df):
        print(f"✗ Row count mismatch: {len(df)} vs {len(original_df)}")
        return False
    
    # Check if all original columns are preserved
    original_cols = set(original_df.columns)
    output_cols = set(df.columns)
    missing_original = original_cols - output_cols
    
    if missing_original:
        print(f"✗ Missing original columns: {missing_original}")
        return False
    else:
        print("✓ All original data preserved")
    
    # Test 8: Performance validation
    print("\n8. Performance summary...")
    analysis_start = pd.to_datetime('1/1/2004 0:00')
    analysis_end = pd.to_datetime('1/19/2004 7:59')
    analysis_mask = (df['Time'] >= analysis_start) & (df['Time'] <= analysis_end)
    analysis_scores = scores[analysis_mask]
    
    print(f"Total data points: {len(df)}")
    print(f"Analysis period points: {len(analysis_scores)}")
    print(f"Training period points: {len(train_scores)}")
    
    # Score distribution
    ranges = [(0, 10), (11, 30), (31, 60), (61, 90), (91, 100)]
    range_names = ["Normal", "Slightly unusual", "Moderate", "Significant", "Severe"]
    
    print("\nAnomaly distribution:")
    for (min_s, max_s), name in zip(ranges, range_names):
        count = np.sum((analysis_scores >= min_s) & (analysis_scores <= max_s))
        pct = (count / len(analysis_scores)) * 100
        print(f"  {name} ({min_s}-{max_s}): {count} ({pct:.1f}%)")
    
    print("\n" + "=" * 60)
    print("✓ ALL TESTS PASSED - SOLUTION IS VALID!")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    success = test_solution()
    sys.exit(0 if success else 1)
