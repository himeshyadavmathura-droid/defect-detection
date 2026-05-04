"""
Comprehensive test script to evaluate model performance on multiple images.
Tests confidence distribution across good and defective images.
"""

import os
import glob
import numpy as np
from inspect_part import inspect_part


def test_multiple_images(image_dir, expected_status, max_images=10):
    """
    Test classification on multiple images from a directory.
    
    Args:
        image_dir: Directory containing test images
        expected_status: Expected classification status ("GOOD" or "DEFECTIVE")
        max_images: Maximum number of images to test
        
    Returns:
        List of (image_path, result) tuples
    """
    images = glob.glob(os.path.join(image_dir, "*"))[:max_images]
    results = []
    
    for image_path in images:
        result = inspect_part(image_path)
        results.append((image_path, result))
    
    return results


def analyze_results(results, expected_status):
    """
    Analyze test results and compute statistics.
    
    Args:
        results: List of (image_path, result) tuples
        expected_status: Expected classification status
        
    Returns:
        Dictionary with statistics
    """
    confidences = [r[1]['confidence'] for r in results]
    statuses = [r[1]['status'] for r in results]
    
    correct = sum(1 for s in statuses if s == expected_status)
    total = len(statuses)
    accuracy = correct / total if total > 0 else 0
    
    stats = {
        'total': total,
        'correct': correct,
        'accuracy': accuracy,
        'min_confidence': min(confidences) if confidences else 0,
        'max_confidence': max(confidences) if confidences else 0,
        'mean_confidence': np.mean(confidences) if confidences else 0,
        'median_confidence': np.median(confidences) if confidences else 0,
        'std_confidence': np.std(confidences) if confidences else 0
    }
    
    return stats


def run_comprehensive_tests():
    """
    Run comprehensive validation tests on multiple images.
    """
    print("="*70)
    print("Comprehensive Model Validation")
    print("="*70)
    
    # Test GOOD images
    print("\n--- Testing GOOD images ---")
    good_results = test_multiple_images("dataset/good", "GOOD", max_images=20)
    good_stats = analyze_results(good_results, "GOOD")
    
    print(f"\nGOOD Images Statistics:")
    print(f"  Total tested: {good_stats['total']}")
    print(f"  Correctly classified: {good_stats['correct']}/{good_stats['total']}")
    print(f"  Accuracy: {good_stats['accuracy']*100:.2f}%")
    print(f"  Confidence range: {good_stats['min_confidence']:.4f} - {good_stats['max_confidence']:.4f}")
    print(f"  Mean confidence: {good_stats['mean_confidence']:.4f}")
    print(f"  Median confidence: {good_stats['median_confidence']:.4f}")
    print(f"  Std deviation: {good_stats['std_confidence']:.4f}")
    
    # Test DEFECTIVE images
    print("\n--- Testing DEFECTIVE images ---")
    defective_results = test_multiple_images("dataset/defective", "DEFECTIVE", max_images=20)
    defective_stats = analyze_results(defective_results, "DEFECTIVE")
    
    print(f"\nDEFECTIVE Images Statistics:")
    print(f"  Total tested: {defective_stats['total']}")
    print(f"  Correctly classified: {defective_stats['correct']}/{defective_stats['total']}")
    print(f"  Accuracy: {defective_stats['accuracy']*100:.2f}%")
    print(f"  Confidence range: {defective_stats['min_confidence']:.4f} - {defective_stats['max_confidence']:.4f}")
    print(f"  Mean confidence: {defective_stats['mean_confidence']:.4f}")
    print(f"  Median confidence: {defective_stats['median_confidence']:.4f}")
    print(f"  Std deviation: {defective_stats['std_confidence']:.4f}")
    
    # Overall summary
    print("\n" + "="*70)
    print("OVERALL SUMMARY")
    print("="*70)
    
    total_tested = good_stats['total'] + defective_stats['total']
    total_correct = good_stats['correct'] + defective_stats['correct']
    overall_accuracy = total_correct / total_tested if total_tested > 0 else 0
    
    print(f"Total images tested: {total_tested}")
    print(f"Overall accuracy: {overall_accuracy*100:.2f}%")
    print(f"\nGOOD confidence: {good_stats['mean_confidence']:.4f} (target: 0.6000+)")
    print(f"DEFECTIVE confidence: {defective_stats['mean_confidence']:.4f} (target: 0.9000+)")
    
    # Check if targets are met
    print("\n" + "="*70)
    print("TARGET EVALUATION")
    print("="*70)
    
    good_target_met = good_stats['mean_confidence'] >= 0.60
    defective_target_met = defective_stats['mean_confidence'] >= 0.90
    accuracy_target_met = overall_accuracy >= 0.80
    
    print(f"✓ GOOD confidence ≥ 60%: {'PASS' if good_target_met else 'FAIL'} ({good_stats['mean_confidence']*100:.2f}%)")
    print(f"✓ DEFECTIVE confidence ≥ 90%: {'PASS' if defective_target_met else 'FAIL'} ({defective_stats['mean_confidence']*100:.2f}%)")
    print(f"✓ Overall accuracy ≥ 80%: {'PASS' if accuracy_target_met else 'FAIL'} ({overall_accuracy*100:.2f}%)")
    
    if good_target_met and defective_target_met and accuracy_target_met:
        print("\n🎉 All targets MET! Model is ready for deployment.")
    else:
        print("\n⚠️  Some targets NOT MET. Further tuning may be needed.")
        
        if not good_target_met:
            print(f"\n   GOOD confidence is {good_stats['mean_confidence']*100:.2f}% (target: 60%+)")
            print("   Recommendation: Lower CONFIDENCE_THRESHOLD in inspect_part.py")
            suggested_threshold = max(0.30, good_stats['mean_confidence'] - 0.10)
            print(f"   Suggested threshold: {suggested_threshold:.2f}")
    
    print("="*70)


if __name__ == "__main__":
    run_comprehensive_tests()
