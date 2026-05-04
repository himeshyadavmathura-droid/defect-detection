"""
Diagnostic script to understand model behavior.
Tests on original (non-augmented) images only.
"""

import os
import glob
from inspect_part import inspect_part


def test_original_images():
    """
    Test only original images (not augmented ones).
    """
    print("="*70)
    print("Testing ORIGINAL (non-augmented) images only")
    print("="*70)
    
    # Test original GOOD images (files like 000.png, 001.png, not aug_*)
    print("\n--- Original GOOD images ---")
    good_images = [f for f in glob.glob("dataset/good/*") if not os.path.basename(f).startswith("aug_")]
    
    good_results = []
    for img in good_images[:10]:  # Test first 10
        result = inspect_part(img)
        good_results.append(result)
        print(f"{os.path.basename(img)}: {result['status']} ({result['confidence']:.4f})")
    
    # Test original DEFECTIVE images
    print("\n--- Original DEFECTIVE images ---")
    defective_images = [f for f in glob.glob("dataset/defective/*") if not os.path.basename(f).startswith("aug_")]
    
    defective_results = []
    for img in defective_images[:10]:  # Test first 10
        result = inspect_part(img)
        defective_results.append(result)
        print(f"{os.path.basename(img)}: {result['status']} ({result['confidence']:.4f})")
    
    # Statistics
    print("\n" + "="*70)
    print("STATISTICS (Original images only)")
    print("="*70)
    
    good_confidences = [r['confidence'] for r in good_results]
    defective_confidences = [r['confidence'] for r in defective_results]
    
    import numpy as np
    print(f"\nGOOD images:")
    print(f"  Mean confidence: {np.mean(good_confidences):.4f}")
    print(f"  Min: {min(good_confidences):.4f}, Max: {max(good_confidences):.4f}")
    print(f"  Correctly classified: {sum(1 for r in good_results if r['status'] == 'GOOD')}/{len(good_results)}")
    
    print(f"\nDEFECTIVE images:")
    print(f"  Mean confidence: {np.mean(defective_confidences):.4f}")
    print(f"  Min: {min(defective_confidences):.4f}, Max: {max(defective_confidences):.4f}")
    print(f"  Correctly classified: {sum(1 for r in defective_results if r['status'] == 'DEFECTIVE')}/{len(defective_results)}")


if __name__ == "__main__":
    test_original_images()
