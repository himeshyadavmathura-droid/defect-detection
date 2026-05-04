"""
Validation test script for defect detection model.
Tests the model with sample images before deployment to Raspberry Pi.
"""

import os
import glob
from inspect_part import inspect_part


def test_classification(image_path, expected_status):
    """
    Test classification on a single image.
    
    Args:
        image_path: Path to test image
        expected_status: Expected classification status ("GOOD" or "DEFECTIVE")
        
    Returns:
        True if classification matches expected status, False otherwise
    """
    print(f"\nTesting: {image_path}")
    print(f"Expected: {expected_status}")
    
    # Run classification
    result = inspect_part(image_path)
    
    # Check if result matches expected
    actual_status = result.get("status")
    print(f"Actual: {actual_status}")
    
    if actual_status == expected_status:
        print("✓ PASS")
        return True
    else:
        print("✗ FAIL")
        return False


def run_tests():
    """
    Run validation tests on sample images from dataset.
    Tests at least one good and one defective image.
    """
    print("="*60)
    print("Model Validation Tests")
    print("="*60)
    
    test_results = []
    
    # Test good images
    print("\n--- Testing GOOD images ---")
    good_images = glob.glob("dataset/good/*")
    if good_images:
        # Test first good image
        test_image = good_images[0]
        result = test_classification(test_image, "GOOD")
        test_results.append(("GOOD image", result))
    else:
        print("Warning: No images found in dataset/good/")
    
    # Test defective images
    print("\n--- Testing DEFECTIVE images ---")
    defective_images = glob.glob("dataset/defective/*")
    if defective_images:
        # Test first defective image
        test_image = defective_images[0]
        result = test_classification(test_image, "DEFECTIVE")
        test_results.append(("DEFECTIVE image", result))
    else:
        print("Warning: No images found in dataset/defective/")
    
    # Print summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    if not test_results:
        print("No tests were run. Please add images to dataset/good/ and dataset/defective/")
        return
    
    passed = sum(1 for _, result in test_results if result)
    total = len(test_results)
    
    print(f"Tests passed: {passed}/{total}")
    
    for test_name, result in test_results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {test_name}: {status}")
    
    if passed == total:
        print("\n🎉 All tests PASSED!")
    else:
        print(f"\n⚠️  {total - passed} test(s) FAILED")
    
    print("="*60)



if __name__ == "__main__":
    run_tests()
