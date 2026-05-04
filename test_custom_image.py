"""
Interactive script to test custom images with the defect detection model.
"""

import os
import sys
from inspect_part import inspect_part


def test_custom_image(image_path):
    """
    Test a custom image and display detailed results.
    
    Args:
        image_path: Path to the image file
    """
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"❌ Error: File not found: {image_path}")
        return
    
    print("="*70)
    print("Testing Custom Image")
    print("="*70)
    print(f"Image: {image_path}")
    print()
    
    # Run classification
    result = inspect_part(image_path)
    
    # Display results
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    
    status = result.get('status')
    confidence = result.get('confidence', 0)
    
    if status == "ERROR":
        print(f"❌ Classification failed")
        print(f"Error: {result.get('error', 'Unknown error')}")
    else:
        # Visual indicator
        if status == "GOOD":
            indicator = "✓"
            color_msg = "PASS"
        else:
            indicator = "✗"
            color_msg = "REJECT"
        
        print(f"\n{indicator} Status: {status} ({color_msg})")
        print(f"   Confidence: {confidence:.2%}")
        print(f"   Timestamp: {result.get('timestamp', 'N/A')}")
        
        # Interpretation
        print(f"\n📊 Interpretation:")
        if status == "DEFECTIVE":
            print(f"   The model detected defects with {confidence:.1%} confidence.")
            print(f"   This part should be REJECTED from the production line.")
        else:
            print(f"   The model classified this as good with {(1-confidence):.1%} confidence.")
            print(f"   This part can PASS quality inspection.")
        
        # Confidence level assessment
        print(f"\n🎯 Confidence Assessment:")
        if confidence >= 0.90:
            print(f"   Very High - Model is very confident in this classification")
        elif confidence >= 0.70:
            print(f"   High - Model is confident in this classification")
        elif confidence >= 0.50:
            print(f"   Medium - Model has moderate confidence")
        else:
            print(f"   Low - Model is uncertain, manual inspection recommended")
    
    print("="*70)


def interactive_mode():
    """
    Interactive mode - keep asking for images to test.
    """
    print("="*70)
    print("Defect Detection - Custom Image Testing")
    print("="*70)
    print("Enter image paths to test (or 'quit' to exit)")
    print()
    
    while True:
        try:
            image_path = input("\nImage path (or 'quit'): ").strip()
            
            if image_path.lower() in ['quit', 'exit', 'q']:
                print("\nExiting...")
                break
            
            if not image_path:
                continue
            
            # Remove quotes if user copied path with quotes
            image_path = image_path.strip('"').strip("'")
            
            test_custom_image(image_path)
            
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Command line mode - test specific image
        image_path = sys.argv[1]
        test_custom_image(image_path)
    else:
        # Interactive mode
        interactive_mode()
