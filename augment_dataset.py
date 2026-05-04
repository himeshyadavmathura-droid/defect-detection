"""
Dataset augmentation script to increase training data.
Aggressively augments defective images and lightly augments good images.
"""

import os
import cv2
import numpy as np
from pathlib import Path


def add_gaussian_noise(image, mean=0, std=25):
    """Add gaussian noise to image."""
    noise = np.random.normal(mean, std, image.shape).astype(np.uint8)
    noisy_image = cv2.add(image, noise)
    return noisy_image


def adjust_brightness(image, factor):
    """Adjust image brightness by factor (e.g., 1.3 for +30%, 0.7 for -30%)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv = hsv.astype(np.float32)
    hsv[:, :, 2] = hsv[:, :, 2] * factor
    hsv[:, :, 2] = np.clip(hsv[:, :, 2], 0, 255)
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def zoom_center(image, zoom_factor=1.2):
    """Zoom into center of image."""
    h, w = image.shape[:2]
    new_h, new_w = int(h / zoom_factor), int(w / zoom_factor)
    
    # Calculate crop coordinates
    top = (h - new_h) // 2
    left = (w - new_w) // 2
    
    # Crop center
    cropped = image[top:top+new_h, left:left+new_w]
    
    # Resize back to original size
    zoomed = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
    return zoomed


def augment_defective_image(image, base_name, output_dir):
    """
    Apply 9 augmentations to a defective image.
    Returns list of saved file paths.
    """
    augmented_files = []
    
    # 1. Horizontal flip
    aug_img = cv2.flip(image, 1)
    filename = f"aug_hflip_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 2. Vertical flip
    aug_img = cv2.flip(image, 0)
    filename = f"aug_vflip_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 3. Rotation 90 degrees
    aug_img = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    filename = f"aug_rot90_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 4. Rotation 180 degrees
    aug_img = cv2.rotate(image, cv2.ROTATE_180)
    filename = f"aug_rot180_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 5. Rotation 270 degrees
    aug_img = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    filename = f"aug_rot270_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 6. Brightness increase (+30%)
    aug_img = adjust_brightness(image, 1.3)
    filename = f"aug_bright_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 7. Brightness decrease (-30%)
    aug_img = adjust_brightness(image, 0.7)
    filename = f"aug_dark_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 8. Add gaussian noise
    aug_img = add_gaussian_noise(image)
    filename = f"aug_noise_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 9. Zoom in (1.2x center crop)
    aug_img = zoom_center(image, 1.2)
    filename = f"aug_zoom_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    return augmented_files


def augment_good_image(image, base_name, output_dir):
    """
    Apply 7 augmentations to a good image.
    Returns list of saved file paths.
    """
    augmented_files = []
    
    # 1. Horizontal flip
    aug_img = cv2.flip(image, 1)
    filename = f"aug_hflip_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 2. Vertical flip
    aug_img = cv2.flip(image, 0)
    filename = f"aug_vflip_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 3. Rotation 90 degrees
    aug_img = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    filename = f"aug_rot90_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 4. Rotation 180 degrees
    aug_img = cv2.rotate(image, cv2.ROTATE_180)
    filename = f"aug_rot180_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 5. Rotation 270 degrees
    aug_img = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    filename = f"aug_rot270_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 6. Brightness increase (+10%)
    aug_img = adjust_brightness(image, 1.1)
    filename = f"aug_bright_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    # 7. Brightness decrease (-12%)
    aug_img = adjust_brightness(image, 0.88)
    filename = f"aug_dark_{base_name}"
    filepath = os.path.join(output_dir, filename)
    cv2.imwrite(filepath, aug_img)
    augmented_files.append(filepath)
    
    return augmented_files


def count_images(directory):
    """Count number of image files in directory."""
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp'}
    count = 0
    for file in os.listdir(directory):
        if Path(file).suffix.lower() in image_extensions:
            count += 1
    return count


def augment_dataset(good_dir='dataset/good', defective_dir='dataset/defective'):
    """
    Main function to augment the entire dataset.
    """
    print("="*60)
    print("Dataset Augmentation")
    print("="*60)
    
    # Count original images
    print("\nOriginal dataset:")
    good_count_before = count_images(good_dir)
    defective_count_before = count_images(defective_dir)
    print(f"  GOOD images: {good_count_before}")
    print(f"  DEFECTIVE images: {defective_count_before}")
    print(f"  Total: {good_count_before + defective_count_before}")
    
    # Augment DEFECTIVE images
    print("\n" + "-"*60)
    print("Augmenting DEFECTIVE images (9 augmentations per image)...")
    print("-"*60)
    
    defective_files = [f for f in os.listdir(defective_dir) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
                       and not f.startswith('aug_')]
    
    defective_augmented_count = 0
    for i, filename in enumerate(defective_files, 1):
        filepath = os.path.join(defective_dir, filename)
        image = cv2.imread(filepath)
        
        if image is None:
            print(f"Warning: Could not read {filename}, skipping...")
            continue
        
        # Apply augmentations
        augmented = augment_defective_image(image, filename, defective_dir)
        defective_augmented_count += len(augmented)
        
        if i % 10 == 0:
            print(f"  Processed {i}/{len(defective_files)} defective images...")
    
    print(f"✓ Created {defective_augmented_count} augmented defective images")
    
    # Augment GOOD images
    print("\n" + "-"*60)
    print("Augmenting GOOD images (7 augmentations per image)...")
    print("-"*60)
    
    good_files = [f for f in os.listdir(good_dir) 
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
                  and not f.startswith('aug_')]
    
    good_augmented_count = 0
    for i, filename in enumerate(good_files, 1):
        filepath = os.path.join(good_dir, filename)
        image = cv2.imread(filepath)
        
        if image is None:
            print(f"Warning: Could not read {filename}, skipping...")
            continue
        
        # Apply augmentations
        augmented = augment_good_image(image, filename, good_dir)
        good_augmented_count += len(augmented)
        
        if i % 50 == 0:
            print(f"  Processed {i}/{len(good_files)} good images...")
    
    print(f"✓ Created {good_augmented_count} augmented good images")
    
    # Count final images
    print("\n" + "="*60)
    print("Augmentation Complete!")
    print("="*60)
    
    good_count_after = count_images(good_dir)
    defective_count_after = count_images(defective_dir)
    
    print("\nFinal dataset:")
    print(f"  GOOD images: {good_count_after} (was {good_count_before}, +{good_count_after - good_count_before})")
    print(f"  DEFECTIVE images: {defective_count_after} (was {defective_count_before}, +{defective_count_after - defective_count_before})")
    print(f"  Total: {good_count_after + defective_count_after}")
    
    print("\nDataset is now ready for training!")
    print("Run: python train_model.py")


if __name__ == "__main__":
    augment_dataset()
