"""
Train a binary classification model for defect detection using MobileNetV2.
This script runs on PC/laptop only, not on Raspberry Pi.

Training Strategy:
- Phase 1: Train with frozen MobileNetV2 base (transfer learning)
- Phase 2: Fine-tune last 30 layers of MobileNetV2 (domain adaptation)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.metrics import Precision, Recall, AUC
from sklearn.utils.class_weight import compute_class_weight


def load_dataset(dataset_path, img_size=(224, 224), batch_size=16, validation_split=0.2):
    """
    Load images from dataset/good/ and dataset/defective/ folders.
    Apply data augmentation and split into training and validation sets.
    
    Args:
        dataset_path: Path to dataset directory containing good/ and defective/ folders
        img_size: Target image size (height, width)
        batch_size: Number of images per batch
        validation_split: Fraction of data to use for validation
        
    Returns:
        train_generator: Training data generator
        val_generator: Validation data generator
    """
    print(f"Loading dataset from {dataset_path}...")
    
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=validation_split
    )
    
    # Only rescaling for validation (no augmentation)
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split
    )
    
    # Training generator
    train_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='training',
        shuffle=True
    )
    
    # Validation generator
    val_generator = val_datagen.flow_from_directory(
        dataset_path,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        subset='validation',
        shuffle=False
    )
    
    print(f"Found {train_generator.samples} training images")
    print(f"Found {val_generator.samples} validation images")
    
    return train_generator, val_generator



def build_model(img_size=(224, 224)):
    """
    Build MobileNetV2-based binary classification model.
    
    Architecture:
    - MobileNetV2 base (frozen, pretrained on ImageNet)
    - GlobalAveragePooling2D
    - Dropout(0.4)
    - Dense(64, relu)
    - Dense(1, sigmoid) for binary classification
    
    Args:
        img_size: Input image size (height, width)
        
    Returns:
        Compiled Keras model
    """
    print("Building model architecture...")
    
    # Load MobileNetV2 base with ImageNet weights, freeze all layers
    base_model = MobileNetV2(
        input_shape=(img_size[0], img_size[1], 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # Freeze base model
    
    # Build classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)
    x = Dense(64, activation='relu')(x)
    output = Dense(1, activation='sigmoid')(x)
    
    # Create model
    model = Model(inputs=base_model.input, outputs=output)
    
    # Compile model
    model.compile(
        optimizer=Adam(learning_rate=0.0003),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print("Model architecture built successfully")
    print(f"Total parameters: {model.count_params():,}")
    
    return model



def train_and_save(model, train_gen, val_gen, base_model, epochs_phase1=20, epochs_phase2=15, save_path='model/defect_model.h5'):
    """
    Train the model in two phases and save it to disk.
    
    Phase 1: Train with frozen MobileNetV2 base (transfer learning)
    Phase 2: Fine-tune last 30 layers of MobileNetV2 (domain adaptation)
    
    Args:
        model: Compiled Keras model
        train_gen: Training data generator
        val_gen: Validation data generator
        base_model: MobileNetV2 base model (for fine-tuning in phase 2)
        epochs_phase1: Number of training epochs for phase 1
        epochs_phase2: Number of training epochs for phase 2
        save_path: Path to save the trained model
        
    Returns:
        Training history from both phases
    """
    
    # Calculate class weights to handle imbalanced data
    print("\nCalculating class weights for imbalanced data...")
    class_labels = train_gen.classes
    unique_classes = np.unique(class_labels)
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=unique_classes,
        y=class_labels
    )
    class_weights = dict(zip(unique_classes, class_weights_array))
    print(f"Class weights: {class_weights}")
    
    # ========================================================================
    # PHASE 1: Train with frozen MobileNetV2 base
    # ========================================================================
    print("\n" + "="*70)
    print("PHASE 1: Training with frozen MobileNetV2 base (Transfer Learning)")
    print("="*70)
    print(f"Epochs: {epochs_phase1}")
    print(f"Learning rate: 0.0003")
    print(f"MobileNetV2 layers: FROZEN")
    print("="*70 + "\n")
    
    # Setup callbacks for phase 1
    early_stopping_p1 = EarlyStopping(
        monitor='val_loss',
        patience=8,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr_p1 = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=3,
        min_lr=0.00001,
        verbose=1
    )
    
    callbacks_p1 = [early_stopping_p1, reduce_lr_p1]
    
    # Train phase 1
    history_p1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs_phase1,
        class_weight=class_weights,
        callbacks=callbacks_p1,
        verbose=1
    )
    
    # Print phase 1 results
    final_train_acc_p1 = history_p1.history['accuracy'][-1]
    final_val_acc_p1 = history_p1.history['val_accuracy'][-1]
    print(f"\nPhase 1 Complete!")
    print(f"  Training accuracy: {final_train_acc_p1:.4f}")
    print(f"  Validation accuracy: {final_val_acc_p1:.4f}")
    
    # ========================================================================
    # PHASE 2: Fine-tune last 30 layers of MobileNetV2
    # ========================================================================
    print("\n" + "="*70)
    print("PHASE 2: Fine-tuning last 30 layers (Domain Adaptation)")
    print("="*70)
    print(f"Epochs: {epochs_phase2}")
    print(f"Learning rate: 0.00001 (10x lower to preserve pre-trained weights)")
    print(f"MobileNetV2 layers: Last 30 UNFROZEN, rest FROZEN")
    print("="*70 + "\n")
    
    # Unfreeze last 30 layers of MobileNetV2
    base_model.trainable = True
    frozen_count = 0
    unfrozen_count = 0
    
    for layer in base_model.layers[:-30]:
        layer.trainable = False
        frozen_count += 1
    
    for layer in base_model.layers[-30:]:
        layer.trainable = True
        unfrozen_count += 1
    
    print(f"MobileNetV2 layers frozen: {frozen_count}")
    print(f"MobileNetV2 layers unfrozen: {unfrozen_count}")
    print(f"Total trainable parameters: {model.count_params():,}\n")
    
    # Recompile with much lower learning rate and additional metrics
    model.compile(
        optimizer=Adam(learning_rate=0.00001),
        loss='binary_crossentropy',
        metrics=['accuracy', Precision(), Recall(), AUC()]
    )
    
    # Setup callbacks for phase 2
    early_stopping_p2 = EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr_p2 = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=3,
        min_lr=0.000001,
        verbose=1
    )
    
    callbacks_p2 = [early_stopping_p2, reduce_lr_p2]
    
    # Train phase 2
    history_p2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs_phase2,
        class_weight=class_weights,
        callbacks=callbacks_p2,
        verbose=1
    )
    
    # Print phase 2 results
    final_train_acc_p2 = history_p2.history['accuracy'][-1]
    final_val_acc_p2 = history_p2.history['val_accuracy'][-1]
    final_precision = history_p2.history['precision'][-1]
    final_recall = history_p2.history['recall'][-1]
    final_auc = history_p2.history['auc'][-1]
    
    print(f"\nPhase 2 Complete!")
    print(f"  Training accuracy: {final_train_acc_p2:.4f}")
    print(f"  Validation accuracy: {final_val_acc_p2:.4f}")
    print(f"  Precision: {final_precision:.4f}")
    print(f"  Recall: {final_recall:.4f}")
    print(f"  AUC: {final_auc:.4f}")
    
    # Print class indices mapping (CRITICAL for CLASS_FLIP configuration)
    print("\n" + "="*60)
    print("IMPORTANT: Class indices mapping")
    print("="*60)
    print(f"class_indices: {train_gen.class_indices}")
    
    # Determine recommended CLASS_FLIP value
    if 'defective' in train_gen.class_indices and 'good' in train_gen.class_indices:
        defective_idx = train_gen.class_indices['defective']
        good_idx = train_gen.class_indices['good']
        
        if defective_idx == 0 and good_idx == 1:
            print("\nRecommended CLASS_FLIP = False")
            print("  (because defective=0, good=1 → flip score with 1-x)")
        elif good_idx == 0 and defective_idx == 1:
            print("\nRecommended CLASS_FLIP = True")
            print("  (because good=0, defective=1 → use score as-is)")
        else:
            print("\nWarning: Unexpected class indices mapping!")
    
    print("\nUse this mapping to set CLASS_FLIP in inspect_part.py:")
    print("  If defective=0, good=1 → CLASS_FLIP = False")
    print("  If good=0, defective=1 → CLASS_FLIP = True")
    print("="*60 + "\n")
    
    # Print overall improvement
    print("="*70)
    print("TRAINING SUMMARY")
    print("="*70)
    print(f"Phase 1 validation accuracy: {final_val_acc_p1:.4f}")
    print(f"Phase 2 validation accuracy: {final_val_acc_p2:.4f}")
    improvement = (final_val_acc_p2 - final_val_acc_p1) * 100
    print(f"Improvement: {improvement:+.2f}%")
    print("="*70 + "\n")
    
    # Save model
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"Model saved to {save_path}")
    
    # Combine histories
    combined_history = {
        'phase1': history_p1.history,
        'phase2': history_p2.history
    }
    
    return combined_history


if __name__ == "__main__":
    # Configuration
    DATASET_PATH = 'dataset'
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 16
    EPOCHS_PHASE1 = 20  # Phase 1: frozen base
    EPOCHS_PHASE2 = 15  # Phase 2: fine-tuning
    SAVE_PATH = 'model/defect_model.h5'
    
    print("="*70)
    print("Defect Detection Model Training - Two-Phase Fine-Tuning")
    print("="*70)
    print(f"Phase 1: {EPOCHS_PHASE1} epochs (frozen MobileNetV2)")
    print(f"Phase 2: {EPOCHS_PHASE2} epochs (fine-tune last 30 layers)")
    print("="*70 + "\n")
    
    # Load dataset
    train_gen, val_gen = load_dataset(
        DATASET_PATH,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=0.2
    )
    
    # Build model
    model = build_model(img_size=IMG_SIZE)
    
    # Get base_model reference for fine-tuning
    base_model = model.layers[0]  # MobileNetV2 is the first layer
    
    # Train with two-phase fine-tuning and save
    history = train_and_save(
        model,
        train_gen,
        val_gen,
        base_model,
        epochs_phase1=EPOCHS_PHASE1,
        epochs_phase2=EPOCHS_PHASE2,
        save_path=SAVE_PATH
    )
    
    print("\n" + "="*70)
    print("Training complete! Model ready for conversion to TFLite.")
    print("="*70)
