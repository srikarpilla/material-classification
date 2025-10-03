# augment_data.py - Create more training data
import os
from PIL import Image, ImageEnhance, ImageFilter
from pathlib import Path
import random

def augment_image(image_path, output_dir, count=5):
    """Create augmented versions of an image"""
    original = Image.open(image_path)
    base_name = Path(image_path).stem
    
    augmentations = []
    
    # Original
    augmentations.append(original)
    
    # Brightness variations
    for factor in [0.7, 1.3]:
        enhancer = ImageEnhance.Brightness(original)
        augmentations.append(enhancer.enhance(factor))
    
    # Contrast variations
    for factor in [0.7, 1.3]:
        enhancer = ImageEnhance.Contrast(original)
        augmentations.append(enhancer.enhance(factor))
    
    # Rotation
    for angle in [-15, 15]:
        augmentations.append(original.rotate(angle))
    
    # Flip
    augmentations.append(original.transpose(Image.FLIP_LEFT_RIGHT))
    
    # Blur
    augmentations.append(original.filter(ImageFilter.GaussianBlur(1)))
    
    # Save augmented images
    for i, img in enumerate(augmentations[:count]):
        output_path = output_dir / f"{base_name}_aug_{i}.jpg"
        img.save(output_path)

def augment_dataset():
    """Augment the entire dataset"""
    data_path = Path('data/processed')
    augmented_path = Path('data/augmented')
    
    classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
    
    for class_name in classes:
        class_dir = data_path / class_name
        output_dir = augmented_path / class_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if class_dir.exists():
            images = list(class_dir.glob('*.jpg')) + list(class_dir.glob('*.jpeg')) + list(class_dir.glob('*.png'))
            print(f"🔧 Augmenting {class_name}: {len(images)} images")
            
            for img_path in images:
                augment_image(img_path, output_dir, count=3)
            
            # Count new total
            new_count = len(list(output_dir.glob('*.jpg')))
            print(f"✅ {class_name}: {len(images)} → {new_count} images")

if __name__ == "__main__":
    augment_dataset()
    print("🎯 Data augmentation completed! Use data/augmented for training")