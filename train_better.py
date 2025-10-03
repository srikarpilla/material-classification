# fast_train.py - Optimized for speed and accuracy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import time
from tqdm import tqdm
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("⚡ STARTING OPTIMIZED FAST TRAINING...")

class FastMaterialDataset:
    def __init__(self, data_dir, transform=None, split='train'):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.split = split
        
        self.images = []
        self.labels = []
        
        # Material classes
        classes = sorted(['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash'])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        self.idx_to_class = {idx: cls for idx, cls in enumerate(classes)}
        
        # Fast loading
        for class_name in classes:
            class_dir = self.data_dir / class_name
            if class_dir.exists():
                image_files = list(class_dir.glob('*.[jp][pn]g'))  # Faster glob
                
                # Simple split (80% train, 20% val)
                split_idx = int(len(image_files) * 0.8)
                if split == 'train':
                    files = image_files[:split_idx]
                else:
                    files = image_files[split_idx:]
                
                self.images.extend(files)
                self.labels.extend([self.class_to_idx[class_name]] * len(files))
        
        print(f"📊 {split.upper()}: {len(self.images)} images")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        from PIL import Image
        try:
            image = Image.open(self.images[idx]).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, self.labels[idx]
        except:
            # Return placeholder if image is corrupted
            return torch.randn(3, 224, 224), self.labels[idx]

class FastMaterialClassifier:
    def __init__(self, num_classes=6, model_name='efficientnet_b0'):
        self.num_classes = num_classes
        self.model_name = model_name
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {self.device}")
        
        self.model = self._build_fast_model()
        # Focal loss for better handling of class imbalance
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
    def _build_fast_model(self):
        """Build optimized model for speed and accuracy"""
        if self.model_name == 'efficientnet_b0':
            # Fast and accurate
            model = models.efficientnet_b0(pretrained=True)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
        elif self.model_name == 'mobilenet_v3_small':
            # Very fast
            model = models.mobilenet_v3_small(pretrained=True)
            model.classifier[3] = nn.Linear(model.classifier[3].in_features, self.num_classes)
        elif self.model_name == 'resnet18':
            # Good balance
            model = models.resnet18(pretrained=True)
            model.fc = nn.Linear(model.fc.in_features, self.num_classes)
        else:
            # Default to efficientnet_b0
            model = models.efficientnet_b0(pretrained=True)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, self.num_classes)
        
        return model.to(self.device)
    
    def get_optimized_transforms(self):
        """Optimized transforms for speed and accuracy"""
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),  # Smaller for faster processing
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        return train_transform, val_transform
    
    def train(self, data_path='data/processed', epochs=15, batch_size=32):
        """Fast training with OneCycleLR for quick convergence"""
        train_transform, val_transform = self.get_optimized_transforms()
        
        # Create datasets
        train_dataset = FastMaterialDataset(data_path, transform=train_transform, split='train')
        val_dataset = FastMaterialDataset(data_path, transform=val_transform, split='val')
        
        if len(train_dataset) == 0:
            raise ValueError("❌ No training data found!")
        
        # Larger batch size for faster training
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        print(f"🎯 Training on {len(train_dataset)} samples, validating on {len(val_dataset)} samples")
        
        # Optimized optimizer - higher initial LR for faster convergence
        optimizer = optim.AdamW(self.model.parameters(), lr=0.01, weight_decay=0.01)
        
        # OneCycleLR for fast training
        steps_per_epoch = len(train_loader)
        scheduler = OneCycleLR(
            optimizer, 
            max_lr=0.01,  # High learning rate
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.3  # 30% of training for warmup
        )
        
        # Training history
        train_losses, val_losses = [], []
        train_accuracies, val_accuracies = [], []
        
        best_val_accuracy = 0.0
        
        print(f"🏁 Starting FAST training for {epochs} epochs...")
        print(f"📦 Batch size: {batch_size}, Steps per epoch: {steps_per_epoch}")
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # Training phase
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
            for batch_idx, (images, labels) in enumerate(train_pbar):
                images, labels = images.to(self.device, non_blocking=True), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()  # Step after each batch for OneCycleLR
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                current_lr = scheduler.get_last_lr()[0]
                train_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100.*correct/total:.2f}%',
                    'LR': f'{current_lr:.6f}'
                })
            
            train_loss = running_loss / len(train_loader)
            train_accuracy = 100. * correct / total
            
            # Fast validation
            val_loss, val_accuracy = self.fast_validate(val_loader)
            
            # Store history
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_accuracies.append(train_accuracy)
            val_accuracies.append(val_accuracy)
            
            epoch_time = time.time() - start_time
            
            print(f'\n📊 Epoch {epoch+1}/{epochs} ({epoch_time:.1f}s):')
            print(f'   Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%')
            print(f'   Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.2f}%')
            
            # Save best model
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                self.save_model('models/material_classifier_fast_best.pth')
                print(f'   💾 New best model saved! (Accuracy: {val_accuracy:.2f}%)')
            
            # Early stopping if accuracy is good enough
            if val_accuracy > 85.0 and epoch > 5:  # Stop early if we reach good accuracy
                print(f'   ✅ Reached target accuracy early at epoch {epoch+1}')
                break
            
            print('-' * 50)
        
        # Plot training history
        self.plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies)
        
        print(f"🎉 Fast training completed! Best validation accuracy: {best_val_accuracy:.2f}%")
        return best_val_accuracy
    
    def fast_validate(self, val_loader):
        """Fast validation"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_loss = running_loss / len(val_loader)
        val_accuracy = 100. * correct / total
        
        return val_loss, val_accuracy
    
    def plot_training_history(self, train_losses, val_losses, train_accuracies, val_accuracies):
        """Plot training history"""
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Train Loss', linewidth=2, marker='o', markersize=4)
        plt.plot(val_losses, label='Val Loss', linewidth=2, marker='s', markersize=4)
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot(train_accuracies, label='Train Accuracy', linewidth=2, marker='o', markersize=4)
        plt.plot(val_accuracies, label='Val Accuracy', linewidth=2, marker='s', markersize=4)
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/fast_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath):
        """Save the trained model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_name': self.model_name,
            'num_classes': self.num_classes,
            'class_names': ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
        }, filepath)

def main():
    """Main training function"""
    # Create directories
    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Train with fast models
    fast_models = ['efficientnet_b0', 'mobilenet_v3_small', 'resnet18']
    
    results = {}
    for model_name in fast_models:
        print(f"\n{'='*60}")
        print(f"🏗️  Training with {model_name.upper()} (FAST)")
        print(f"{'='*60}")
        
        try:
            classifier = FastMaterialClassifier(num_classes=6, model_name=model_name)
            accuracy = classifier.train(epochs=15, batch_size=32)  # Fast training
            
            results[model_name] = accuracy
            
            # Save final model
            classifier.save_model(f'models/material_classifier_{model_name}_fast.pth')
            
        except Exception as e:
            print(f"❌ Training failed for {model_name}: {e}")
            continue
    
    # Print results summary
    print(f"\n🏆 FAST TRAINING RESULTS:")
    for model_name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"   {model_name:20s}: {acc:.2f}%")
    
    # Use the best model for conversion
    best_model = max(results, key=results.get) if results else 'efficientnet_b0'
    print(f"\n🎯 Best model: {best_model}")

if __name__ == "__main__":
    main()