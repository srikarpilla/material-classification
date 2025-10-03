# test_speed.py - Test model speed and accuracy (standalone version)
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from pathlib import Path
from PIL import Image
import numpy as np
import time
import os

print("🧪 Testing Model Speed and Accuracy...")

class SimpleMaterialDataset:
    """Simplified dataset for testing without dependencies"""
    def __init__(self, data_dir, transform=None, split='val'):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.split = split
        
        self.images = []
        self.labels = []
        
        # Material classes
        classes = sorted(['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash'])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(classes)}
        
        # Load validation images only (for speed)
        for class_name in classes:
            class_dir = self.data_dir / class_name
            if class_dir.exists():
                image_files = list(class_dir.glob('*.[jp][pn]g'))
                
                # Take only 20 images per class for quick testing
                test_files = image_files[:20]
                self.images.extend(test_files)
                self.labels.extend([self.class_to_idx[class_name]] * len(test_files))
        
        print(f"📊 Test dataset: {len(self.images)} images")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        try:
            image = Image.open(self.images[idx]).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, self.labels[idx]
        except:
            return torch.randn(3, 224, 224), self.labels[idx]

def load_model_for_testing(model_path):
    """Load model for testing without dependencies"""
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        print(f"✅ Loading {model_path}")
        
        model_name = checkpoint.get('model_name', 'efficientnet_b0')
        num_classes = checkpoint.get('num_classes', 6)
        
        # Recreate model
        if 'efficientnet_b0' in model_name:
            model = models.efficientnet_b0(weights=None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        elif 'mobilenet_v3_small' in model_name:
            model = models.mobilenet_v3_small(weights=None)
            model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        elif 'resnet18' in model_name:
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        else:
            model = models.efficientnet_b0(weights=None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        print(f"🎯 Loaded {model_name} for testing")
        return model, model_name
        
    except Exception as e:
        print(f"❌ Failed to load {model_path}: {e}")
        return None, None

def test_pytorch_model_speed(model_path, data_path='data/processed'):
    """Test PyTorch model speed and accuracy"""
    print(f"\n🧪 Testing PyTorch model: {model_path}")
    
    model, model_name = load_model_for_testing(model_path)
    if model is None:
        return None, None
    
    # Data transforms
    val_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load test data
    test_dataset = SimpleMaterialDataset(data_path, transform=val_transform, split='val')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    
    # Speed test
    print("⏱️  Testing inference speed...")
    times = []
    
    with torch.no_grad():
        for i, (images, labels) in enumerate(test_loader):
            if i >= 30:  # Test on 30 samples
                break
            
            start_time = time.time()
            outputs = model(images)
            inference_time = (time.time() - start_time) * 1000  # Convert to ms
            times.append(inference_time)
    
    if times:
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        print(f"📊 Speed Results:")
        print(f"   Average inference time: {avg_time:.2f}ms")
        print(f"   Standard deviation: {std_time:.2f}ms")
        print(f"   FPS: {1000/avg_time:.1f}")
        print(f"   Tested on {len(times)} samples")
    else:
        avg_time = 0
        print("❌ No timing data collected")
    
    # Accuracy test
    print("\n🎯 Testing accuracy...")
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = np.mean(np.array(all_predictions) == np.array(all_labels))
    
    print(f"📊 Accuracy Results:")
    print(f"   Overall accuracy: {accuracy:.1%}")
    print(f"   Tested on {len(all_predictions)} samples")
    
    return avg_time, accuracy

def test_onnx_model_speed(onnx_path, data_path='data/processed'):
    """Test ONNX model speed and accuracy"""
    print(f"\n🧪 Testing ONNX model: {onnx_path}")
    
    try:
        import onnxruntime as ort
        
        # Create inference session
        session = ort.InferenceSession(onnx_path)
        input_name = session.get_inputs()[0].name
        
        # Data transforms
        val_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Load test data
        test_dataset = SimpleMaterialDataset(data_path, transform=val_transform, split='val')
        
        # Speed test
        print("⏱️  Testing ONNX inference speed...")
        times = []
        all_predictions = []
        all_labels = []
        
        for i in range(min(30, len(test_dataset))):  # Test on 30 samples
            image, label = test_dataset[i]
            
            # Convert to numpy array for ONNX
            image_np = image.unsqueeze(0).numpy()
            
            start_time = time.time()
            outputs = session.run(None, {input_name: image_np})
            inference_time = (time.time() - start_time) * 1000
            times.append(inference_time)
            
            # Get prediction
            prediction = np.argmax(outputs[0])
            all_predictions.append(prediction)
            all_labels.append(label)
        
        if times:
            avg_time = np.mean(times)
            std_time = np.std(times)
            
            print(f"📊 ONNX Speed Results:")
            print(f"   Average inference time: {avg_time:.2f}ms")
            print(f"   Standard deviation: {std_time:.2f}ms")
            print(f"   FPS: {1000/avg_time:.1f}")
            print(f"   Tested on {len(times)} samples")
        else:
            avg_time = 0
            print("❌ No ONNX timing data collected")
        
        # Accuracy
        accuracy = np.mean(np.array(all_predictions) == np.array(all_labels))
        print(f"📊 ONNX Accuracy: {accuracy:.1%}")
        
        return avg_time, accuracy
        
    except Exception as e:
        print(f"❌ ONNX testing failed: {e}")
        return None, None

def main():
    """Main testing function"""
    print("🚀 Starting Comprehensive Model Testing...")
    
    # Test PyTorch models
    pytorch_models = [
        'models/material_classifier_efficientnet_b0_fast.pth',
        'models/material_classifier_mobilenet_v3_small_fast.pth',
        'models/material_classifier_resnet18_fast.pth',
        'models/material_classifier_fast_best.pth'
    ]
    
    # Test ONNX models
    onnx_models = [
        'models/material_classifier_efficientnet_b0_streamlit.onnx',
        'models/material_classifier_fast.onnx'
    ]
    
    results = {}
    
    # Test PyTorch models
    for model_file in pytorch_models:
        if os.path.exists(model_file):
            speed, accuracy = test_pytorch_model_speed(model_file)
            if speed is not None:
                results[model_file] = {'speed': speed, 'accuracy': accuracy, 'type': 'pytorch'}
            print("-" * 50)
        else:
            print(f"⚠️  {model_file} not found")
    
    # Test ONNX models
    for model_file in onnx_models:
        if os.path.exists(model_file):
            speed, accuracy = test_onnx_model_speed(model_file)
            if speed is not None:
                results[model_file] = {'speed': speed, 'accuracy': accuracy, 'type': 'onnx'}
            print("-" * 50)
        else:
            print(f"⚠️  {model_file} not found")
    
    # Print comparison
    if results:
        print("\n" + "="*80)
        print("🏆 MODEL COMPARISON SUMMARY")
        print("="*80)
        print(f"{'Model':<50} {'Type':<10} {'Speed (ms)':<12} {'Accuracy':<12} {'Score':<10}")
        print("-"*80)
        
        for model, metrics in sorted(results.items(), 
                                   key=lambda x: x[1]['accuracy'] / x[1]['speed'] if x[1]['speed'] > 0 else 0, 
                                   reverse=True):
            score = metrics['accuracy'] / metrics['speed'] * 1000 if metrics['speed'] > 0 else 0
            model_name = os.path.basename(model)
            print(f"{model_name:<50} {metrics['type']:<10} {metrics['speed']:<12.2f} "
                  f"{metrics['accuracy']:<12.1%} {score:<10.2f}")
        
        # Find best model
        best_model = max(results.items(), 
                        key=lambda x: x[1]['accuracy'] / x[1]['speed'] if x[1]['speed'] > 0 else 0)
        
        print(f"\n🎯 BEST MODEL: {os.path.basename(best_model[0])}")
        print(f"   Accuracy: {best_model[1]['accuracy']:.1%}")
        print(f"   Speed: {best_model[1]['speed']:.2f}ms")
        print(f"   Type: {best_model[1]['type']}")
        
    else:
        print("❌ No models were successfully tested")
    
    print(f"\n💡 Recommendation: Use the best model for Streamlit deployment")

if __name__ == "__main__":
    main()