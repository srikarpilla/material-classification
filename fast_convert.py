# fast_convert.py - Convert the best fast model to ONNX
import torch
import torch.nn as nn
import torchvision.models as models
import onnx
import onnxruntime as ort
import numpy as np
import time
import os

print("🔄 Converting Best Fast Model to ONNX...")

def load_fast_model():
    """Load the best fast model - prioritizing EfficientNet-B0"""
    model_files = [
        'material_classifier_efficientnet_b0_fast.pth',  # Best model first
        'material_classifier_fast_best.pth',
        'material_classifier_mobilenet_v3_small_fast.pth',
        'material_classifier_resnet18_fast.pth'
    ]
    
    for model_file in model_files:
        try:
            model_path = f'models/{model_file}'
            if not os.path.exists(model_path):
                print(f"⚠️  {model_file} not found, skipping...")
                continue
                
            checkpoint = torch.load(model_path, map_location='cpu')
            print(f"✅ Loading {model_file}")
            
            model_name = checkpoint.get('model_name', 'efficientnet_b0')
            num_classes = checkpoint.get('num_classes', 6)
            
            # Recreate model with proper weights parameter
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
            
            print(f"🎯 Loaded {model_name} successfully")
            return model, model_file, model_name
            
        except Exception as e:
            print(f"❌ Failed to load {model_file}: {e}")
            continue
    
    raise Exception("❌ No fast model could be loaded!")

def convert_fast_to_onnx():
    """Convert fast model to ONNX with proper error handling"""
    try:
        model, source_file, model_name = load_fast_model()
        
        # Create output directory if it doesn't exist
        os.makedirs('models', exist_ok=True)
        
        # Create dummy input (smaller for faster inference)
        dummy_input = torch.randn(1, 3, 224, 224)
        
        # Export to ONNX with updated parameters
        onnx_path = f'models/material_classifier_{model_name}_streamlit.onnx'
        
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=12,  # Updated opset version
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            },
            do_constant_folding=True,
            verbose=False
        )
        
        # Verify the model
        onnx_model = onnx.load(onnx_path)
        onnx.checker.check_model(onnx_model)
        print("✅ ONNX model verification passed")
        
        # Test inference speed
        session = ort.InferenceSession(onnx_path)
        input_name = session.get_inputs()[0].name
        
        # Speed test with proper timing
        times = []
        for i in range(15):  # More iterations for better average
            start = time.time()
            session.run(None, {input_name: dummy_input.detach().numpy()})
            end = time.time()
            times.append(end - start)
        
        # Skip first few runs for warmup
        avg_time = np.mean(times[5:]) * 1000  # Convert to ms
        
        print(f"✅ Fast ONNX model saved: {onnx_path}")
        print(f"📐 Input shape: 1x3x224x224")
        print(f"⚡ Average inference time: {avg_time:.2f}ms")
        print(f"📈 FPS: {1000/avg_time:.1f}")
        print(f"📁 Source: {source_file}")
        
        # Save model info for Streamlit
        save_model_info(onnx_path, model_name)
        
        return onnx_path
        
    except Exception as e:
        print(f"❌ Error in conversion: {e}")
        raise

def save_model_info(onnx_path, model_name):
    """Save model information for Streamlit deployment"""
    try:
        import json
        
        class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
        model_info = {
            'model_name': model_name,
            'model_path': onnx_path,
            'input_size': [224, 224],
            'mean': [0.485, 0.456, 0.406],
            'std': [0.229, 0.224, 0.225],
            'class_names': class_names,
            'version': '2.0',
            'framework': 'ONNX',
            'optimized_for': 'Streamlit'
        }
        
        info_path = 'models/model_info.json'
        with open(info_path, 'w') as f:
            json.dump(model_info, f, indent=2)
        
        # Also save class names separately
        class_names_path = 'models/class_names.json'
        with open(class_names_path, 'w') as f:
            json.dump(class_names, f)
        
        print(f"📋 Model info saved: {info_path}")
        print(f"🏷️ Class names saved: {class_names_path}")
        
    except Exception as e:
        print(f"⚠️  Could not save model info: {e}")

def main():
    """Main conversion function"""
    print("🚀 Starting Model Conversion for Streamlit Deployment...")
    print("📊 Based on your training results, using EfficientNet-B0 (85.63% accuracy)")
    
    try:
        onnx_path = convert_fast_to_onnx()
        
        print(f"\n🎉 Conversion completed successfully!")
        print(f"📁 ONNX model: {onnx_path}")
        print(f"📋 Model info: models/model_info.json")
        print(f"🏷️ Class names: models/class_names.json")
        
        print("\n📋 Next steps for Streamlit deployment:")
        print("1. Run: pip install streamlit onnxruntime pillow")
        print("2. Use the generated ONNX model in your Streamlit app")
        print("3. Load model using: ort.InferenceSession('models/material_classifier_efficientnet_b0_streamlit.onnx')")
        
    except Exception as e:
        print(f"❌ Conversion failed: {e}")
        print("💡 Make sure you have trained models in the 'models/' directory")

if __name__ == "__main__":
    main()