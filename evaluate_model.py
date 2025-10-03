# model_evaluation.py - Comprehensive model evaluation with metrics
import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score, accuracy_score
import os
import json

print("📊 Starting Comprehensive Model Evaluation...")

class EvaluationDataset:
    """Dataset for model evaluation"""
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        
        self.images = []
        self.labels = []
        self.image_paths = []
        
        # Material classes
        self.classes = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for idx, cls in enumerate(self.classes)}
        
        # Load all images
        for class_name in self.classes:
            class_dir = self.data_dir / class_name
            if class_dir.exists():
                image_files = list(class_dir.glob('*.[jp][pn]g'))
                for img_path in image_files:
                    self.images.append(img_path)
                    self.labels.append(self.class_to_idx[class_name])
                    self.image_paths.append(img_path)
        
        print(f"📁 Loaded {len(self.images)} images for evaluation")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        try:
            image = Image.open(self.images[idx]).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, self.labels[idx], str(self.image_paths[idx])
        except Exception as e:
            print(f"Error loading {self.images[idx]}: {e}")
            return torch.randn(3, 224, 224), self.labels[idx], "error"

def load_model_for_evaluation(model_path):
    """Load trained model for evaluation"""
    try:
        checkpoint = torch.load(model_path, map_location='cpu')
        print(f"✅ Loading model: {model_path}")
        
        model_name = checkpoint.get('model_name', 'efficientnet_b0')
        num_classes = checkpoint.get('num_classes', 6)
        class_names = checkpoint.get('class_names', ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash'])
        
        # Recreate model architecture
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
        
        print(f"🎯 Model: {model_name}, Classes: {num_classes}")
        return model, class_names, model_name
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None, None

def evaluate_model(model_path, data_path='data/processed', batch_size=32):
    """Comprehensive model evaluation"""
    print(f"\n🧪 Evaluating model: {os.path.basename(model_path)}")
    
    # Load model
    model, class_names, model_name = load_model_for_evaluation(model_path)
    if model is None:
        return None
    
    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    dataset = EvaluationDataset(data_path, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    # Evaluation
    all_predictions = []
    all_labels = []
    all_probabilities = []
    all_image_paths = []
    
    print("🔍 Running predictions...")
    with torch.no_grad():
        for batch_idx, (images, labels, paths) in enumerate(dataloader):
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_image_paths.extend(paths)
            
            if (batch_idx + 1) % 10 == 0:
                print(f"   Processed {batch_idx + 1} batches...")
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    print("📈 Calculating metrics...")
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(all_labels, all_predictions, average='weighted')
    recall = recall_score(all_labels, all_predictions, average='weighted')
    f1 = f1_score(all_labels, all_predictions, average='weighted')
    
    # Per-class metrics
    precision_per_class = precision_score(all_labels, all_predictions, average=None)
    recall_per_class = recall_score(all_labels, all_predictions, average=None)
    f1_per_class = f1_score(all_labels, all_predictions, average=None)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    # Create results dictionary
    results = {
        'model_name': model_name,
        'overall_metrics': {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        },
        'per_class_metrics': {
            'classes': class_names,
            'precision': precision_per_class.tolist(),
            'recall': recall_per_class.tolist(),
            'f1_score': f1_per_class.tolist()
        },
        'confusion_matrix': cm.tolist(),
        'predictions': all_predictions.tolist(),
        'labels': all_labels.tolist(),
        'image_paths': all_image_paths
    }
    
    return results

def plot_confusion_matrix(cm, class_names, model_name, save_path='results'):
    """Plot and save confusion matrix"""
    os.makedirs(save_path, exist_ok=True)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Number of Images'})
    
    plt.title(f'Confusion Matrix - {model_name}', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    
    # Save plot
    filename = f"{save_path}/confusion_matrix_{model_name}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"📊 Confusion matrix saved: {filename}")
    return filename

def plot_metrics_comparison(metrics_data, save_path='results'):
    """Plot comparison of different metrics"""
    os.makedirs(save_path, exist_ok=True)
    
    models = list(metrics_data.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    # Prepare data for plotting
    metric_values = {metric: [] for metric in metrics}
    for model_name, results in metrics_data.items():
        overall = results['overall_metrics']
        for metric in metrics:
            metric_values[metric].append(overall[metric])
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for idx, metric in enumerate(metrics):
        axes[idx].bar(models, metric_values[metric], color=colors[idx], alpha=0.7)
        axes[idx].set_title(f'{metric.title()} Comparison', fontweight='bold')
        axes[idx].set_ylabel(metric.title())
        axes[idx].set_ylim(0, 1)
        
        # Add value labels on bars
        for i, v in enumerate(metric_values[metric]):
            axes[idx].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        axes[idx].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Save plot
    filename = f"{save_path}/metrics_comparison.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"📈 Metrics comparison saved: {filename}")
    return filename

def generate_classification_report(results, save_path='results'):
    """Generate detailed classification report"""
    os.makedirs(save_path, exist_ok=True)
    
    # Create classification report
    report = classification_report(
        results['labels'], 
        results['predictions'],
        target_names=results['per_class_metrics']['classes'],
        output_dict=True
    )
    
    # Convert to DataFrame for better formatting
    report_df = pd.DataFrame(report).transpose()
    
    # Save as CSV
    csv_filename = f"{save_path}/classification_report_{results['model_name']}.csv"
    report_df.to_csv(csv_filename)
    
    # Save as JSON
    json_filename = f"{save_path}/detailed_metrics_{results['model_name']}.json"
    with open(json_filename, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"📋 Classification report saved: {csv_filename}")
    print(f"📄 Detailed metrics saved: {json_filename}")
    
    return report_df

def print_detailed_metrics(results):
    """Print formatted metrics to console"""
    print(f"\n{'='*60}")
    print(f"📊 EVALUATION RESULTS - {results['model_name'].upper()}")
    print(f"{'='*60}")
    
    # Overall metrics
    overall = results['overall_metrics']
    print(f"\n🎯 OVERALL METRICS:")
    print(f"   Accuracy:  {overall['accuracy']:.4f} ({overall['accuracy']*100:.2f}%)")
    print(f"   Precision: {overall['precision']:.4f} ({overall['precision']*100:.2f}%)")
    print(f"   Recall:    {overall['recall']:.4f} ({overall['recall']*100:.2f}%)")
    print(f"   F1-Score:  {overall['f1_score']:.4f} ({overall['f1_score']*100:.2f}%)")
    
    # Per-class metrics
    print(f"\n🏷️ PER-CLASS METRICS:")
    classes = results['per_class_metrics']['classes']
    precision = results['per_class_metrics']['precision']
    recall = results['per_class_metrics']['recall']
    f1 = results['per_class_metrics']['f1_score']
    
    print(f"{'Class':<12} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
    print("-" * 45)
    for i, class_name in enumerate(classes):
        print(f"{class_name:<12} {precision[i]:<10.4f} {recall[i]:<10.4f} {f1[i]:<10.4f}")
    
    # Confusion matrix summary
    cm = np.array(results['confusion_matrix'])
    print(f"\n📋 CONFUSION MATRIX SUMMARY:")
    print(f"   Total samples: {np.sum(cm)}")
    print(f"   Correct predictions: {np.trace(cm)}")
    print(f"   Misclassifications: {np.sum(cm) - np.trace(cm)}")

def analyze_misclassifications(results, top_n=10):
    """Analyze top misclassifications"""
    predictions = np.array(results['predictions'])
    labels = np.array(results['labels'])
    image_paths = results['image_paths']
    
    # Find misclassified samples
    misclassified_mask = predictions != labels
    misclassified_indices = np.where(misclassified_mask)[0]
    
    if len(misclassified_indices) == 0:
        print("🎉 No misclassifications found!")
        return
    
    print(f"\n🔍 ANALYZING MISCLASSIFICATIONS ({len(misclassified_indices)} found):")
    print(f"{'True':<12} {'Predicted':<12} {'Image Path':<30}")
    print("-" * 60)
    
    classes = results['per_class_metrics']['classes']
    
    for idx in misclassified_indices[:top_n]:
        true_class = classes[labels[idx]]
        pred_class = classes[predictions[idx]]
        image_path = os.path.basename(image_paths[idx])
        print(f"{true_class:<12} {pred_class:<12} {image_path:<30}")

def main():
    """Main evaluation function"""
    print("🚀 Starting Comprehensive Model Evaluation")
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    # Models to evaluate
    model_files = [
        'models/material_classifier_efficientnet_b0_fast.pth',
        'models/material_classifier_mobilenet_v3_small_fast.pth',
        'models/material_classifier_resnet18_fast.pth'
    ]
    
    # Filter existing models
    existing_models = [mf for mf in model_files if os.path.exists(mf)]
    
    if not existing_models:
        print("❌ No trained models found. Please train models first.")
        return
    
    all_results = {}
    
    # Evaluate each model
    for model_file in existing_models:
        try:
            results = evaluate_model(model_file)
            if results is not None:
                all_results[results['model_name']] = results
                
                # Generate plots and reports
                cm = np.array(results['confusion_matrix'])
                plot_confusion_matrix(cm, results['per_class_metrics']['classes'], 
                                   results['model_name'])
                generate_classification_report(results)
                print_detailed_metrics(results)
                analyze_misclassifications(results)
                
                print("\n" + "="*80 + "\n")
                
        except Exception as e:
            print(f"❌ Error evaluating {model_file}: {e}")
            continue
    
    # Generate comparison plots if multiple models were evaluated
    if len(all_results) > 1:
        plot_metrics_comparison(all_results)
        
        # Print final comparison
        print("\n🏆 FINAL MODEL COMPARISON:")
        print(f"{'Model':<25} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10}")
        print("-" * 65)
        for model_name, results in all_results.items():
            overall = results['overall_metrics']
            print(f"{model_name:<25} {overall['accuracy']:<10.4f} {overall['precision']:<10.4f} "
                  f"{overall['recall']:<10.4f} {overall['f1_score']:<10.4f}")
    
    print(f"\n🎉 Evaluation completed! Check 'results/' directory for detailed reports.")

if __name__ == "__main__":
    main()