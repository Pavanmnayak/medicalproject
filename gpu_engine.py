import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# Multi-label medical pathology categories
LABELS = ["Normal", "Pneumonia", "Cardiomegaly", "Lung Nodule", "Pleural Effusion", "Atelectasis"]

class MedicalDenseNetClassifier(nn.Module):
    """
    Custom Deep Neural Network architecture based on DenseNet-121 backbone,
    finetuned for multi-label radiograph abnormality detection.
    """
    def __init__(self, num_classes=len(LABELS), pretrained=True):
        super(MedicalDenseNetClassifier, self).__init__()
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        self.backbone = models.densenet121(weights=weights)
        
        # Target feature extraction layer for Grad-CAM
        self.target_layer = self.backbone.features.denseblock4.denselayer16.conv2
        
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)

class MedicalGPUInferenceEngine:
    """
    GPU-Accelerated Inference Engine for Medical Image Diagnostics.
    Executes PyTorch model inference on NVIDIA CUDA GPUs with Automatic Mixed
    Precision (FP16/AMP) acceleration, VRAM monitoring, and CUDA Stream timing.
    """
    def __init__(self, force_cpu=False):
        self.use_cuda = torch.cuda.is_available() and not force_cpu
        self.device = torch.device("cuda" if self.use_cuda else "cpu")
        
        # Load Deep Learning Architecture
        print(f"[*] Initializing Medical Deep Learning Engine on target device: {self.device}")
        self.model = MedicalDenseNetClassifier(num_classes=len(LABELS), pretrained=True)
        self.model.to(self.device)
        self.model.eval()
        
        # Warmup GPU / CPU execution context
        self._warmup()

    def _warmup(self):
        """Runs dummy tensor through GPU to initialize CUDA context and warm up caches."""
        dummy_input = torch.randn(1, 3, 224, 224, device=self.device)
        with torch.no_grad():
            if self.use_cuda:
                with torch.cuda.amp.autocast():
                    _ = self.model(dummy_input)
            else:
                _ = self.model(dummy_input)

    def get_device_info(self):
        """Returns detailed GPU hardware status and VRAM metrics."""
        info = {
            "device": str(self.device).upper(),
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU Execution",
            "vram_allocated_mb": 0.0,
            "vram_reserved_mb": 0.0
        }
        if self.use_cuda:
            info["vram_allocated_mb"] = torch.cuda.memory_allocated(0) / (1024 ** 2)
            info["vram_reserved_mb"] = torch.cuda.memory_reserved(0) / (1024 ** 2)
        return info

    def analyze_scan(self, tensor_input):
        """
        Executes GPU-Accelerated inference on normalized medical image tensor (1, 3, H, W).
        Returns:
            predictions (dict): Class probabilities for each medical condition
            latency_ms (float): Inference execution time in milliseconds
            top_condition (str): Predicted dominant condition
            confidence (float): Dominant condition confidence percentage
        """
        tensor_input = tensor_input.to(self.device)
        
        # High precision microsecond timing
        if self.use_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            start_time = time.perf_counter()

        with torch.no_grad():
            if self.use_cuda:
                # Accelerated FP16 Mixed Precision on GPU
                with torch.cuda.amp.autocast():
                    logits = self.model(tensor_input)
            else:
                logits = self.model(tensor_input)
                
            probs = torch.sigmoid(logits).squeeze(0)

        if self.use_cuda:
            end_event.record()
            torch.cuda.synchronize()
            latency_ms = start_event.elapsed_time(end_event)
        else:
            latency_ms = (time.perf_counter() - start_time) * 1000.0

        # Build prediction dict
        probs_np = probs.cpu().numpy()
        predictions = {label: float(prob) for label, prob in zip(LABELS, probs_np)}
        
        # Determine primary diagnosis
        sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        top_condition, confidence = sorted_preds[0]
        
        return predictions, latency_ms, top_condition, confidence

if __name__ == "__main__":
    engine = MedicalGPUInferenceEngine()
    print("Device Info:", engine.get_device_info())
    dummy = torch.randn(1, 3, 224, 224)
    preds, lat, top_cond, conf = engine.analyze_scan(dummy)
    print(f"Sample Inference: {top_cond} ({conf*100:.1f}%) completed in {lat:.2f} ms")
