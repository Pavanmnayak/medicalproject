import cv2
import numpy as np
import torch
import torch.nn.functional as F

class GradCAMVisualizer:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM) for Explainable AI (XAI)
    in medical diagnostic radiographs. Visualizes anatomical region responsible for predictions.
    """
    def __init__(self, engine):
        self.engine = engine
        self.model = engine.model
        self.target_layer = engine.model.target_layer
        self.gradients = None
        self.activations = None
        
        # Register PyTorch forward/backward hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_heatmap(self, tensor_input, target_class_idx=None, colormap=cv2.COLORMAP_JET):
        """
        Generates Grad-CAM activation heatmap for specified class index.
        Returns:
            heatmap_normalized (np.ndarray): 2D heatmap (0 to 1)
            overlay (np.ndarray): BGR image overlay with heatmap blended on original
        """
        self.model.zero_grad()
        tensor_input = tensor_input.to(self.engine.device)
        tensor_input.requires_grad = True

        # Forward pass
        logits = self.model(tensor_input)
        
        if target_class_idx is None:
            target_class_idx = torch.argmax(logits, dim=1).item()

        # Backward pass on target score
        target_score = logits[0, target_class_idx]
        target_score.backward()

        # Global Average Pooling on gradients
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])

        # Weight activation maps by pooled gradients
        activations = self.activations[0]
        for i in range(activations.size(0)):
            activations[i] *= pooled_gradients[i]

        # Generate 2D Heatmap
        heatmap = torch.mean(activations, dim=0).cpu().numpy()
        heatmap = np.maximum(heatmap, 0)  # ReLU
        
        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)
        else:
            heatmap = np.zeros_like(heatmap)

        return heatmap

    def overlay_heatmap(self, heatmap, original_rgb, alpha=0.4, colormap=cv2.COLORMAP_JET):
        """
        Blends heatmap onto original RGB image (accepts PIL Image or np.ndarray).
        """
        original_np = np.array(original_rgb)
        h, w = original_np.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        
        # Apply OpenCV colormap
        colored_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
        colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
        
        overlay = cv2.addWeighted(original_np, 1 - alpha, colored_heatmap, alpha, 0)
        return overlay, colored_heatmap

if __name__ == "__main__":
    from gpu_engine import MedicalGPUInferenceEngine
    engine = MedicalGPUInferenceEngine()
    gradcam = GradCAMVisualizer(engine)
    dummy_input = torch.randn(1, 3, 224, 224)
    heatmap = gradcam.generate_heatmap(dummy_input)
    print(f"[+] Grad-CAM Heatmap generated with shape: {heatmap.shape}")
