import os
import time
import numpy as np
from PIL import Image
import cv2
import gradio as gr
import torch

from gpu_engine import MedicalGPUInferenceEngine, LABELS
from image_processor import MedicalImageProcessor
from gradcam import GradCAMVisualizer
from data_generator import generate_all_samples

# Initialize Core Services
print("[*] Launching Medical GPU Analysis System Core Engines...")
engine = MedicalGPUInferenceEngine()
processor = MedicalImageProcessor()
gradcam = GradCAMVisualizer(engine)

# Ensure sample data exists
sample_dir = "sample_data"
if not os.path.exists(sample_dir) or len(os.listdir(sample_dir)) == 0:
    generate_all_samples(sample_dir)

def get_hardware_status_md():
    """Generates markdown overview of GPU hardware telemetry."""
    info = engine.get_device_info()
    if info["cuda_available"]:
        status_str = f"""
        ### ⚡ GPU Acceleration: ACTIVE (NVIDIA CUDA)
        - **Device**: `{info['device_name']}`
        - **Precision**: `FP16 Automatic Mixed Precision (AMP)`
        - **VRAM Memory**: `{info['vram_allocated_mb']:.2f} MB Allocated` / `{info['vram_reserved_mb']:.2f} MB Reserved`
        """
    else:
        status_str = f"""
        ### 🖥️ Execution Mode: CPU
        - **Hardware**: `{info['device_name']}`
        - **CUDA Status**: Not Available (Running PyTorch CPU Optimizations)
        """
    return status_str

def analyze_medical_image(image_input, colormap_choice):
    """
    Main pipeline for Web Interface inference.
    Processes uploaded scan or sample, runs GPU model, generates Grad-CAM heatmap,
    and returns metrics + visual overlays.
    """
    if image_input is None:
        return "Please provide a valid X-Ray or DICOM image.", None, None, None, None, ""

    # Load image and metadata
    rgb_img, raw_np, metadata = processor.load_image(image_input)
    
    # CLAHE contrast enhancement
    enhanced_np = processor.enhance_contrast(raw_np)
    enhanced_pil = Image.fromarray(enhanced_np).convert("RGB")
    
    # Preprocess tensor
    tensor_input = processor.preprocess_for_model(rgb_img)
    
    # GPU Inference
    predictions, latency_ms, top_cond, confidence = engine.analyze_scan(tensor_input)
    
    # Grad-CAM Heatmap
    colormap_dict = {
        "JET (Classic)": cv2.COLORMAP_JET,
        "TURBO (High Contrast)": cv2.COLORMAP_TURBO,
        "HOT (Thermal)": cv2.COLORMAP_HOT
    }
    cm_flag = colormap_dict.get(colormap_choice, cv2.COLORMAP_JET)
    
    top_class_idx = LABELS.index(top_cond)
    heatmap = gradcam.generate_heatmap(tensor_input, target_class_idx=top_class_idx)
    overlay_img, colored_hm = gradcam.overlay_heatmap(heatmap, rgb_img, alpha=0.45, colormap=cm_flag)
    
    # Format Diagnostic Summary Report
    fps = 1000.0 / (latency_ms + 1e-6)
    gpu_info = engine.get_device_info()
    
    meta_str = "\n".join([f"- **{k}**: `{v}`" for k, v in metadata.items()]) if metadata else "Standard Image"
    
    report_text = f"""
    ## 📋 Diagnostic Analysis Summary
    - **Primary Impression**: **`{top_cond.upper()}`** ({confidence*100:.1f}% Confidence)
    - **GPU Inference Latency**: **`{latency_ms:.2f} ms`** (`{fps:.1f} Scans/Sec`)
    - **Processing Device**: `{gpu_info['device_name']}` (`{gpu_info['device']}`)
    
    ### 📂 Metadata
    {meta_str}
    
    ### 💡 Clinical Recommendation
    {"Normal lung fields observed. No acute cardiopulmonary abnormality." if top_cond == "Normal" else f"Potential focal opacity detected corresponding to {top_cond}. Clinical correlation and radiological review recommended."}
    """
    
    return predictions, rgb_img, enhanced_pil, overlay_img, colored_hm, report_text

def build_gradio_app():
    """Builds and returns the Gradio UI interface."""
    theme = gr.themes.Soft(
        primary_hue="cyan",
        secondary_hue="slate"
    )
    
    with gr.Blocks(title="GPU Medical Image Analysis System") as demo:
        gr.Markdown("""
        # 🏥 GPU-Accelerated Medical Image Analysis System
        ### Deep Learning Radiograph Abnormality Detection & Explainable AI (Grad-CAM)
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                hardware_box = gr.Markdown(get_hardware_status_md())
            with gr.Column(scale=1):
                refresh_btn = gr.Button("🔄 Refresh Hardware Telemetry", size="sm")
                refresh_btn.click(get_hardware_status_md, outputs=[hardware_box])
                
        gr.Markdown("---")
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Upload Scan or Choose Sample")
                input_img = gr.Image(type="filepath", label="Input X-Ray / DICOM Scan")
                
                colormap_dropdown = gr.Dropdown(
                    choices=["JET (Classic)", "TURBO (High Contrast)", "HOT (Thermal)"],
                    value="JET (Classic)",
                    label="Grad-CAM Heatmap Palette"
                )
                
                analyze_btn = gr.Button("⚡ Analyze Scan (GPU Inference)", variant="primary", size="lg")
                
                gr.Markdown("#### 📁 Quick Demo Test Samples")
                sample_files = [
                    os.path.join(sample_dir, f) for f in os.listdir(sample_dir) if f.endswith(".png")
                ] if os.path.exists(sample_dir) else []
                if sample_files:
                    gr.Examples(examples=sample_files, inputs=input_img)
                    
            with gr.Column(scale=1):
                gr.Markdown("### 2. Abnormality Classification")
                pred_label = gr.Label(label="Probability Breakdown", num_top_classes=4)
                report_output = gr.Markdown("Run analysis to view diagnostic findings.")
                
        gr.Markdown("---")
        gr.Markdown("### 3. Anatomical Visualizations & Grad-CAM Heatmap Localization")
        
        with gr.Row():
            orig_view = gr.Image(label="Original X-Ray", type="pil")
            clahe_view = gr.Image(label="CLAHE Enhanced", type="pil")
            overlay_view = gr.Image(label="Grad-CAM Overlay", type="numpy")
            heatmap_view = gr.Image(label="Raw Heatmap", type="numpy")
            
        analyze_btn.click(
            fn=analyze_medical_image,
            inputs=[input_img, colormap_dropdown],
            outputs=[pred_label, orig_view, clahe_view, overlay_view, heatmap_view, report_output]
        )
        
    return demo

if __name__ == "__main__":
    app = build_gradio_app()
    print("[+] Launching Web UI server on local port...")
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)
