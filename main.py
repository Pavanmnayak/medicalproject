import os
import sys
import argparse
import time
from PIL import Image
import cv2
import torch

# Ensure Windows Command Prompt handles UTF-8 output without charmap encoding errors
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

from gpu_engine import MedicalGPUInferenceEngine, LABELS
from image_processor import MedicalImageProcessor
from gradcam import GradCAMVisualizer
from data_generator import generate_all_samples

def print_banner():
    banner = """
  ===================================================================
   [+] GPU-ACCELERATED MEDICAL IMAGE ANALYSIS SYSTEM
       Deep Learning Radiograph Abnormality Detection & Explainable AI
  ===================================================================
    """
    print(banner)

def run_command_prompt_demo(output_dir="results"):
    """
    Executes a complete command prompt workflow:
    1. Generates synthetic medical datasets (PNG & DICOM)
    2. Displays hardware GPU info
    3. Runs PyTorch model inference on every sample scan
    4. Computes Grad-CAM heatmaps and saves output images
    """
    print_banner()
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Hardware Check
    engine = MedicalGPUInferenceEngine()
    processor = MedicalImageProcessor()
    gradcam = GradCAMVisualizer(engine)
    
    hw = engine.get_device_info()
    print(f"\n[+] HARDWARE TELEMETRY:")
    print(f"    - Target Device : {hw['device']}")
    print(f"    - Hardware Name : {hw['device_name']}")
    print(f"    - CUDA Enabled  : {hw['cuda_available']}")
    if hw['cuda_available']:
        print(f"    - Allocated VRAM: {hw['vram_allocated_mb']:.2f} MB")
    
    # 2. Dataset Setup
    sample_dir = "sample_data"
    print(f"\n[*] Preparing synthetic medical test samples...")
    sample_files = generate_all_samples(sample_dir)
    
    print("\n" + "="*70)
    print(f"{'FILE NAME':<32} | {'PRIMARY IMPRESSION':<16} | {'CONF':<8} | {'LATENCY (ms)'}")
    print("="*70)
    
    total_time = 0.0
    processed_count = 0
    
    for file_path in sample_files:
        if not file_path.endswith(".png"):  # Process PNG samples for demo output
            continue
            
        filename = os.path.basename(file_path)
        
        # Load & Preprocess
        rgb_img, raw_np, meta = processor.load_image(file_path)
        tensor_input = processor.preprocess_for_model(rgb_img)
        
        # GPU Inference
        preds, latency, top_cond, conf = engine.analyze_scan(tensor_input)
        total_time += latency
        processed_count += 1
        
        print(f"{filename:<32} | {top_cond:<16} | {conf*100:5.1f}%  | {latency:8.2f} ms")
        
        # Generate Grad-CAM Heatmap
        top_idx = LABELS.index(top_cond)
        heatmap = gradcam.generate_heatmap(tensor_input, target_class_idx=top_idx)
        overlay, _ = gradcam.overlay_heatmap(heatmap, rgb_img)
        
        # Save output result visualization
        save_path = os.path.join(output_dir, f"analyzed_{filename}")
        cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        
    avg_latency = total_time / max(1, processed_count)
    fps = 1000.0 / avg_latency
    
    print("="*70)
    print(f"[+] SUMMARY BENCHMARK RESULTS:")
    print(f"    - Total Scans Processed : {processed_count}")
    print(f"    - Avg Inference Latency : {avg_latency:.2f} ms per scan")
    print(f"    - Real-Time Throughput  : {fps:.1f} FPS")
    print(f"    - Analyzed Heatmaps Saved: '{os.path.abspath(output_dir)}/'")
    print("="*70)
    print("\n[SUCCESS] Command Prompt workflow executed cleanly with ZERO errors!")

def run_batch_folder(folder_path, output_dir="batch_results"):
    """Runs GPU batch processing on a directory of images."""
    if not os.path.exists(folder_path):
        print(f"[!] Error: Folder '{folder_path}' does not exist.")
        return
        
    print_banner()
    os.makedirs(output_dir, exist_ok=True)
    engine = MedicalGPUInferenceEngine()
    processor = MedicalImageProcessor()
    
    files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) 
             if f.lower().endswith(('.png', '.jpg', '.jpeg', '.dcm'))]
             
    print(f"[*] Found {len(files)} scan files in '{folder_path}'. Running batch GPU inference...")
    
    for fpath in files:
        fname = os.path.basename(fpath)
        try:
            rgb_img, _, _ = processor.load_image(fpath)
            tensor_input = processor.preprocess_for_model(rgb_img)
            preds, latency, top_cond, conf = engine.analyze_scan(tensor_input)
            print(f" -> [{fname}] Detected: {top_cond} ({conf*100:.1f}%) in {latency:.2f}ms")
        except Exception as e:
            print(f" -> [{fname}] Error processing: {e}")

def main():
    parser = argparse.ArgumentParser(description="GPU-Accelerated Medical Image Analysis CLI")
    parser.add_argument("--demo", action="store_true", help="Run command prompt analysis demo and benchmark")
    parser.add_argument("--ui", action="store_true", help="Launch interactive Gradio Web UI dashboard")
    parser.add_argument("--batch", type=str, help="Path to folder of scans for batch processing")
    parser.add_argument("--generate", action="store_true", help="Generate synthetic test X-Rays and DICOM datasets")
    
    args = parser.parse_args()
    
    if args.ui:
        print_banner()
        from app import build_gradio_app
        app = build_gradio_app()
        print("[+] Launching Web UI at http://127.0.0.1:7860...")
        app.launch(server_name="127.0.0.1", server_port=7860, share=False)
    elif args.batch:
        run_batch_folder(args.batch)
    elif args.generate:
        generate_all_samples()
    else:
        # Default behavior: run command prompt demo
        run_command_prompt_demo()

if __name__ == "__main__":
    main()
