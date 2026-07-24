import os
import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
import pydicom

class MedicalImageProcessor:
    """
    Handles loading, DICOM header extraction, CLAHE contrast enhancement,
    and PyTorch tensor transformation for medical radiographs and CT scans.
    """
    def __init__(self, target_size=(224, 224)):
        self.target_size = target_size
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
        # Standard normalization for Chest X-Ray models
        self.transform = transforms.Compose([
            transforms.Resize(self.target_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def load_image(self, file_path_or_image):
        """
        Loads an image from a file path (PNG, JPG, DICOM) or PIL Image object.
        Returns:
            rgb_image (PIL Image): RGB image representation for visualization
            raw_numpy (np.ndarray): Grayscale 2D array
            metadata (dict): Extracted metadata (especially for DICOM)
        """
        metadata = {}
        
        if isinstance(file_path_or_image, Image.Image):
            rgb_image = file_path_or_image.convert("RGB")
            raw_numpy = np.array(file_path_or_image.convert("L"))
            return rgb_image, raw_numpy, metadata
            
        if not isinstance(file_path_or_image, str) or not os.path.exists(file_path_or_image):
            raise FileNotFoundError(f"File not found: {file_path_or_image}")
            
        ext = os.path.splitext(file_path_or_image)[1].lower()
        
        if ext in [".dcm", ".dicom"]:
            dicom_data = pydicom.dcmread(file_path_or_image)
            raw_numpy = dicom_data.pixel_array
            
            # DICOM Metadata
            metadata = {
                "PatientID": getattr(dicom_data, "PatientID", "N/A"),
                "PatientName": str(getattr(dicom_data, "PatientName", "N/A")),
                "Modality": getattr(dicom_data, "Modality", "DX"),
                "StudyDescription": getattr(dicom_data, "StudyDescription", "N/A"),
                "Dimensions": f"{raw_numpy.shape[1]}x{raw_numpy.shape[0]}"
            }
            
            # Rescale to 0-255 uint8 if needed
            if raw_numpy.dtype != np.uint8:
                norm_img = ((raw_numpy - raw_numpy.min()) / (raw_numpy.max() - raw_numpy.min() + 1e-6) * 255).astype(np.uint8)
            else:
                norm_img = raw_numpy
                
            rgb_image = Image.fromarray(norm_img).convert("RGB")
        else:
            # PNG / JPG format
            pil_img = Image.open(file_path_or_image)
            rgb_image = pil_img.convert("RGB")
            raw_numpy = np.array(pil_img.convert("L"))
            metadata = {
                "Format": ext.upper().replace(".", ""),
                "Dimensions": f"{pil_img.width}x{pil_img.height}"
            }
            
        return rgb_image, raw_numpy, metadata

    def enhance_contrast(self, raw_numpy):
        """
        Applies Contrast Limited Adaptive Histogram Equalization (CLAHE).
        """
        if raw_numpy.dtype != np.uint8:
            raw_numpy = ((raw_numpy - raw_numpy.min()) / (raw_numpy.max() - raw_numpy.min() + 1e-6) * 255).astype(np.uint8)
        enhanced = self.clahe.apply(raw_numpy)
        return enhanced

    def preprocess_for_model(self, rgb_image):
        """
        Converts PIL RGB Image into normalized 4D Tensor (1, 3, H, W) for PyTorch inference.
        """
        tensor = self.transform(rgb_image).unsqueeze(0)
        return tensor

if __name__ == "__main__":
    processor = MedicalImageProcessor()
    print("[+] MedicalImageProcessor initialized with CLAHE and PyTorch normalization.")
