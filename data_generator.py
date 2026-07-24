import os
import numpy as np
from PIL import Image
import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid
import datetime

def create_synthetic_chest_xray(condition="Normal", width=512, height=512):
    """
    Generates a realistic synthetic Chest X-Ray array representing anatomical structures
    (ribcage, lungs, heart, clavicles) and pathology features based on condition.
    """
    img = np.zeros((height, width), dtype=np.float32)
    
    # Outer body contour background gradient (soft tissue)
    y, x = np.ogrid[:height, :width]
    center_y, center_x = height / 2, width / 2
    dist_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    body_mask = dist_from_center < (width * 0.45)
    img[body_mask] = 0.2
    
    # Lung fields (dark low-density regions)
    left_lung_mask = ((x - width * 0.33)**2 / (width * 0.14)**2 + (y - height * 0.48)**2 / (height * 0.30)**2) <= 1.0
    right_lung_mask = ((x - width * 0.67)**2 / (width * 0.14)**2 + (y - height * 0.48)**2 / (height * 0.30)**2) <= 1.0
    img[left_lung_mask] = 0.08
    img[right_lung_mask] = 0.08
    
    # Heart silhouette (mediastinum)
    heart_radius_x = width * 0.22 if condition == "Cardiomegaly" else width * 0.16
    heart_radius_y = height * 0.18 if condition == "Cardiomegaly" else height * 0.14
    heart_mask = ((x - width * 0.42)**2 / heart_radius_x**2 + (y - height * 0.58)**2 / heart_radius_y**2) <= 1.0
    img[heart_mask] = 0.6
    
    # Ribs / Bones (brighter radiopaque structures)
    for rib_y in range(int(height * 0.25), int(height * 0.75), int(height * 0.08)):
        rib_mask = np.abs(y - (rib_y + np.sin(x / width * np.pi) * 20)) < 6
        img[rib_mask & body_mask] += 0.25
        
    # Spine (vertical central column)
    spine_mask = np.abs(x - width * 0.5) < (width * 0.03)
    img[spine_mask & body_mask] += 0.35
    
    # Clavicles (top horizontal arches)
    clavicle_l = np.abs(y - (height * 0.22 - (x - width * 0.3)**2 / 400)) < 8
    clavicle_r = np.abs(y - (height * 0.22 - (x - width * 0.7)**2 / 400)) < 8
    img[(clavicle_l | clavicle_r) & body_mask] += 0.3
    
    # Add pathology abnormalities
    if condition == "Pneumonia":
        # Opacity / consolidation in lower right lung field
        patch_mask = ((x - width * 0.65)**2 / (width * 0.08)**2 + (y - height * 0.55)**2 / (height * 0.1)**2) <= 1.0
        img[patch_mask] += 0.35
    elif condition == "Lung Nodule":
        # Dense rounded nodule lesion in upper left lung
        nodule_mask = ((x - width * 0.32)**2 + (y - height * 0.38)**2) <= (width * 0.035)**2
        img[nodule_mask] += 0.5
    elif condition == "Pleural Effusion":
        # Fluid accumulation at base of lungs (blunting of costophrenic angle)
        effusion_mask = (y > height * 0.68) & (left_lung_mask | right_lung_mask)
        img[effusion_mask] += 0.4
        
    # Gaussian noise for realistic radiograph texture
    noise = np.random.normal(0, 0.03, (height, width))
    img = np.clip(img + noise, 0, 1.0)
    
    # Convert to 8-bit image array (0-255)
    img_uint8 = (img * 255).astype(np.uint8)
    return img_uint8

def save_as_dicom(image_array, filename, patient_id="PATIENT-001", patient_name="Doe^Jane", condition="Normal"):
    """
    Saves a 2D numpy array as a valid DICOM file with standard medical headers.
    """
    meta = Dataset()
    meta.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    
    ds = FileDataset(filename, {}, file_meta=meta, preamble=b"\0" * 128)
    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.Modality = "DX"  # Digital Radiography
    ds.StudyDescription = f"Chest X-Ray ({condition})"
    ds.SeriesDescription = "PA View"
    ds.ContentDate = datetime.datetime.now().strftime("%Y%m%d")
    ds.ContentTime = datetime.datetime.now().strftime("%H%M%S")
    
    ds.Rows, ds.Columns = image_array.shape
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.PixelData = image_array.tobytes()
    
    ds.save_as(filename, write_like_original=False)
    return filename

def generate_all_samples(output_dir="sample_data"):
    """
    Generates a suite of sample PNG and DICOM images for local demonstration.
    """
    os.makedirs(output_dir, exist_ok=True)
    conditions = ["Normal", "Pneumonia", "Cardiomegaly", "Lung Nodule", "Pleural Effusion"]
    generated_files = []
    
    for idx, cond in enumerate(conditions):
        img_arr = create_synthetic_chest_xray(condition=cond)
        
        # Save PNG format
        png_path = os.path.join(output_dir, f"sample_{cond.lower().replace(' ', '_')}.png")
        Image.fromarray(img_arr).save(png_path)
        generated_files.append(png_path)
        
        # Save DICOM format
        dcm_path = os.path.join(output_dir, f"sample_{cond.lower().replace(' ', '_')}.dcm")
        save_as_dicom(img_arr, dcm_path, patient_id=f"PAT-{100+idx}", condition=cond)
        generated_files.append(dcm_path)
        
    print(f"[+] Successfully generated {len(generated_files)} synthetic medical test images in '{output_dir}/'")
    return generated_files

if __name__ == "__main__":
    generate_all_samples()
