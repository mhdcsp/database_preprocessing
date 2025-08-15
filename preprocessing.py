import os
import csv
import pydicom
import numpy as np
import logging
from datetime import datetime
from pathlib import Path
from PIL import Image
from scipy import ndimage
from pydicom.pixel_data_handlers.util import apply_voi_lut
import statistics
import re

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("dicom_processing.log"),
        logging.StreamHandler()
    ]
)

# Quality thresholds
QUALITY_THRESHOLDS = {'snr_min': 0.5, 'cnr_min': 2.0, 'sharpness_min': 50.0}
TARGET_SIZE = (512, 512)

class ImageQualityAssessor:
    """Handles image quality assessment metrics."""
    
    @staticmethod
    def calculate_snr(image):
        """Calculate Signal-to-Noise Ratio."""
        mean, std = np.mean(image), np.std(image)
        return mean / std if std != 0 else 0
    
    @staticmethod
    def calculate_cnr(image):
        """Calculate Contrast-to-Noise Ratio."""
        threshold = (np.min(image) + np.max(image)) / 2
        foreground = image[image > threshold]
        background = image[image <= threshold]
        
        if len(background) == 0 or np.std(background) == 0:
            return 0
        return np.abs(np.mean(foreground) - np.mean(background)) / np.std(background)
    
    @staticmethod
    def calculate_sharpness(image):
        """Calculate image sharpness using Laplacian operator."""
        return np.mean(np.abs(ndimage.laplace(image)))
    
    @classmethod
    def assess_quality(cls, image):
        """Assess image quality and return metrics with pass/fail status."""
        metrics = {
            'snr': cls.calculate_snr(image),
            'cnr': cls.calculate_cnr(image),
            'sharpness': cls.calculate_sharpness(image)
        }
        
        quality_passed = all(
            metrics[key] >= QUALITY_THRESHOLDS[f'{key}_min'] 
            for key in ['snr', 'cnr', 'sharpness']
        )
        
        return quality_passed, metrics

class DicomProcessor:
    """Main class for DICOM to JPEG conversion with quality control."""
    
    def __init__(self, input_dir, output_dir):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.stats = {
            'total_images': 0, 'successful_conversions': 0, 
            'failed_conversions': 0, 'rejected_quality': 0,
            'snr_values': [], 'cnr_values': [], 'sharpness_values': []
        }
        self.patient_counts = {}
        
    def anonymize_dicom(self, dicom):
        """Remove patient identifying information."""
        sensitive_tags = [
            'PatientName', 'PatientID', 'PatientAddress', 'PatientTelephoneNumbers',
            'InstitutionName', 'InstitutionAddress', 'ReferringPhysicianName',
            'PhysiciansOfRecord', 'OperatorsName', 'PerformingPhysicianName'
        ]
        
        dicom_copy = dicom.copy()
        for tag in sensitive_tags:
            if hasattr(dicom_copy, tag):
                setattr(dicom_copy, tag, 'ANONYMIZED')
        
        # Keep birth year only
        if hasattr(dicom_copy, 'PatientBirthDate') and dicom_copy.PatientBirthDate:
            try:
                year = str(dicom_copy.PatientBirthDate)[:4]
                dicom_copy.PatientBirthDate = f"{year}0101"
            except:
                pass
                
        return dicom_copy
    
    def extract_metadata(self, dicom):
        """Extract relevant metadata from DICOM."""
        tags = ['Modality', 'StudyDescription', 'SeriesDescription', 'SliceThickness',
                'PixelSpacing', 'Manufacturer', 'ManufacturerModelName', 'PatientID',
                'StudyInstanceUID', 'SeriesInstanceUID']
        
        metadata = {}
        for tag in tags:
            try:
                value = getattr(dicom, tag, None)
                metadata[tag] = str(value) if value is not None else ''
            except:
                metadata[tag] = ''
        
        return metadata
    
    def get_patient_id(self, dicom_path):
        """Extract patient ID from folder structure."""
        try:
            rel_path = dicom_path.relative_to(self.input_dir)
            folder_name = rel_path.parts[0]
            numeric_part = re.search(r'\d+', folder_name)
            return f"Patient-{numeric_part.group()}" if numeric_part else f"Patient-{folder_name}"
        except:
            return f"Patient-Unknown-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    def resize_preserve_ratio(self, image):
        """Resize image preserving aspect ratio."""
        height, width = image.shape
        if (height, width) == TARGET_SIZE:
            return image
            
        aspect = width / height
        if aspect > 1:
            new_width, new_height = TARGET_SIZE[0], int(TARGET_SIZE[0] / aspect)
        else:
            new_width, new_height = int(TARGET_SIZE[1] * aspect), TARGET_SIZE[1]
        
        # Resize and pad
        pil_image = Image.fromarray(image).resize((new_width, new_height), Image.Resampling.LANCZOS)
        resized = np.array(pil_image)
        
        new_image = np.zeros(TARGET_SIZE, dtype=image.dtype)
        pad_x, pad_y = (TARGET_SIZE[1] - new_width) // 2, (TARGET_SIZE[0] - new_height) // 2
        new_image[pad_y:pad_y+new_height, pad_x:pad_x+new_width] = resized
        
        return new_image
    
    def handle_3d_data(self, pixel_array):
        """Extract slices from 3D DICOM data."""
        if len(pixel_array.shape) <= 2:
            return [("single", pixel_array)]
            
        num_slices = pixel_array.shape[0]
        slices = [("middle", pixel_array[num_slices // 2])]
        
        if num_slices >= 4:
            slices.extend([
                ("quarter", pixel_array[num_slices // 4]),
                ("three_quarter", pixel_array[3 * num_slices // 4])
            ])
        
        return slices
    
    def normalize_image(self, image, dicom):
        """Normalize image to 0-255 range."""
        try:
            image = apply_voi_lut(image, dicom).astype(float)
        except:
            image = image.astype(float)
        
        if image.max() > image.min():
            image = ((image - image.min()) / (image.max() - image.min()) * 255.0).astype(np.uint8)
        else:
            image = np.zeros_like(image, dtype=np.uint8)
        
        return image
    
    def process_dicom_file(self, dicom_path, csv_writer):
        """Process a single DICOM file."""
        self.stats['total_images'] += 1
        
        try:
            dicom = pydicom.dcmread(dicom_path)
            dicom = self.anonymize_dicom(dicom)
            metadata = self.extract_metadata(dicom)
            patient_id = self.get_patient_id(dicom_path)
            
            # Create patient directory
            patient_dir = self.output_dir / patient_id
            patient_dir.mkdir(exist_ok=True)
            
            # Process slices
            pixel_array = dicom.pixel_array
            slices = self.handle_3d_data(pixel_array)
            
            for slice_type, slice_data in slices:
                resized = self.resize_preserve_ratio(slice_data)
                normalized = self.normalize_image(resized, dicom)
                
                quality_passed, metrics = ImageQualityAssessor.assess_quality(normalized)
                
                if quality_passed:
                    # Generate filename
                    modality = metadata.get('Modality', 'UNK')
                    slice_suffix = f"_{slice_type}" if len(slices) > 1 else ""
                    filename = f"{modality}_{dicom_path.stem}{slice_suffix}.jpg"
                    
                    # Save image
                    output_path = patient_dir / filename
                    Image.fromarray(normalized).save(output_path)
                    
                    # Update statistics
                    for metric in ['snr', 'cnr', 'sharpness']:
                        self.stats[f'{metric}_values'].append(metrics[metric])
                    
                    self.patient_counts[patient_id] = self.patient_counts.get(patient_id, 0) + 1
                    self.stats['successful_conversions'] += 1
                    
                    # Write to CSV
                    csv_writer.writerow([
                        patient_id, str(output_path), metrics['snr'], metrics['cnr'], 
                        metrics['sharpness'], metadata.get('Modality', ''),
                        metadata.get('SliceThickness', ''), metadata.get('PixelSpacing', ''),
                        metadata.get('Manufacturer', ''), metadata.get('ManufacturerModelName', ''),
                        slice_type, 'PASS', str(dicom_path)
                    ])
                    
                    logging.info(f"Converted {filename} for {patient_id}")
                else:
                    self.stats['rejected_quality'] += 1
                    logging.warning(f"Rejected {dicom_path.name} - Quality metrics: {metrics}")
                    
        except Exception as e:
            self.stats['failed_conversions'] += 1
            logging.error(f"Error processing {dicom_path}: {e}")
    
    def generate_readme(self):
        """Generate comprehensive README file."""
        # Calculate statistics
        for metric in ['snr', 'cnr', 'sharpness']:
            values = self.stats[f'{metric}_values']
            if values:
                self.stats.update({
                    f'{metric}_min': min(values), f'{metric}_max': max(values),
                    f'{metric}_mean': statistics.mean(values), f'{metric}_median': statistics.median(values)
                })
            else:
                self.stats.update({f'{metric}_{stat}': 0 for stat in ['min', 'max', 'mean', 'median']})
        
        readme_content = f"""# DICOM Dataset Analysis Report
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Dataset Overview
- Total Images: {self.stats['total_images']}
- Successfully Converted: {self.stats['successful_conversions']}
- Failed Conversions: {self.stats['failed_conversions']}
- Rejected (Low Quality): {self.stats['rejected_quality']}
- Target Resolution: {TARGET_SIZE[0]}x{TARGET_SIZE[1]} pixels

## Patient Information
- Total Patients: {len(self.patient_counts)}
- Average Images Per Patient: {self.stats['successful_conversions'] / len(self.patient_counts) if self.patient_counts else 0:.2f}

## Quality Metrics Summary
### SNR: Min={self.stats['snr_min']:.2f}, Max={self.stats['snr_max']:.2f}, Mean={self.stats['snr_mean']:.2f}
### CNR: Min={self.stats['cnr_min']:.2f}, Max={self.stats['cnr_max']:.2f}, Mean={self.stats['cnr_mean']:.2f}
### Sharpness: Min={self.stats['sharpness_min']:.2f}, Max={self.stats['sharpness_max']:.2f}, Mean={self.stats['sharpness_mean']:.2f}

## Processing Notes
- Images resized to {TARGET_SIZE[0]}x{TARGET_SIZE[1]} preserving aspect ratio
- 3D volumes processed by extracting key slices
- DICOM files anonymized
- Quality thresholds: SNR≥{QUALITY_THRESHOLDS['snr_min']}, CNR≥{QUALITY_THRESHOLDS['cnr_min']}, Sharpness≥{QUALITY_THRESHOLDS['sharpness_min']}
"""
        
        (self.output_dir / 'README.md').write_text(readme_content)
        logging.info("README.md generated")
    
    def convert_dataset(self):
        """Main conversion function."""
        csv_path = self.output_dir / 'image_analysis.csv'
        csv_headers = [
            'Patient ID', 'Image Path', 'SNR', 'CNR', 'Sharpness', 'Modality',
            'SliceThickness', 'PixelSpacing', 'Manufacturer', 'ManufacturerModelName',
            'Slice Type', 'Quality Pass', 'Original Path'
        ]
        
        with open(csv_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(csv_headers)
            
            # Process all DICOM files
            for dicom_file in self.input_dir.rglob('*'):
                if dicom_file.is_file():
                    self.process_dicom_file(dicom_file, writer)
        
        self.generate_readme()
        
        logging.info(f"Processing completed: {self.stats['successful_conversions']} successful, "
                    f"{self.stats['failed_conversions']} failed, {self.stats['rejected_quality']} rejected")

def main():
    """Main execution function."""
    processor = DicomProcessor('Dohok', 'Dataset-D')
    processor.convert_dataset()

if __name__ == "__main__":
    main()