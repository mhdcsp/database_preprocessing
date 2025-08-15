import os
import cv2
import glob
import logging
from pathlib import Path
from tqdm import tqdm
import albumentations as A
import matplotlib.pyplot as plt

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("augmentation.log"),
        logging.StreamHandler()
    ]
)

class MedicalImageAugmenter:
    """Medical image data augmentation with quality preservation."""
    
    def __init__(self, input_dir, output_dir, augmentations_per_image=5, preserve_original=True):
        """
        Initialize augmenter.
        
        Args:
            input_dir: Directory containing original images
            output_dir: Directory to save augmented images  
            augmentations_per_image: Number of augmented versions per image
            preserve_original: Whether to copy original images
        """
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.augmentations_per_image = augmentations_per_image
        self.preserve_original = preserve_original
        
        self.output_dir.mkdir(exist_ok=True)
        self._setup_pipelines()
    
    def _setup_pipelines(self):
        """Initialize augmentation pipelines."""
        # Standard pipeline with medical-appropriate transformations
        self.standard_pipeline = A.Compose([
            A.OneOf([
                A.RandomRotate90(p=0.5),
                A.Rotate(limit=15, p=0.5),
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=5, p=0.5)
            ], p=0.7),
            
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
                A.RandomGamma(gamma_limit=(90, 110), p=0.5),
                A.GaussianBlur(blur_limit=(1, 3), p=0.3),
            ], p=0.7),
            
            A.OneOf([
                A.GaussNoise(var_limit=(5.0, 15.0), p=0.5),
                A.MultiplicativeNoise(multiplier=(0.95, 1.05), p=0.5),
            ], p=0.5),
            
            A.ElasticTransform(alpha=30, sigma=3, alpha_affine=3, p=0.3),
            A.GridDistortion(num_steps=5, distort_limit=0.1, p=0.3),
            A.OpticalDistortion(distort_limit=0.05, shift_limit=0.05, p=0.3),
        ])
        
        # Conservative pipeline for critical cases
        self.safe_pipeline = A.Compose([
            A.RandomRotate90(p=0.5),
            A.Rotate(limit=10, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.05, contrast_limit=0.05, p=0.5),
            A.GaussNoise(var_limit=(2.0, 8.0), p=0.3),
        ])
    
    def get_image_files(self, directory):
        """Get all image files from directory."""
        extensions = ['*.jpg', '*.jpeg', '*.png']
        files = []
        for ext in extensions:
            files.extend(glob.glob(str(directory / ext)))
        return files
    
    def augment_image(self, img_path, output_dir, safe_mode=False):
        """
        Augment a single image multiple times.
        
        Args:
            img_path: Path to source image
            output_dir: Output directory
            safe_mode: Use conservative augmentations
        """
        try:
            # Read and validate image
            image = cv2.imread(str(img_path))
            if image is None:
                logging.warning(f"Could not read {img_path}")
                return
            
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            base_name = Path(img_path).stem
            ext = Path(img_path).suffix
            
            # Copy original if requested
            if self.preserve_original:
                original_path = output_dir / f"{base_name}{ext}"
                cv2.imwrite(str(original_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            
            # Select pipeline
            pipeline = self.safe_pipeline if safe_mode else self.standard_pipeline
            
            # Generate augmentations
            for i in range(self.augmentations_per_image):
                aug_name = f"{base_name}_aug_{i+1}{ext}"
                aug_path = output_dir / aug_name
                
                # Apply augmentation and save
                augmented = pipeline(image=image)['image']
                augmented_bgr = cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(aug_path), augmented_bgr)
                
        except Exception as e:
            logging.error(f"Error processing {img_path}: {e}")
    
    def augment_dataset(self, safe_mode=False):
        """
        Augment entire dataset.
        
        Args:
            safe_mode: Use conservative augmentations
        """
        # Get patient directories
        patient_dirs = [d for d in self.input_dir.iterdir() if d.is_dir()]
        logging.info(f"Found {len(patient_dirs)} patient directories")
        
        for patient_dir in patient_dirs:
            logging.info(f"Processing {patient_dir.name}")
            
            # Create output directory
            patient_output_dir = self.output_dir / patient_dir.name
            patient_output_dir.mkdir(exist_ok=True)
            
            # Get images and process
            image_files = self.get_image_files(patient_dir)
            logging.info(f"Found {len(image_files)} images in {patient_dir.name}")
            
            for img_path in tqdm(image_files, desc=f"Augmenting {patient_dir.name}"):
                self.augment_image(img_path, patient_output_dir, safe_mode)
    
    def visualize_augmentations(self, sample_image_path, num_examples=5):
        """
        Create visualization of augmentation examples.
        
        Args:
            sample_image_path: Path to sample image
            num_examples: Number of examples to show
        """
        try:
            # Read image
            image = cv2.imread(str(sample_image_path))
            if image is None:
                logging.error(f"Could not read {sample_image_path}")
                return
            
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Create visualization
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            
            # Show original
            axes[0].imshow(image)
            axes[0].set_title("Original")
            axes[0].axis('off')
            
            # Show augmentations
            for i in range(min(num_examples, 5)):
                augmented = self.standard_pipeline(image=image.copy())['image']
                axes[i+1].imshow(augmented)
                axes[i+1].set_title(f"Augmentation {i+1}")
                axes[i+1].axis('off')
            
            plt.tight_layout()
            
            # Save visualization
            output_path = self.output_dir / "augmentation_examples.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            logging.info(f"Visualization saved to {output_path}")
            
        except Exception as e:
            logging.error(f"Error creating visualization: {e}")
    
    def print_statistics(self):
        """Print augmentation statistics."""
        total_original = sum(len(self.get_image_files(d)) for d in self.input_dir.iterdir() if d.is_dir())
        total_augmented = sum(len(self.get_image_files(d)) for d in self.output_dir.iterdir() if d.is_dir())
        
        print(f"\nAugmentation Complete!")
        print(f"Original dataset: {total_original} images")
        print(f"Augmented dataset: {total_augmented} images") 
        print(f"Expansion factor: {total_augmented / total_original:.2f}x" if total_original > 0 else "N/A")

def main():
    """Main execution function."""
    # Configuration
    input_dir = "Dataset-D"
    output_dir = "Augmented-Dataset"
    augmentations_per_image = 12
    
    # Create augmenter
    augmenter = MedicalImageAugmenter(
        input_dir=input_dir,
        output_dir=output_dir,
        augmentations_per_image=augmentations_per_image,
        preserve_original=True
    )
    
    print(f"Augmenting dataset: {input_dir} -> {output_dir}")
    print(f"Creating {augmentations_per_image} augmented versions per image")
    
    # Process dataset
    augmenter.augment_dataset(safe_mode=False)
    
    # Create visualization with first available image
    for patient_dir in Path(input_dir).iterdir():
        if patient_dir.is_dir():
            image_files = augmenter.get_image_files(patient_dir)
            if image_files:
                print(f"Creating visualization with: {image_files[0]}")
                augmenter.visualize_augmentations(image_files[0])
                break
    
    # Print final statistics
    augmenter.print_statistics()

if __name__ == "__main__":
    main()