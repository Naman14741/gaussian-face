"""
Face segmentation utilities sử dụng ResNet34
"""

import os
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as transforms


class ResNet34Segmentation(nn.Module):
    """
    ResNet34-based segmentation model wrapper
    Giả định model output: (B, 1, H, W) binary mask
    """
    def __init__(self, model_path):
        super().__init__()
        
        # Load pretrained model
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Nếu checkpoint là state_dict
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            self.model = checkpoint['model']
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            # Load state dict vào architecture
            from torchvision.models.segmentation import fcn_resnet50
            self.model = fcn_resnet50(num_classes=2)  # binary segmentation
            self.model.load_state_dict(checkpoint['state_dict'])
        else:
            # Checkpoint là model trực tiếp
            self.model = checkpoint
        
        self.model.eval()
    
    def forward(self, x):
        return self.model(x)


def load_segmentation_model(model_path, device='cuda'):
    """
    Load ResNet34 segmentation model
    
    Args:
        model_path: Path đến model checkpoint (.pt/.pth)
        device: 'cuda' hoặc 'cpu'
    
    Returns:
        model, device
    """
    # Check device
    if device == 'cuda' and not torch.cuda.is_available():
        print("⚠ CUDA not available, using CPU")
        device = 'cpu'
    
    print(f"Loading segmentation model from: {model_path}")
    print(f"Device: {device}")
    
    try:
        # Load model
        model = ResNet34Segmentation(model_path)
        model = model.to(device)
        model.eval()
        
        print("✓ Model loaded successfully")
        return model, device
        
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        print("⚠ Using fallback: no segmentation")
        return None, device


def preprocess_image(image, target_size=(512, 512)):
    """
    Preprocess image cho segmentation model
    
    Args:
        image: PIL Image hoặc numpy array
        target_size: (H, W) target size
    
    Returns:
        torch.Tensor (1, 3, H, W)
    """
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    # Resize
    image = image.resize(target_size, Image.BILINEAR)
    
    # ToTensor và normalize
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    tensor = transform(image)
    return tensor.unsqueeze(0)  # Add batch dimension


def postprocess_mask(mask_logits, original_size, threshold=0.5):
    """
    Postprocess model output → binary mask
    
    Args:
        mask_logits: torch.Tensor (1, C, H, W) hoặc (1, H, W)
        original_size: (W, H) của original image
        threshold: Threshold cho binary classification
    
    Returns:
        PIL Image (binary mask, L mode)
    """
    # Convert to numpy
    if mask_logits.dim() == 4:
        # (1, C, H, W) → take first channel or use argmax
        if mask_logits.shape[1] > 1:
            mask = torch.argmax(mask_logits, dim=1).squeeze().cpu().numpy()
        else:
            mask = mask_logits.squeeze().cpu().numpy()
    else:
        mask = mask_logits.squeeze().cpu().numpy()
    
    # Apply sigmoid if needed (logits)
    if mask.max() > 1.0 or mask.min() < 0.0:
        mask = 1.0 / (1.0 + np.exp(-mask))  # sigmoid
    
    # Threshold
    mask_binary = (mask > threshold).astype(np.uint8) * 255
    
    # Convert to PIL và resize về original size
    mask_img = Image.fromarray(mask_binary, mode='L')
    mask_img = mask_img.resize(original_size, Image.NEAREST)
    
    return mask_img


def segment_single_image(image_path, model, device, output_dir, image_format='png'):
    """
    Segment single image
    
    Args:
        image_path: Path đến image
        model: Segmentation model
        device: torch device
        output_dir: Output directory cho mask
        image_format: 'exr' hoặc 'png'/'jpg'
    
    Returns:
        output_path hoặc None nếu fail
    """
    try:
        # Load image
        from utils.image_utils import load_image_auto
        image = load_image_auto(image_path)
        original_size = image.size  # (W, H)
        
        # Preprocess
        input_tensor = preprocess_image(image).to(device)
        
        # Forward pass
        with torch.no_grad():
            output = model(input_tensor)
            
            # Handle different output formats
            if isinstance(output, dict):
                if 'out' in output:
                    mask_logits = output['out']
                elif 'masks' in output:
                    mask_logits = output['masks']
                else:
                    mask_logits = list(output.values())[0]
            else:
                mask_logits = output
        
        # Postprocess
        mask = postprocess_mask(mask_logits, original_size)
        
        # Save mask
        output_path = Path(output_dir) / (Path(image_path).stem + '_mask.png')
        mask.save(output_path)
        
        return output_path
        
    except Exception as e:
        print(f"⚠ Failed to segment {image_path}: {e}")
        return None


def run_face_segmentation(image_paths, model_path, output_dir, image_format='png', batch_size=4):
    """
    Run face segmentation trên batch images
    
    Args:
        image_paths: List of image paths
        model_path: Path đến segmentation model
        output_dir: Output directory cho masks
        image_format: Format của input images ('exr'/'png'/'jpg')
        batch_size: Batch size (hiện tại chưa dùng, process từng ảnh)
    
    Returns:
        Số masks generated thành công
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Detect device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load model
    model, device = load_segmentation_model(model_path, device)
    
    if model is None:
        print("⚠ Skipping segmentation (model load failed)")
        return 0
    
    print(f"\nSegmenting {len(image_paths)} images...")
    print(f"Device: {device}")
    
    success_count = 0
    
    # Process với progress bar
    for img_path in tqdm(image_paths, desc="Face Segmentation"):
        result = segment_single_image(
            img_path, model, device, output_dir, image_format
        )
        if result is not None:
            success_count += 1
    
    print(f"✓ Generated {success_count}/{len(image_paths)} masks")
    
    return success_count


def apply_mask_to_point_cloud(point_cloud_path, masks_dir, cameras_info, output_path):
    """
    Apply face masks để filter point cloud (chỉ giữ points trong face region)
    
    OPTIONAL FEATURE - có thể implement sau nếu cần
    
    Args:
        point_cloud_path: Path đến COLMAP points3D.bin
        masks_dir: Directory chứa face masks
        cameras_info: COLMAP cameras information
        output_path: Output filtered point cloud
    
    Returns:
        True nếu thành công
    """
    print("⚠ apply_mask_to_point_cloud: Not implemented yet")
    print("  Masks được tạo nhưng chưa apply vào point cloud filtering")
    print("  Có thể implement sau nếu cần focus vào face region")
    return False

