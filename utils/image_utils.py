"""
Image utilities: EXR conversion và image format detection
"""

import os
import numpy as np
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

try:
    import OpenImageIO as oiio
    OIIO_AVAILABLE = True
except ImportError:
    OIIO_AVAILABLE = False
    print("⚠ Warning: OpenImageIO not available. EXR support disabled.")


def detect_image_format(input_dir):
    """
    Phát hiện format của images trong directory
    
    Args:
        input_dir: Path đến folder chứa images
    
    Returns:
        'exr', 'png', 'jpg', hoặc raise ValueError
    """
    input_path = Path(input_dir)
    
    # Check EXR
    exr_files = list(input_path.glob('*.exr')) + list(input_path.glob('*.EXR'))
    if exr_files:
        return 'exr'
    
    # Check PNG
    png_files = list(input_path.glob('*.png')) + list(input_path.glob('*.PNG'))
    if png_files:
        return 'png'
    
    # Check JPG
    jpg_files = (list(input_path.glob('*.jpg')) + 
                 list(input_path.glob('*.JPG')) +
                 list(input_path.glob('*.jpeg')) + 
                 list(input_path.glob('*.JPEG')))
    if jpg_files:
        return 'jpg'
    
    raise ValueError(f"No supported images found in {input_dir}. "
                     "Supported: EXR, PNG, JPG/JPEG")


def load_exr_image(exr_path):
    """
    Load EXR image với tone mapping
    
    Args:
        exr_path: Path đến file EXR
    
    Returns:
        PIL Image (RGB, 8-bit)
    """
    if not OIIO_AVAILABLE:
        raise RuntimeError("OpenImageIO not available. Cannot load EXR.")
    
    # Open EXR
    inp = oiio.ImageInput.open(str(exr_path))
    if not inp:
        raise ValueError(f"Cannot open EXR: {exr_path}")
    
    # Read pixels
    spec = inp.spec()
    pixels = inp.read_image(0, 0, 0, spec.nchannels, "float")
    inp.close()
    
    if pixels is None:
        raise ValueError(f"Failed to read EXR: {exr_path}")
    
    # Reshape và lấy RGB channels
    pixels = np.array(pixels).reshape(spec.height, spec.width, spec.nchannels)
    if spec.nchannels >= 3:
        pixels = pixels[:, :, :3]
    else:
        raise ValueError(f"EXR must have at least 3 channels, got {spec.nchannels}")
    
    # Tone mapping: Center-weighted exposure adjustment
    h, w = pixels.shape[:2]
    cy0, cy1 = int(h * 0.35), int(h * 0.65)
    cx0, cx1 = int(w * 0.35), int(w * 0.65)
    center = pixels[cy0:cy1, cx0:cx1]
    
    # Luminance in linear HDR space
    lum = 0.2126 * center[..., 0] + 0.7152 * center[..., 1] + 0.0722 * center[..., 2]
    center_ref = np.percentile(lum, 50)  # median luminance
    target = 0.6  # desired median after exposure
    gain = target / max(center_ref, 1e-6)
    
    # Apply exposure gain
    pixels = pixels * gain
    
    # Reinhard tone mapping + gamma correction
    pixels = pixels / (1.0 + pixels)  # Reinhard
    pixels = np.clip(pixels, 0.0, 1.0)
    pixels = pixels ** (1.0 / 2.2)  # sRGB gamma
    
    # Convert to 8-bit
    pixels_8bit = (pixels * 255.0).astype(np.uint8)
    
    return Image.fromarray(pixels_8bit, 'RGB')


def convert_exr_to_png_single(exr_path, output_dir):
    """
    Convert single EXR file → PNG
    
    Args:
        exr_path: Path đến EXR file
        output_dir: Output directory
    
    Returns:
        output_path hoặc None nếu fail
    """
    try:
        # Load và tone map
        img = load_exr_image(exr_path)
        
        # Save PNG
        output_path = Path(output_dir) / (Path(exr_path).stem + '.png')
        img.save(output_path, 'PNG')
        
        return output_path
        
    except Exception as e:
        print(f"⚠ Failed to convert {exr_path}: {e}")
        return None


def convert_exr_to_png_batch(exr_paths, output_dir, num_workers=4):
    """
    Convert batch EXR files → PNG song song
    
    Args:
        exr_paths: List of EXR file paths
        output_dir: Output directory
        num_workers: Số workers cho parallel processing
    
    Returns:
        Số files converted thành công
    """
    if not OIIO_AVAILABLE:
        raise RuntimeError("OpenImageIO not available. Cannot convert EXR.")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Converting {len(exr_paths)} EXR files to PNG...")
    print(f"Workers: {num_workers}")
    
    success_count = 0
    
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # Submit all tasks
        futures = {
            executor.submit(convert_exr_to_png_single, exr_path, output_dir): exr_path
            for exr_path in exr_paths
        }
        
        # Process với progress bar
        with tqdm(total=len(exr_paths), desc="Converting EXR→PNG") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    success_count += 1
                pbar.update(1)
    
    print(f"✓ Converted {success_count}/{len(exr_paths)} files")
    
    return success_count


def copy_standard_images(input_dir, output_dir):
    """
    Copy PNG/JPG images từ input → output
    
    Args:
        input_dir: Input directory
        output_dir: Output directory
    
    Returns:
        Số files copied
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all standard images
    patterns = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']
    image_files = []
    for pattern in patterns:
        image_files.extend(input_path.glob(pattern))
    
    print(f"Copying {len(image_files)} image files...")
    
    # Copy files
    import shutil
    for img_file in tqdm(image_files, desc="Copying images"):
        dest = output_path / img_file.name
        shutil.copy2(img_file, dest)
    
    print(f"✓ Copied {len(image_files)} files")
    
    return len(image_files)


def load_image_auto(image_path):
    """
    Load image tự động detect format (EXR hoặc standard)
    
    Args:
        image_path: Path đến image
    
    Returns:
        PIL Image (RGB)
    """
    ext = Path(image_path).suffix.lower()
    
    if ext == '.exr':
        return load_exr_image(image_path)
    else:
        return Image.open(image_path).convert('RGB')

