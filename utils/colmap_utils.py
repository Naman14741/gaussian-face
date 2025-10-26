"""
COLMAP utilities: Wrapper cho COLMAP pipeline
"""

import os
import subprocess
from pathlib import Path


def run_colmap_pipeline(images_dir, output_dir, camera_model='OPENCV', 
                        use_gpu=True, skip_matching=False):
    """
    Chạy COLMAP full pipeline: feature extraction → matching → mapper
    
    Args:
        images_dir: Directory chứa images (đã convert sang PNG nếu EXR)
        output_dir: Output directory (sẽ tạo database.db và sparse/0/)
        camera_model: COLMAP camera model (OPENCV/PINHOLE/SIMPLE_PINHOLE)
        use_gpu: Sử dụng GPU cho feature extraction/matching
        skip_matching: Skip feature matching (nếu đã có database)
    
    Returns:
        True nếu thành công, False nếu fail
    """
    images_path = Path(images_dir)
    output_path = Path(output_dir)
    
    # Paths
    database_path = output_path / 'database.db'
    sparse_path = output_path / 'sparse'
    sparse_0_path = sparse_path / '0'
    
    # Create directories
    sparse_0_path.mkdir(parents=True, exist_ok=True)
    
    use_gpu_flag = '1' if use_gpu else '0'
    
    try:
        if not skip_matching:
            # Step 1: Feature extraction
            print("\n[COLMAP] Step 1/3: Feature extraction...")
            cmd_extract = [
                'colmap', 'feature_extractor',
                '--database_path', str(database_path),
                '--image_path', str(images_path),
                '--ImageReader.single_camera', '1',
                '--ImageReader.camera_model', camera_model,
                '--SiftExtraction.use_gpu', use_gpu_flag
            ]
            
            result = subprocess.run(cmd_extract, check=True, capture_output=True, text=True)
            print("✓ Feature extraction completed")
            
            # Step 2: Feature matching
            print("\n[COLMAP] Step 2/3: Feature matching...")
            cmd_match = [
                'colmap', 'exhaustive_matcher',
                '--database_path', str(database_path),
                '--SiftMatching.use_gpu', use_gpu_flag
            ]
            
            result = subprocess.run(cmd_match, check=True, capture_output=True, text=True)
            print("✓ Feature matching completed")
        else:
            print("\n[COLMAP] Skipping feature extraction & matching")
        
        # Step 3: Mapper (bundle adjustment)
        print("\n[COLMAP] Step 3/3: Mapper (bundle adjustment)...")
        cmd_mapper = [
            'colmap', 'mapper',
            '--database_path', str(database_path),
            '--image_path', str(images_path),
            '--output_path', str(sparse_path),
            '--Mapper.ba_global_function_tolerance', '0.000001'
        ]
        
        result = subprocess.run(cmd_mapper, check=True, capture_output=True, text=True)
        print("✓ Mapper completed")
        
        # Verify output exists
        cameras_bin = sparse_0_path / 'cameras.bin'
        images_bin = sparse_0_path / 'images.bin'
        points3d_bin = sparse_0_path / 'points3D.bin'
        
        if not (cameras_bin.exists() and images_bin.exists() and points3d_bin.exists()):
            print("⚠ Warning: Some COLMAP output files missing")
            print(f"  cameras.bin: {cameras_bin.exists()}")
            print(f"  images.bin: {images_bin.exists()}")
            print(f"  points3D.bin: {points3d_bin.exists()}")
            return False
        
        print("\n✓ COLMAP pipeline completed successfully")
        print(f"  Output: {sparse_0_path}")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n✗ COLMAP failed with exit code {e.returncode}")
        print(f"Command: {' '.join(e.cmd)}")
        if e.stderr:
            print(f"Error: {e.stderr}")
        return False
        
    except FileNotFoundError:
        print("\n✗ COLMAP not found. Please install COLMAP:")
        print("  Ubuntu: sudo apt install colmap")
        print("  Conda: conda install -c conda-forge colmap")
        return False
        
    except Exception as e:
        print(f"\n✗ COLMAP error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def check_colmap_installation():
    """
    Kiểm tra COLMAP đã được cài đặt chưa
    
    Returns:
        True nếu COLMAP available
    """
    try:
        result = subprocess.run(
            ['colmap', '--version'],
            check=True,
            capture_output=True,
            text=True
        )
        print(f"✓ COLMAP found: {result.stdout.strip()}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("✗ COLMAP not found")
        return False


def convert_colmap_bin_to_txt(sparse_dir):
    """
    Convert COLMAP binary files → text files (để debug)
    
    Args:
        sparse_dir: Directory chứa cameras.bin, images.bin, points3D.bin
    
    Returns:
        True nếu thành công
    """
    sparse_path = Path(sparse_dir)
    
    try:
        print("\n[COLMAP] Converting binary → text...")
        
        cmd = [
            'colmap', 'model_converter',
            '--input_path', str(sparse_path),
            '--output_path', str(sparse_path),
            '--output_type', 'TXT'
        ]
        
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        print("✓ Conversion completed")
        
        return True
        
    except Exception as e:
        print(f"✗ Conversion failed: {e}")
        return False

