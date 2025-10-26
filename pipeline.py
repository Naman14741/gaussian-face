#!/usr/bin/env python3
"""
Pipeline tự động cho 3D Gaussian Splatting từ images
Hỗ trợ: EXR (HDR) và PNG/JPG (LDR)
Luồng: Image Processing → COLMAP → Face Segmentation → Training
"""

import os
import sys
import argparse
import shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import time

# Add utils to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'utils'))

from utils.image_utils import detect_image_format, convert_exr_to_png_batch, copy_standard_images
from utils.colmap_utils import run_colmap_pipeline
from utils.segmentation import run_face_segmentation


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Automated 3D Gaussian Splatting Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # EXR input với segmentation
  python pipeline.py --input images/env_light_00001 --output results/env_light_00001 --use-segmentation
  
  # PNG input không segmentation
  python pipeline.py --input images/png_data --output results/png_model --no-segmentation
  
  # Custom COLMAP settings
  python pipeline.py --input data --output out --colmap-camera PINHOLE --skip-colmap-matching
        """
    )
    
    # I/O paths
    parser.add_argument('--input', '-i', required=True, type=str,
                        help='Input folder chứa images (EXR/PNG/JPG)')
    parser.add_argument('--output', '-o', required=True, type=str,
                        help='Output folder cho Gaussian Splatting model')
    parser.add_argument('--temp-dir', default='temp_processing', type=str,
                        help='Temporary folder cho intermediate results')
    
    # Segmentation
    parser.add_argument('--use-segmentation', action='store_true', default=True,
                        help='Sử dụng face segmentation (default: True)')
    parser.add_argument('--no-segmentation', action='store_false', dest='use_segmentation',
                        help='Không sử dụng segmentation')
    parser.add_argument('--segmentation-model', default='gaussian-splatting/model/resnet34.pt',
                        help='Path đến ResNet34 segmentation model')
    
    # COLMAP settings
    parser.add_argument('--colmap-camera', default='OPENCV', 
                        choices=['OPENCV', 'PINHOLE', 'SIMPLE_PINHOLE'],
                        help='COLMAP camera model')
    parser.add_argument('--skip-colmap-matching', action='store_true',
                        help='Skip COLMAP matching (nếu đã có database)')
    parser.add_argument('--no-gpu', action='store_true',
                        help='Không sử dụng GPU cho COLMAP')
    
    # Training settings
    parser.add_argument('--train-iterations', default=30000, type=int,
                        help='Số iterations cho training')
    parser.add_argument('--train-script', 
                        default='gaussian-splatting/train.py',
                        help='Path đến train.py script')
    parser.add_argument('--sh-degree', default=3, type=int,
                        help='Spherical harmonics degree')
    parser.add_argument('--white-background', action='store_true',
                        help='Sử dụng white background (mặc định: black)')
    
    # Processing options
    parser.add_argument('--num-workers', default=4, type=int,
                        help='Số workers cho parallel processing')
    parser.add_argument('--skip-colmap', action='store_true',
                        help='Skip COLMAP (nếu đã có sparse reconstruction)')
    parser.add_argument('--skip-training', action='store_true',
                        help='Skip training (chỉ chạy preprocessing)')
    parser.add_argument('--cleanup', action='store_true',
                        help='Xóa temp directory sau khi hoàn thành')
    
    return parser.parse_args()


def setup_directories(args):
    """Tạo các thư mục cần thiết"""
    dirs = {
        'temp': Path(args.temp_dir),
        'colmap': Path(args.temp_dir) / 'colmap',
        'colmap_images': Path(args.temp_dir) / 'colmap' / 'images',
        'colmap_sparse': Path(args.temp_dir) / 'colmap' / 'sparse' / '0',
        'masks': Path(args.temp_dir) / 'face_masks',
        'output': Path(args.output)
    }
    
    for name, path in dirs.items():
        path.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {path}")
    
    return dirs


def process_images_pipeline(args, dirs, image_format):
    """
    Main pipeline: song song COLMAP và Segmentation
    """
    input_path = Path(args.input)
    results = {'colmap': None, 'segmentation': None}
    errors = []
    
    print("\n" + "="*80)
    print("BẮT ĐẦU PIPELINE XỬ LÝ SONG SONG")
    print("="*80)
    
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {}
        
        # LUỒNG 1: COLMAP Pipeline
        if not args.skip_colmap:
            print("\n[Thread 1] Khởi chạy COLMAP pipeline...")
            future_colmap = executor.submit(
                run_colmap_thread,
                input_path, dirs, image_format, args
            )
            futures['colmap'] = future_colmap
        else:
            print("\n[Thread 1] SKIP COLMAP (--skip-colmap enabled)")
            results['colmap'] = True
        
        # LUỒNG 2: Face Segmentation
        if args.use_segmentation:
            print("\n[Thread 2] Khởi chạy Face Segmentation...")
            future_seg = executor.submit(
                run_segmentation_thread,
                input_path, dirs, image_format, args
            )
            futures['segmentation'] = future_seg
        else:
            print("\n[Thread 2] SKIP Segmentation (--no-segmentation)")
            results['segmentation'] = True
        
        # Đợi cả 2 threads hoàn thành
        for name, future in futures.items():
            try:
                result = future.result()
                results[name] = result
                print(f"\n✓ [{name.upper()}] Thread hoàn thành: {result}")
            except Exception as e:
                error_msg = f"[{name.upper()}] Error: {str(e)}"
                print(f"\n✗ {error_msg}")
                errors.append(error_msg)
    
    print("\n" + "="*80)
    print("KẾT QUẢ PIPELINE")
    print("="*80)
    for name, result in results.items():
        status = "✓ SUCCESS" if result else "✗ FAILED"
        print(f"{status}: {name.upper()}")
    
    if errors:
        print("\n⚠ ERRORS:")
        for err in errors:
            print(f"  - {err}")
        # Không raise exception, tiếp tục với training nếu COLMAP thành công
    
    return results['colmap'] is not False  # Chỉ cần COLMAP thành công


def run_colmap_thread(input_path, dirs, image_format, args):
    """Thread 1: Image conversion (nếu EXR) + COLMAP"""
    try:
        start_time = time.time()
        
        # Step 1: Convert/Copy images
        if image_format == 'exr':
            print("[COLMAP Thread] Converting EXR → PNG...")
            exr_files = sorted(input_path.glob('*.exr')) + sorted(input_path.glob('*.EXR'))
            if not exr_files:
                raise ValueError(f"Không tìm thấy file EXR trong {input_path}")
            
            num_converted = convert_exr_to_png_batch(
                exr_files, 
                dirs['colmap_images'],
                num_workers=args.num_workers
            )
            print(f"[COLMAP Thread] ✓ Converted {num_converted} EXR files")
        else:
            print("[COLMAP Thread] Copying standard images...")
            num_copied = copy_standard_images(input_path, dirs['colmap_images'])
            print(f"[COLMAP Thread] ✓ Copied {num_copied} files")
        
        # Step 2: Run COLMAP
        print("[COLMAP Thread] Running COLMAP reconstruction...")
        success = run_colmap_pipeline(
            images_dir=dirs['colmap_images'],
            output_dir=dirs['colmap'],
            camera_model=args.colmap_camera,
            use_gpu=not args.no_gpu,
            skip_matching=args.skip_colmap_matching
        )
        
        elapsed = time.time() - start_time
        print(f"[COLMAP Thread] ✓ Completed in {elapsed:.1f}s")
        
        return success
        
    except Exception as e:
        print(f"[COLMAP Thread] ✗ Exception: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def run_segmentation_thread(input_path, dirs, image_format, args):
    """Thread 2: Face Segmentation"""
    try:
        start_time = time.time()
        
        # Kiểm tra model exists
        model_path = Path(args.segmentation_model)
        if not model_path.exists():
            print(f"[SEG Thread] ⚠ Model not found: {model_path}")
            print("[SEG Thread] Skipping segmentation...")
            return None
        
        print("[SEG Thread] Running face segmentation...")
        
        # Đọc images từ input (EXR hoặc standard)
        if image_format == 'exr':
            image_files = sorted(input_path.glob('*.exr')) + sorted(input_path.glob('*.EXR'))
        else:
            patterns = ['*.png', '*.jpg', '*.jpeg', '*.PNG', '*.JPG', '*.JPEG']
            image_files = []
            for pattern in patterns:
                image_files.extend(input_path.glob(pattern))
            image_files = sorted(image_files)
        
        if not image_files:
            raise ValueError(f"Không tìm thấy images trong {input_path}")
        
        # Run segmentation
        num_masks = run_face_segmentation(
            image_paths=image_files,
            model_path=model_path,
            output_dir=dirs['masks'],
            image_format=image_format
        )
        
        elapsed = time.time() - start_time
        print(f"[SEG Thread] ✓ Generated {num_masks} masks in {elapsed:.1f}s")
        
        return True
        
    except Exception as e:
        print(f"[SEG Thread] ✗ Exception: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def train_gaussian_splatting(args, dirs):
    """
    Chạy gaussian splatting training với train.py
    """
    print("\n" + "="*80)
    print("TRAINING 3D GAUSSIAN SPLATTING")
    print("="*80)
    
    train_script = Path(args.train_script)
    if not train_script.exists():
        raise FileNotFoundError(f"train.py not found: {train_script}")
    
    # Build command
    cmd = [
        sys.executable,
        str(train_script),
        '--source_path', str(dirs['colmap']),
        '--model_path', str(dirs['output']),
        '--iterations', str(args.train_iterations),
        '--sh_degree', str(args.sh_degree)
    ]
    
    if args.white_background:
        cmd.append('--white_background')
    
    print(f"\n▶ Command: {' '.join(cmd)}\n")
    
    # Run training
    try:
        result = subprocess.run(
            cmd,
            check=True,
            stdout=sys.stdout,
            stderr=sys.stderr
        )
        
        print("\n" + "="*80)
        print("✓ TRAINING HOÀN THÀNH")
        print("="*80)
        print(f"Model saved to: {dirs['output']}")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Training failed with exit code {e.returncode}")
        return False


def cleanup_temp_files(temp_dir):
    """Xóa temporary directory"""
    try:
        shutil.rmtree(temp_dir)
        print(f"✓ Cleaned up: {temp_dir}")
    except Exception as e:
        print(f"⚠ Cleanup warning: {e}")


def main():
    """Main pipeline execution"""
    args = parse_args()
    
    print("\n" + "="*80)
    print("3D GAUSSIAN SPLATTING AUTOMATED PIPELINE")
    print("="*80)
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print(f"Temp:   {args.temp_dir}")
    print("="*80)
    
    # Validate input
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    
    # Detect image format
    image_format = detect_image_format(input_path)
    print(f"\n✓ Detected image format: {image_format.upper()}")
    
    # Setup directories
    dirs = setup_directories(args)
    
    # Run processing pipeline (song song COLMAP + Segmentation)
    success = process_images_pipeline(args, dirs, image_format)
    
    if not success:
        print("\n✗ Pipeline failed. Aborting...")
        sys.exit(1)
    
    # Run training
    if not args.skip_training:
        train_success = train_gaussian_splatting(args, dirs)
        if not train_success:
            print("\n✗ Training failed")
            sys.exit(1)
    else:
        print("\n⊘ SKIP Training (--skip-training enabled)")
    
    # Cleanup
    if args.cleanup:
        cleanup_temp_files(args.temp_dir)
    
    print("\n" + "="*80)
    print("✓✓✓ PIPELINE HOÀN THÀNH ✓✓✓")
    print("="*80)
    print(f"Output model: {args.output}")
    if args.use_segmentation:
        print(f"Face masks:   {dirs['masks']}")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()

