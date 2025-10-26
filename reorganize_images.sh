#!/bin/bash

# Script: Reorganize EXR images from camera-based to image-type-based structure
# Input:  origin/cam_XXXXX/*.exr
# Output: images/[image_name]/cam_XXXXX.exr

set -e  # Exit on error

# Define paths
ORIGIN_DIR="/media/nam/Data/Project/Gaussian Splatting/origin"
OUTPUT_DIR="/media/nam/Data/Project/Gaussian Splatting/images"

# Create output directory if not exists
mkdir -p "$OUTPUT_DIR"

echo "Starting image reorganization..."

# Loop through cameras (cam_00001 to cam_00010)
for cam_num in $(seq -f "%05g" 1 10); do
    cam_folder="cam_${cam_num}"
    cam_path="${ORIGIN_DIR}/${cam_folder}"
    
    # Check if camera folder exists
    if [ ! -d "$cam_path" ]; then
        echo "Warning: ${cam_folder} not found, skipping..."
        continue
    fi
    
    echo "Processing ${cam_folder}..."
    
    # Loop through all EXR files in camera folder
    for exr_file in "${cam_path}"/*.exr; do
        # Skip if no files found
        [ -e "$exr_file" ] || continue
        
        # Extract filename without extension (e.g., env_light_00001)
        filename=$(basename "$exr_file" .exr)
        
        # Create target directory for this image type
        target_dir="${OUTPUT_DIR}/${filename}"
        mkdir -p "$target_dir"
        
        # Copy file with new name (cam_XXXXX.exr)
        target_file="${target_dir}/${cam_folder}.exr"
        cp "$exr_file" "$target_file"
        
        echo "  ✓ ${filename}/${cam_folder}.exr"
    done
done

echo ""
echo "Reorganization complete!"
echo "Output directory: ${OUTPUT_DIR}"

