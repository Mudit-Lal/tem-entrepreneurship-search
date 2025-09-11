import os
import argparse
from pydub import AudioSegment
import math
import shutil

def get_file_size_mb(file_path):
    """Get the file size in megabytes."""
    return os.path.getsize(file_path) / (1024 * 1024)

def compress_audio(input_path, output_path, target_size_mb=25):
    """Compress audio file to target size by reducing bitrate."""
    # Get original file size in MB
    original_size_mb = get_file_size_mb(input_path)
    
    if original_size_mb <= target_size_mb:
        # If already under target size, just copy the file
        shutil.copy2(input_path, output_path)
        return False, original_size_mb, original_size_mb
    
    # Calculate required compression ratio
    compression_ratio = target_size_mb / original_size_mb
    
    # Load audio file
    audio = AudioSegment.from_mp3(input_path)
    
    # Get original bitrate (estimated)
    original_bitrate = (original_size_mb * 8 * 1024) / (audio.duration_seconds)
    
    # Calculate new bitrate (apply 0.9 factor for overhead)
    new_bitrate = int(original_bitrate * compression_ratio * 0.9)
    
    # Ensure bitrate is reasonable (min 32 kbps, max 320 kbps)
    new_bitrate = max(32, min(new_bitrate, 320))
    
    # Export with new bitrate
    audio.export(output_path, format="mp3", bitrate=f"{new_bitrate}k")
    
    # Check new file size
    new_size_mb = get_file_size_mb(output_path)
    
    return True, original_size_mb, new_size_mb

def process_folder(input_folder, output_folder, target_size_mb=25):
    """Process all mp3 files in the input folder."""
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    total_files = 0
    compressed_files = 0
    savings = 0
    
    for filename in os.listdir(input_folder):
        if filename.lower().endswith('.mp3'):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)
            
            # Only process if file is larger than target size
            if get_file_size_mb(input_path) > target_size_mb:
                was_compressed, original_size, new_size = compress_audio(
                    input_path, output_path, target_size_mb
                )
                
                total_files += 1
                if was_compressed:
                    compressed_files += 1
                    savings += (original_size - new_size)
                    print(f"Compressed {filename}: {original_size:.2f}MB → {new_size:.2f}MB")
            else:
                # Just copy the file
                shutil.copy2(input_path, output_path)
                total_files += 1
                print(f"Copied {filename}: Already under {target_size_mb}MB")
    
    print(f"\nProcessed {total_files} files")
    print(f"Compressed {compressed_files} files")
    print(f"Total space saved: {savings:.2f}MB")

def main():
    # Use "input" folder in the current directory
    input_folder = os.path.join(os.getcwd(), "input")
    output_folder = os.path.join(os.getcwd(), "input_compressed")
    
    # Check if input folder exists
    if not os.path.exists(input_folder):
        print(f"Error: The 'input' folder does not exist in the current directory ({os.getcwd()})")
        print("Please create an 'input' folder and add your MP3 files to it.")
        return
        
    process_folder(input_folder, output_folder)

if __name__ == "__main__":
    main()