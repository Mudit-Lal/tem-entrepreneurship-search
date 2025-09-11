import os
import glob
from pathlib import Path
from openai import OpenAI

def create_directory(directory):
    """Create a directory if it doesn't exist"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        print(f"Created directory: {directory}")

def main():
    # Create directories if they don't exist
    input_dir = os.path.join(os.path.dirname(__file__), 'input_compressed')
    output_dir = os.path.join(os.path.dirname(__file__), 'transcript')
    create_directory(input_dir)
    create_directory(output_dir)
    
    # Initialize OpenAI client
    print("Initializing OpenAI client...")
    client = OpenAI()
    print("Client initialized successfully.")
    
    # Get all audio files from input directory
    audio_extensions = ['.mp3', '.wav', '.m4a', '.ogg', '.flac']
    audio_files = []
    
    for ext in audio_extensions:
        audio_files.extend(glob.glob(os.path.join(input_dir, f"*{ext}")))
    
    print(f"Found {len(audio_files)} audio files to process.")
    
    # Process each audio file
    for audio_file in audio_files:
        file_name = Path(audio_file).stem
        output_file = os.path.join(output_dir, f"{file_name}.srt")
        
        print(f"Processing: {audio_file}")
        
        try:
            # Open audio file
            with open(audio_file, "rb") as audio_data:
                # Transcribe audio using OpenAI API
                transcription = client.audio.transcriptions.create(
                    model="whisper-1",  # Use the appropriate model
                    file=audio_data,
                    response_format="srt"
                )
            
            # Save SRT file
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(transcription)
                
            print(f"Transcription saved to: {output_file}")
            
        except Exception as e:
            print(f"Error processing {audio_file}: {e}")
    
    print("All files processed.")

if __name__ == "__main__":
    main()
