import os
from PIL import Image

# Project root (2 levels up from scripts/utils/)
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))


def convert_jpg_to_png(input_folder, output_folder):
    """
    Convert all JPEG images in the input folder to PNG format and save them
    in the output folder, preserving subdirectory structure.

    Args:
        input_folder (str): Path to the input folder containing images.
        output_folder (str): Path to the output folder where PNG images will be saved.
    """
    # Traverse the input folder recursively
    for root, _, files in os.walk(input_folder):
        for file in files:
            # Check if the file is a JPEG image
            if file.lower().endswith('.jpg') or file.lower().endswith('.jpeg'):
                input_file_path = os.path.join(root, file)

                # Create the corresponding output file path with '.png' extension
                relative_path = os.path.relpath(input_file_path, input_folder)
                output_file_path = os.path.join(output_folder, relative_path.rsplit('.', 1)[0] + '.png')

                # Create necessary directories in the output folder
                os.makedirs(os.path.dirname(output_file_path), exist_ok=True)

                try:
                    # Open the JPEG image and convert it to PNG
                    with Image.open(input_file_path) as img:
                        img.save(output_file_path, 'PNG')
                    print(f"Converted: {input_file_path} -> {output_file_path}")
                except Exception as e:
                    print(f"Failed to convert {input_file_path}: {e}")


if __name__ == "__main__":
    input_dir = os.path.join(ROOT_DIR, 'results')
    output_dir = os.path.join(ROOT_DIR, 'results', 'converted_png')
    convert_jpg_to_png(input_dir, output_dir)
    print(f"Conversion completed. PNG images saved in: {output_dir}")
