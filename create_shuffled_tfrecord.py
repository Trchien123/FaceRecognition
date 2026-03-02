import tensorflow as tf
import os 
import random
from argparse import ArgumentParser # use for parse CLI args
from tqdm import tqdm # use for progress bar
import sys


# Helper function to create tfrecord dataset
def _bytes_feature(value):
    """ 
    This function is used to convert Python bytes or Tensorflow eager 
    Tensor into bytes_list. 
    """
    if isinstance(value, type(tf.constant(0))):
        value = value.numpy()
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def _int64_feature(value):
    """Returns an int64_list from a bool / enum / int / uint."""
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))

def create_tf_example(image_path, label):
    """
    Create a tf.train.Example proto from (image_path, label).
    """
    try:
        # Read the image file as raw bytes
        with tf.io.gfile.GFile(image_path, 'rb') as fid:
            image_bytes = fid.read()
    except Exception as e:
        print(f"\nError reading file {image_path}: {e}", file=sys.stderr)
        return None

    # Build the feature dictionary
    feature = {
        'image': _bytes_feature(image_bytes),
        'label': _int64_feature(label)
    }

    # Create and return a tf.train.Example
    return tf.train.Example(features=tf.train.Features(feature=feature))

# Main Script
if __name__ == "__main__":
    parser = ArgumentParser(description="Create TFRecord from an image directory.")
    parser.add_argument("--input_dir", required=True, type=str,
                        help="Path to the dataset folder")
    parser.add_argument("--output_file", required=True, type=str,
                        help="Output TFRecord file name")
    parser.add_argument("--no_shuffle", action="store_true",
                        help="Use this flag to disable shuffling")
    args = parser.parse_args()

    print(f"Scanning directory: {args.input_dir}")

    # Scan all files and build label map
    
    all_data = []  # List to store tuples of (image_path, label)
    class_name_to_id = {}  # Mapping from folder name to integer ID
    current_id = 0

    try:
        # Sort to ensure consistent class-label mapping
        class_names = sorted(os.listdir(args.input_dir))
        if not class_names:
            print(f"Error: No class folders found in {args.input_dir}", file=sys.stderr)
            sys.exit(1)
    except FileNotFoundError:
        print(f"Error: Directory not found: {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(class_names)} class folders...")

    for class_name in tqdm(class_names, desc="Scanning classes"):
        class_dir = os.path.join(args.input_dir, class_name)
        
        if not os.path.isdir(class_dir):
            continue

        # Assign an integer ID to each class name
        if class_name not in class_name_to_id:
            class_name_to_id[class_name] = current_id
            current_id += 1
        
        label = class_name_to_id[class_name]

        # List all image files inside this class folder
        for image_name in os.listdir(class_dir):
            # Skip hidden files
            if image_name.startswith('.'):
                continue
                
            image_path = os.path.join(class_dir, image_name)
            if os.path.isfile(image_path):
                all_data.append((image_path, label))

    print(f"\nTotal images found: {len(all_data)}")
    print(f"Total number of classes: {current_id}")

    if not all_data:
        print(f"Error: No image files found in {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    # SHUFFLE dataset
    if not args.no_shuffle:
        print(f"\nShuffling {len(all_data)} samples...")
        random.shuffle(all_data)
        print("Shuffling completed!")
    else:
        print("\nSkipping shuffle (due to --no_shuffle flag).")

    # Write TFRecord file
    print(f"\nWriting TFRecord to: {args.output_file}")
    
    written_count = 0
    with tf.io.TFRecordWriter(args.output_file) as writer:
        # Iterate through dataset
        for image_path, label in tqdm(all_data, desc="Writing TFRecord"):
            tf_example = create_tf_example(image_path, label)
            if tf_example:
                writer.write(tf_example.SerializeToString())
                written_count += 1

    print(f"\nDone! Wrote {written_count} / {len(all_data)} samples to: {args.output_file}")