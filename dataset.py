"""This module provides the dataset parsing function to generate the training
and testing data."""

import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

# Model input
INPUT_HEIGHT = 112
INPUT_WIDTH = 112


def build_dataset(tfrecord_file,
                  batch_size,
                  one_hot_depth,
                  training=False,
                  buffer_size=4096):

    """Generate parsed TensorFlow dataset."""
    
    autotune = tf.data.AUTOTUNE

    def _parse_function(example):
        
        feature_description = {
            'image': tf.io.FixedLenFeature([], tf.string),
            'label': tf.io.FixedLenFeature([], tf.int64)
        }
        
        features = tf.io.parse_single_example(example, feature_description)
        
        # Decode the images to 3 channels
        image = tf.image.decode_jpeg(features['image'], channels=3)
        
        # Get the labels
        label = tf.one_hot(features['label'], depth=one_hot_depth, dtype=tf.float32)

        # 3. Data augmentation applied when training
        if training:
            image = tf.image.random_flip_left_right(image)
            # image = tf.image.random_brightness(image, max_delta=0.1)

        # 4. Resize the images
        image = tf.image.resize(image, [INPUT_HEIGHT, INPUT_WIDTH])
        
        # 5. Cast and Preprocess
        image = tf.cast(image, tf.float32)
        image = preprocess_input(image)  # Preprocessing for ResNet50
        
        return image, label

    # Start the pipeline
    dataset = tf.data.TFRecordDataset(tfrecord_file)

    # Repeat the training set when training
    if training:
        dataset = dataset.repeat()

    # Shuffle when training
    if training:
        dataset = dataset.shuffle(buffer_size)

    # Parse the dataset with the functions defined above
    dataset = dataset.map(_parse_function, num_parallel_calls=autotune)
    
    # Batch
    # drop_remainder=training:
    dataset = dataset.batch(batch_size, drop_remainder=training)
    
    # Prefetch to increase the training time
    dataset = dataset.prefetch(autotune)

    return dataset