"""
ArcFace Face Classification Training using ResNet50 backbone.
Đã sửa đổi để hỗ trợ giảm RAM và loại bỏ AUC.
Thêm cờ --cropped để thay đổi tên thư mục xuất (export directory).
"""

import os
import tensorflow as tf
from tensorflow import keras
from argparse import ArgumentParser
import numpy as np
from sklearn.utils import class_weight
from tqdm import tqdm
import gc

# Import necessary Classes and functions from other files
from losses import ArcLoss
from network import ArcLayer, L2Normalization
from train_supervisor import TrainingSupervisor
from dataset import build_dataset


# Function to calculate the labels and get the class weigths
def get_class_weights(tfrecord_file, num_classes):
    print(f"🔹 Counting labels from {tfrecord_file} for class weighting...")
    
    # Parse function to get the labels
    feature_description = {
        'image': tf.io.FixedLenFeature([], tf.string),
        'label': tf.io.FixedLenFeature([], tf.int64)
    }
    def _parse_label_only(example):
        features = tf.io.parse_single_example(example, feature_description)
        return features['label']

    # Create a dataset for counting only
    dataset = tf.data.TFRecordDataset(tfrecord_file)
    dataset = dataset.map(_parse_label_only, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Counting the labels
    labels = []
    for label in tqdm(dataset, desc="Counting labels"):
        labels.append(label.numpy())
    
    labels = np.array(labels)
    
    # Calculate the class weights
    weights = class_weight.compute_class_weight(
        class_weight='balanced',
        classes=np.arange(num_classes),
        y=labels
    )
    
    # Changing from array into dictionary
    weight_dict = {i: weights[i] for i in range(num_classes)}
    
    print(f"Class weights calculated. (Min: {np.min(weights):.2f}, Max: {np.max(weights):.2f})")
    return weight_dict

# Initialize Argument Parser
parser = ArgumentParser()
parser.add_argument("--train_tfrecord", required=True, type=str,
                     help="Path to training TFRecord file.")
parser.add_argument("--val_tfrecord", default=None, type=str,
                     help="Path to validation TFRecord file.")
parser.add_argument("--epochs", default=50, type=int)
parser.add_argument("--batch_size", default=128, type=int)
parser.add_argument("--export_only", action="store_true")
parser.add_argument("--restore_weights_only", action="store_true")
parser.add_argument("--override", action="store_true")
parser.add_argument("--no_class_weight", action="store_true",
                     help="Turn off class weights.")
parser.add_argument("--cropped", action="store_true",
                     help="Add _crop into the folder")

args = parser.parse_args()

if __name__ == "__main__":
    
    # Configuration
    name = "arcface_resnet50"
    input_shape = (112, 112, 3)
    embedding_size = 512
    num_ids = 4000 
    num_examples = 380638 
    training_dir = os.getcwd()
    frequency = 1000 
    regularizer = keras.regularizers.L2(5e-4)

    # Adding _crop into the folder training with cropped dataset
    if args.cropped:
        name += "_crop"
        print(f"Training mode: CROPPED. Model name set to: {name}")
    
    export_dir = os.path.join(training_dir, "exported", name) 
    os.makedirs(export_dir, exist_ok=True)

    class_weights = None
    if not args.no_class_weight:
        class_weights = get_class_weights(args.train_tfrecord, num_ids)
    
    print("Cleaning up memory after calculating class weights...")
    gc.collect() 
    
    # Build Base Model (ResNet50)
    print("Building ResNet50 backbone...")
    base_model = keras.applications.ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        pooling="avg"
    )
    x = base_model.output
    x = keras.layers.Dropout(0.4)(x)
    embedding_output = keras.layers.Dense(
        embedding_size, kernel_regularizer=regularizer, name="embedding"
    )(x)
    base_model = keras.Model(base_model.input, embedding_output, name="embedding_model")

    # Build Training Model (ArcFace)
    print("Building ArcFace training model...")
    model = keras.Sequential([
        keras.Input(input_shape),
        base_model,
        L2Normalization(),
        ArcLayer(num_ids)
    ], name="training_model")

    loss_fun = ArcLoss()
    model.summary()

    # Optimizer
    optimizer = keras.optimizers.Adam(learning_rate=0.001, amsgrad=True, epsilon=0.001)

    # Dataset
    print("Loading datasets...")
    # buffer_size
    dataset_train = build_dataset(
        args.train_tfrecord,
        batch_size=args.batch_size,
        one_hot_depth=num_ids,
        training=True,
        buffer_size=4096
    ).repeat()

    dataset_val = None
    if args.val_tfrecord:
        dataset_val = build_dataset(
            args.val_tfrecord,
            batch_size=args.batch_size,
            one_hot_depth=num_ids,
            training=False,
            buffer_size=4096
        )

    # Training Supervisor
    supervisor = TrainingSupervisor(
        model=model,
        optimizer=optimizer,
        loss=loss_fun,
        dataset=dataset_train,
        dataset_val=dataset_val,
        class_weight_dict=class_weights, 
        training_dir=training_dir,
        save_freq=frequency,
        monitor='val_accuracy',
        mode='max',
        name=name
    )

    # Export-only or Restore
    if args.export_only:
        print("Exporting best model only...")
        supervisor.restore(weights_only=args.restore_weights_only, from_scout=True) 
        supervisor.export(base_model, export_dir)
        quit()

    supervisor.restore(args.restore_weights_only, from_scout=False) 

    if args.override:
        supervisor.override(0, 1)
        print("Training overridden by user.")

    # Training
    print("Starting training...")
    steps_per_epoch = num_examples // args.batch_size
    supervisor.train(args.epochs, steps_per_epoch)

    # Export Embedding Model
    print("Training finished. Restoring best model for export...")
    supervisor.restore(weights_only=True, from_scout=True)
    supervisor.export(base_model, export_dir)
    print("Training completed and best model exported.")