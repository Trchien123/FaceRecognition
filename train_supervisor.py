"""Training supervisor for Keras 3, with validation and Class Weighting."""
import os
import tensorflow as tf
from tqdm import tqdm
import gc 
import datetime


class TrainingSupervisor:
    """A training supervisor that organizes and monitors the training process,
    including validation and class weighting."""

    def __init__(self, model, optimizer, loss,
                 dataset,
                 dataset_val,
                 training_dir,
                 num_classes=4000, 
                 class_weight_dict=None, 
                 save_freq=1000,
                 monitor='val_accuracy',
                 mode='max',
                 name='model',
                 lr_patience=2,
                 lr_factor=0.5,
                 min_lr=1e-6
                 ):
        super().__init__()

        # Track training objects
        self.model = model
        self.optimizer = optimizer
        self.loss_fun = loss
        
        self.dataset = dataset
        self.dataset_val = dataset_val
        self.save_freq = save_freq
        self.mode = mode
        self.num_classes = num_classes
        
        # Learning rate scheduler
        self.lr_patience = lr_patience
        self.lr_factor = lr_factor
        self.min_lr = min_lr

        # Class Weights
        if class_weight_dict:
            weights = [class_weight_dict[i] for i in sorted(class_weight_dict.keys())]
            self.class_weights = tf.constant(weights, dtype=tf.float32)
            print("INFO: Class weights loaded.")
        else:
            self.class_weights = None
            print("INFO: No class weights provided. Training with uniform weights.")

        # Metrics
        self.train_metrics = {
            'accuracy': tf.keras.metrics.CategoricalAccuracy(name='train_accuracy'),
            'loss': tf.keras.metrics.Mean(name="train_loss_mean"),
        }
        self.val_metrics = {
            'accuracy': tf.keras.metrics.CategoricalAccuracy(name='val_accuracy'),
            'loss': tf.keras.metrics.Mean(name="val_loss_mean"),
        }
        self.monitor_name = monitor

        # Training schedule
        self.schedule = {
            'step': tf.Variable(0, trainable=False, dtype=tf.int64),
            'epoch': tf.Variable(1, trainable=False, dtype=tf.int64),
            'monitor_value': tf.Variable(-float('inf') if mode == 'max' else float('inf'), trainable=False, dtype=tf.float32),
            'patience_counter': tf.Variable(0, trainable=False, dtype=tf.int64)
        }

        # Checkpoint
        self.checkpoint = tf.train.Checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            schedule=self.schedule
        )

        # Checkpoint managers
        self.manager = tf.train.CheckpointManager(
            self.checkpoint,
            os.path.join(training_dir, 'checkpoints', name),
            max_to_keep=2
        )
        # Model scout to save the best model
        self.scout = tf.train.CheckpointManager(
            self.checkpoint,
            os.path.join(training_dir, 'model_scout', name),
            max_to_keep=1
        )

        # TensorBoard writer
        self.clerk = tf.summary.create_file_writer(
            os.path.join(training_dir, 'logs', name)
        )

    @tf.function
    def _train_step(self, x_batch, y_batch):
        """One training step with class weighting."""
        with tf.GradientTape() as tape:
            logits = self.model(x_batch, training=True)
            per_sample_loss = self.loss_fun(y_batch, logits)
            
            # CLASS WEIGHT
            if self.class_weights is not None:
                labels_indices = tf.argmax(y_batch, axis=1)
                sample_weights = tf.gather(self.class_weights, labels_indices)
                per_sample_loss = per_sample_loss * sample_weights

            loss = tf.nn.compute_average_loss(per_sample_loss) + sum(self.model.losses)

        grads = tape.gradient(loss, self.model.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_weights))
        return logits, loss

    @tf.function
    def _val_step(self, x_batch, y_batch):
        """One validation step."""
        logits = self.model(x_batch, training=False)
        per_sample_loss = self.loss_fun(y_batch, logits)
        loss = tf.nn.compute_average_loss(per_sample_loss) + sum(self.model.losses)
        return logits, loss
    
    @tf.function
    def _update_train_metrics(self, labels, logits, loss):
        """Update training metrics."""
        self.train_metrics['loss'].update_state(loss)
        predictions = tf.nn.softmax(logits) 
        self.train_metrics['accuracy'].update_state(labels, predictions)

    @tf.function
    def _update_val_metrics(self, labels, logits, loss):
        """Update validation metrics."""
        self.val_metrics['loss'].update_state(loss)
        predictions = tf.nn.softmax(logits)
        self.val_metrics['accuracy'].update_state(labels, predictions)

    def _reset_train_metrics(self):
        for metric in self.train_metrics.values():
            metric.reset_state()

    def _reset_val_metrics(self):
        for metric in self.val_metrics.values():
            metric.reset_state()

    def _get_current_lr(self):
        """Get the current learning rate."""
        lr = self.optimizer.learning_rate
        if isinstance(lr, tf.keras.optimizers.schedules.LearningRateSchedule):
            return float(lr(self.schedule['step']))
        if isinstance(lr, tf.Variable):
             return float(lr.numpy())
        return float(lr) # Fallback

    def _log_train_to_tensorboard(self):
        """Log ONLY training metrics (used mid-epoch)."""
        current_step = int(self.schedule['step'])
        lr = self._get_current_lr()
        
        with self.clerk.as_default():
            tf.summary.scalar("train/loss_step", self.train_metrics['loss'].result(), step=current_step)
            tf.summary.scalar("train/accuracy_step", self.train_metrics['accuracy'].result(), step=current_step)
            tf.summary.scalar("learning_rate", lr, step=current_step)
        
        print(f"\nStep {current_step}: Train Acc={float(self.train_metrics['accuracy'].result()):.4f}, "
              f"Loss={float(self.train_metrics['loss'].result()):.2f}, LR={lr:.6f}")
        
        self._reset_train_metrics()

    def _log_epoch_to_tensorboard(self):
        """Log ALL epoch metrics (used at end of epoch)."""
        current_step = int(self.schedule['step'])
        current_epoch = int(self.schedule['epoch'])
        lr = self._get_current_lr()

        train_loss = self.train_metrics['loss'].result()
        train_acc = self.train_metrics['accuracy'].result()

        with self.clerk.as_default():
            tf.summary.scalar("epoch_train/loss", train_loss, step=current_epoch)
            tf.summary.scalar("epoch_train/accuracy", train_acc, step=current_epoch)
            tf.summary.scalar("epoch/learning_rate", lr, step=current_epoch) 

            print(f"\n--- Epoch {current_epoch} Summary ---")
            print(f"  Train: Acc={float(train_acc):.4f}, Loss={float(train_loss):.2f}")

            if self.dataset_val is not None:
                val_loss = self.val_metrics['loss'].result()
                val_acc = self.val_metrics['accuracy'].result()
                
                tf.summary.scalar("epoch_val/loss", val_loss, step=current_epoch)
                tf.summary.scalar("epoch_val/accuracy", val_acc, step=current_epoch)
                print(f"  Val:   Acc={float(val_acc):.4f}, Loss={float(val_loss):.2f}")
            
            print(f"  LR={lr:.6f}, Global Step={current_step}")

    def _checkpoint_best(self):
        """Save 'scout' (best) checkpoint and check for LR reduction."""
        
        # Check whether the model is better
        if self.monitor_name.startswith('val_'):
            metric_key = self.monitor_name[4:] 
            if self.dataset_val is None:
                print("WARNING: Cannot monitor validation metric, no dataset provided. Skipping best model save.")
                return
            current = float(self.val_metrics[metric_key].result())
        else:
            metric_key = self.monitor_name
            current = float(self.train_metrics[metric_key].result())

        previous = self.schedule['monitor_value'].numpy()
        
        improved = (current < previous and self.mode == 'min') or \
                   (current > previous and self.mode == 'max')

        if improved:
            print(f"Monitor metric '{self.monitor_name}' improved from {previous:.4f} to {current:.4f}.")
            self.schedule['monitor_value'].assign(current)
            best_model_path = self.scout.save()
            print(f"Best model saved: {best_model_path}")
            
            # If the model is better, reset the patience counter
            self.schedule['patience_counter'].assign(0)
        else:
            print(f"Monitor metric '{self.monitor_name}' did not improve: {previous:.4f} (best) vs {current:.4f} (current).")
            
            # If the model is not better, increase the patience counter
            self.schedule['patience_counter'].assign_add(1)
            print(f"Patience counter: {self.schedule['patience_counter'].numpy()} / {self.lr_patience}")

        # Auto reduce learning rate when patience counter exceeds the threshold
        if self.schedule['patience_counter'] >= self.lr_patience:
            # Get the current learning rate
            old_lr = self.optimizer.learning_rate.numpy() 
            
            if old_lr > self.min_lr:
                # Calculate the new learning_rate
                new_lr = old_lr * self.lr_factor
                if new_lr < self.min_lr:
                    new_lr = self.min_lr
                
                print(f"\n{'='*50}")
                print(f"Validation metric did not improve for {self.lr_patience} epochs.")
                print(f"Reducing learning rate from {old_lr:.6f} to {new_lr:.6f}")
                print(f"{'='*50}\n")
                
                # Assign new learning rate for the optimizer
                self.optimizer.learning_rate.assign(new_lr)
                # Reset the patience counter
                self.schedule['patience_counter'].assign(0)
            else:
                print(f"Learning rate already at minimum ({self.min_lr}). Not reducing.")
                # Reset the patience counter
                self.schedule['patience_counter'].assign(0)

    def train(self, epochs, steps_per_epoch):
        """Train the model."""
        initial_epoch = self.schedule['epoch'].numpy()
        
        # Making sure that optimizer's LR is a tf.Variable, which can be assigned values
        if not isinstance(self.optimizer.learning_rate, tf.Variable):
             current_lr_float = self._get_current_lr()
             self.optimizer.learning_rate = tf.Variable(current_lr_float)
             print(f"Converted LR to tf.Variable with value: {current_lr_float}")


        print(f"Resume training from epoch: {initial_epoch}")

        for epoch in range(initial_epoch, epochs + 1):
            print(f"\nEpoch {epoch}/{epochs}")
            
            current_global_step = self.schedule['step'].numpy()
            steps_done_in_epoch = current_global_step - ((epoch - 1) * steps_per_epoch)
            
            progress_bar = tqdm(total=steps_per_epoch, initial=steps_done_in_epoch, ascii="->", colour='#1cd41c')
            
            self._reset_train_metrics() 
            
            data_iterator = iter(self.dataset) 

            for step in range(steps_done_in_epoch, steps_per_epoch):
                x_batch, y_batch = next(data_iterator)
                logits, loss = self._train_step(x_batch, y_batch)
                self._update_train_metrics(y_batch, logits, loss)
                self.schedule['step'].assign_add(1)
                current_step = int(self.schedule['step'])

                progress_bar.update(1)
                progress_bar.set_postfix({
                    "loss": f"{self.train_metrics['loss'].result().numpy():.2f}",
                    "acc": f"{self.train_metrics['accuracy'].result().numpy():.3f}",
                })

                if current_step % self.save_freq == 0 and step > 0:
                    self._log_train_to_tensorboard()
                    # Save checkpoints not scout
                    ckpt_path = self.manager.save()
                    print(f"Checkpoint saved at global step: {current_step}, file: {ckpt_path}")
            
            progress_bar.close()

            if self.dataset_val is not None:
                print("Running validation...")
                self._reset_val_metrics()
                val_progress = tqdm(self.dataset_val, desc="Validation", ascii="->", colour='#6666ff', leave=False)
                
                for x_val, y_val in val_progress:
                    val_logits, val_loss = self._val_step(x_val, y_val)
                    self._update_val_metrics(y_val, val_logits, val_loss)
            
            self._log_epoch_to_tensorboard() 
            self._checkpoint_best() # <--- Logic giảm LR giờ nằm trong hàm này
            
            print("Cleaning up memory...")
            gc.collect() 
            
            self.schedule['epoch'].assign_add(1) 

        print(f"Training accomplished at epoch {epochs}")

    # Function to restore the model
    def restore(self, weights_only=False, from_scout=False):
        latest_checkpoint = self.scout.latest_checkpoint if from_scout else self.manager.latest_checkpoint
        if not latest_checkpoint:
            print("WARNING: Checkpoint not found. Model will be initialized from scratch.")
            return

        if weights_only:
            # Restore only the embedding_model part (for export compatibility)
            checkpoint = tf.train.Checkpoint(embedding_model=self.model.get_layer('embedding_model'))
            status = checkpoint.restore(latest_checkpoint)
        else:
            status = self.checkpoint.restore(latest_checkpoint)
        
        status.expect_partial()
        print(f"Checkpoint restored: {latest_checkpoint}")
        
        # Make sure learning rate is got from checkpoints
        if not weights_only:
            # When restore, optimizer.learning_rate could be a float
            # Change to tf.Variable so it could be assigned later
            try:
                # Get learning rate if it is a tf.Variable
                current_lr = self.optimizer.learning_rate.numpy()
            except AttributeError:
                # If it is a float, take it
                current_lr = self.optimizer.learning_rate
                if callable(current_lr):
                    current_lr = current_lr(self.schedule['step'])

            self.optimizer.learning_rate = tf.Variable(float(current_lr), dtype=tf.float32)
            print(f"Learning rate restored and set as tf.Variable: {current_lr}")
    
    # Function to export the moedel
    def export(self, embedding_model, export_dir):
        """
        Save the embedding model for further usage
        """
        # Creat the path file with Keras
        export_path = os.path.join(export_dir, f"embedding_model_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.keras")
        os.makedirs(export_dir, exist_ok=True)

        print(f"\nExporting trained embedding model to: {export_path}")
        try:
            embedding_model.save(export_path)
            print("Model exported successfully.")
        except Exception as e:
            print(f"Error when exporting model: {e}")

    # Function to override the current training checkpoints and start again
    def override(self, step=None, epoch=None, monitor_value=None):
        """Override training schedule."""
        if step is not None: self.schedule['step'].assign(step)
        if epoch is not None: self.schedule['epoch'].assign(epoch)
        if monitor_value is not None: self.schedule['monitor_value'].assign(monitor_value)