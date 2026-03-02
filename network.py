import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50

class L2Normalization(layers.Layer):
    """L2 normalize embeddings for ArcFace."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def call(self, inputs):
        return tf.nn.l2_normalize(inputs, axis=1)

    def get_config(self):
        return super().get_config()


class ArcLayer(layers.Layer):
    """ArcFace layer with normalized weights."""
    def __init__(self, num_classes, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes

    def build(self, input_shape):
        self.kernel = self.add_weight(
            name="kernel",
            shape=(input_shape[-1], self.num_classes),
            initializer="he_normal",
            trainable=True
        )
        super().build(input_shape)

    def call(self, inputs):
        weights = tf.nn.l2_normalize(self.kernel, axis=0)
        return tf.matmul(inputs, weights)

    def get_config(self):
        config = super().get_config()
        config.update({"num_classes": self.num_classes})
        return config


def resnet50_backbone(input_shape=(112, 112, 3), embedding_size=512):
    """
    Build a ResNet50 backbone for face embeddings.

    Args:
        input_shape: input image shape
        embedding_size: output embedding dimension

    Returns:
        tf.keras.Model that outputs embeddings
    """
    base_model = ResNet50(
        include_top=False, weights=None, input_shape=input_shape, pooling="avg"
    )
    x = base_model.output
    embeddings = layers.Dense(embedding_size)(x)
    embeddings = L2Normalization()(embeddings)
    model = Model(base_model.input, embeddings, name="ResNet50_Face")
    return model


if __name__ == "__main__":
    # Test
    model = resnet50_backbone()
    x = tf.random.uniform((8, 112, 112, 3))
    y = model(x)
    print("Embedding shape:", y.shape)  # Should be (8, 512)
