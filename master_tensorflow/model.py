"""Keras port of Li et al.'s dense MASTER (AAAI 2024), MIT; see README."""
import math
import numpy as np
import tensorflow as tf
from tensorflow import keras


class Linear(keras.layers.Dense):
    """Match torch.nn.Linear's uniform initialization distribution."""

    def build(self, input_shape):
        bound = 1.0 / math.sqrt(int(input_shape[-1]))
        self.kernel_initializer = keras.initializers.RandomUniform(-bound, bound)
        self.bias_initializer = keras.initializers.RandomUniform(-bound, bound)
        super().build(input_shape)


class AttentionBlock(keras.layers.Layer):
    """Temporal [stock,time,D] or stock [time,stock,D] self-attention."""

    def __init__(self, width, heads, stock=False, dropout=0.5):
        super().__init__()
        self.heads, self.stock = heads, stock
        self.scale = math.sqrt(width / heads) if stock else 1.0
        self.q = Linear(width, use_bias=False)
        self.k = Linear(width, use_bias=False)
        self.v = Linear(width, use_bias=False)
        self.norm1 = keras.layers.LayerNormalization(epsilon=1e-5)
        self.norm2 = keras.layers.LayerNormalization(epsilon=1e-5)
        self.attention_dropout = keras.layers.Dropout(dropout)
        self.ffn = keras.Sequential([
            Linear(width, activation='relu'),
            keras.layers.Dropout(dropout), Linear(width),
            keras.layers.Dropout(dropout)])

    def call(self, inputs, training=False):
        x = self.norm1(inputs)
        source = tf.transpose(x, [1, 0, 2]) if self.stock else x
        q, k, v = self.q(source), self.k(source), self.v(source)
        outputs = []
        for qh, kh, vh in zip(tf.split(q, self.heads, -1),
                              tf.split(k, self.heads, -1),
                              tf.split(v, self.heads, -1)):
            weights = tf.nn.softmax(tf.matmul(qh, kh, transpose_b=True) / self.scale, -1)
            weights = self.attention_dropout(weights, training=training)
            outputs.append(tf.matmul(weights, vh))
        attention = tf.concat(outputs, -1)
        if self.stock:
            attention = tf.transpose(attention, [1, 0, 2])
        # Upstream residual starts from normalized inputs, not raw inputs.
        z = self.norm2(x + attention)
        return z + self.ffn(z, training=training)


class MASTER(keras.Model):
    def __init__(self, width=256):
        super().__init__()
        if width <= 0 or width % 4:
            raise ValueError('width must be positive and divisible by four')
        self.gate = Linear(158)
        self.projection = Linear(width)
        self.temporal = AttentionBlock(width, 4)
        self.stock = AttentionBlock(width, 2, stock=True)
        self.pool = Linear(width, use_bias=False)
        self.decoder = Linear(1)
        position = np.arange(100, dtype=np.float32)[:, None]
        frequency = np.exp(np.arange(0, width, 2, dtype=np.float32) * (-math.log(10000) / width))
        pe = np.zeros((100, width), np.float32)
        pe[:, 0::2], pe[:, 1::2] = np.sin(position * frequency), np.cos(position * frequency)
        self.position = tf.constant(pe)

    def call(self, x, training=False):
        weights = 158 * tf.nn.softmax(self.gate(x[:, -1, 158:221]) / 5, -1)
        z = self.projection(x[:, :, :158] * weights[:, None, :])
        z = z + self.position[:tf.shape(z)[1]]
        z = self.temporal(z, training=training)
        z = self.stock(z, training=training)
        h = self.pool(z)
        scores = tf.reduce_sum(h * h[:, -1:, :], -1)
        weights = tf.nn.softmax(scores, axis=1)
        pooled = tf.reduce_sum(z * weights[:, :, None], axis=1)
        return tf.squeeze(self.decoder(pooled), -1)
