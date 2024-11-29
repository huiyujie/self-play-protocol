import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import regularizers  # type: ignore
from tensorflow.keras.models import Model  # type: ignore
from tensorflow.keras.layers import Input, Dense  # type: ignore
from tensorflow.keras.optimizers import Adam

from utils import log  # type: ignore


class AlphaNet:
    def __init__(self, input_dim, output_dim):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_sizes = [128, 64, 32]
        self.learning_rate = 0.001

        self.model = self._build_model()

    def policy_head(self, x):
        x = Dense(
            self.output_dim,
            use_bias=False,
            activation="linear",
            kernel_regularizer=regularizers.l2(0.0001),
            name="policy_head",
        )(x)
        return x

    def value_head(self, x):
        x = Dense(
            self.output_dim,
            use_bias=False,
            activation="linear",
            kernel_regularizer=regularizers.l2(0.0001),
            name="value_head",
        )(x)
        return x

    def _build_model(self):
        inputs = Input(shape=(self.input_dim,), name="input")
        for i, hidden_size in enumerate(self.hidden_sizes):
            if i == 0:
                x = Dense(hidden_size, activation="relu", name="dense_0")(inputs)
            else:
                x = Dense(hidden_size, activation="relu", name=f"dense_{i}")(x)

        vh = self.value_head(x)
        ph = self.policy_head(x)

        model = Model(inputs=inputs, outputs=[vh, ph])
        model.compile(
            loss={
                "value_head": "mean_squared_error",
                "policy_head": tf.nn.softmax_cross_entropy_with_logits,
            },
            optimizer=Adam(learning_rate=self.learning_rate),
            loss_weights={"value_head": 0.5, "policy_head": 0.5},
        )

        return model

    def predict(self, state):
        value, policy = self.model.predict(state, verbose=0)
        return value, policy

    def train(self, train_samples, epochs):
        func = "train"
        states, policies, values = list(
            zip(*[train_samples[i] for i in range(len(train_samples))])
        )
        states = np.array(states)
        policies = np.array(policies)
        values = np.array(values)
        log(func, 2, f"states: {states}")
        log(func, 2, f"policies: {policies}")
        log(func, 2, f"values: {values}")
        targets = {"value_head": values, "policy_head": policies}
        fit = self.model.fit(
            states, targets, epochs=epochs, verbose=2, validation_split=0, batch_size=32
        )

    def save(self, path):
        """Save model weight"""
        print(os.path.join(path, "weights", "weights"))
        self.model.save_weights(os.path.join(path, "weights"))

    def load(self, path):
        """Load model weight"""
        self.model.load_weights(os.path.join(path, "weights"))
