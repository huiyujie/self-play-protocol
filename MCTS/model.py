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

        self.value_model = self._build_value_model()
        self.policy_model = self._build_policy_model()

    def policy_head(self, x):
        x = Dense(
            self.output_dim,
            use_bias=False,
            activation="linear",
            kernel_regularizer=regularizers.l2(0.0001),
            name="policy_head",
            kernel_initializer="glorot_uniform",
        )(x)
        return x

    def value_head(self, x):
        x = Dense(
            1,
            use_bias=False,
            activation="linear",
            kernel_regularizer=regularizers.l2(0.0001),
            name="value_head",
            kernel_initializer="glorot_uniform",
        )(x)
        return x

    def _build_value_model(self):
        inputs = Input(shape=(self.input_dim + 1,), name="input")
        for i, hidden_size in enumerate(self.hidden_sizes):
            if i == 0:
                x = Dense(
                    hidden_size,
                    activation="relu",
                    name="dense_0",
                    kernel_initializer="glorot_uniform",
                )(inputs)
            else:
                x = Dense(
                    hidden_size,
                    activation="relu",
                    name=f"dense_{i}",
                    kernel_initializer="glorot_uniform",
                )(x)

        x = self.value_head(x)
        model = Model(inputs=inputs, outputs=x)
        model.compile(
            loss="mean_squared_error",
            optimizer=Adam(learning_rate=self.learning_rate),
        )
        return model

    def _build_policy_model(self):
        inputs = Input(shape=(self.input_dim,), name="input")
        for i, hidden_size in enumerate(self.hidden_sizes):
            if i == 0:
                x = Dense(
                    hidden_size,
                    activation="relu",
                    name="dense_0",
                    kernel_initializer="glorot_uniform",
                )(inputs)
            else:
                x = Dense(
                    hidden_size,
                    activation="relu",
                    name=f"dense_{i}",
                    kernel_initializer="glorot_uniform",
                )(x)

        x = self.policy_head(x)
        model = Model(inputs=inputs, outputs=x)

        def custom_loss(y_true, logits):
            return tf.reduce_mean(
                tf.nn.softmax_cross_entropy_with_logits(labels=y_true, logits=logits)
            )

        model.compile(
            loss=custom_loss,
            optimizer=Adam(learning_rate=self.learning_rate),
        )
        return model

    # This function is deprecated but leave it here for reference in case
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

    def predict_value(self, state):
        value = self.value_model.predict(state, verbose=0)
        return value

    def predict_policy(self, state):
        policy = self.policy_model.predict(state, verbose=0)
        return policy

    def train(self, value_buffer, policy_buffer, epochs):
        func = "train"
        value_states, values, actions = list(
            zip(*[value_buffer[i] for i in range(len(value_buffer))])
        )
        policy_states, policies = list(
            zip(*[policy_buffer[i] for i in range(len(policy_buffer))])
        )
        value_states = np.array(value_states)
        policy_states = np.array(policy_states)
        policies = np.array(policies)
        values = np.array(values)
        actions = np.array(actions)
        value_states = np.hstack((value_states, actions.reshape(-1, 1)))
        log(func, 2, f"states: {value_states}")
        log(func, 2, f"policies: {policies}")
        log(func, 2, f"values: {values}")
        print("Train value model")
        self.value_model.fit(
            value_states,
            values,
            epochs=epochs,
            verbose=2,
            validation_split=0,
            batch_size=32,
        )
        # If we are using greedy policy, then we don't need to train policy model
        print("Train policy model")
        self.policy_model.fit(
            policy_states,
            policies,
            epochs=epochs,
            verbose=2,
            validation_split=0,
            batch_size=32,
        )

    def save(self, path):
        """Save model weight"""
        self.value_model.save_weights(os.path.join(path, "value"))
        self.policy_model.save_weights(os.path.join(path, "policy"))

    def load(self, path):
        """Load model weight"""
        self.value_model.load_weights(os.path.join(path, "value"))
        self.policy_model.load_weights(os.path.join(path, "policy"))

    def load_policy_model(self, path):
        self.policy_model.load_weights(os.path.join(path, "policy"))
