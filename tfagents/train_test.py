import random

import tensorflow as tf
from tf_agents.utils import common

print(tf.__version__)


# num_paralle_calls should be smaller than batch_size
def init_q_net():
    fc_layer_params = (64, 16, 8, )
    num_actions = 3

    # Define a helper function to create Dense layers configured with the right
    # activation and kernel initializer.
    def dense_layer(num_units):
        return tf.keras.layers.Dense(
            num_units,
            activation=tf.keras.activations.relu,
            kernel_initializer=tf.keras.initializers.VarianceScaling(
                scale=2.0, mode='fan_in', distribution='truncated_normal'))

    dense_layers = [dense_layer(num_units) for num_units in fc_layer_params]
    q_values_layer = tf.keras.layers.Dense(
        num_actions,
        activation=None,
        kernel_initializer=tf.keras.initializers.RandomUniform(
            minval=-0.03, maxval=0.03),
        bias_initializer=tf.keras.initializers.Constant(-0.2))
    q_net = tf.keras.models.Sequential(dense_layers + [q_values_layer])
    return q_net

model = init_q_net()

loss_fn = common.element_wise_squared_loss
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)


def compute_mean(rewards, p):
    return sum([rewards[i] * p[i] for i in range(len(rewards))])

iter = 15000
rewards = [-100, 1, -0.1]
p = [0.45, 0.45, 0.1]
print(f"mean of action 2: {compute_mean(rewards, p)}")
rewards_1 = [-100, 1, -0.1]
p_1 = [0.2, 0.4, 0.4]
print(f"mean of action 1: {compute_mean(rewards_1, p_1)}")
total_loss = 0.
batch = 4

def check_output(model, state):
    y_pred = model(tf.constant([state]))
    print(state)
    print(y_pred)


for i in range(iter):
    actions = []
    if random.random() < 0.5:
        if random.random() < 0.5:
            input_state = [[2, 2, 4] for i in range(batch)]
            target_value = tf.Variable([random.choices(rewards_1, p_1, k=1)[0] for i in range(batch)])
            # target_value = tf.Variable([-0.1 for i in range(batch)])
            action = 1
        else:
            input_state = [[2, 2, 4] for i in range(batch)]
            target_value = tf.Variable([random.choices(rewards, p, k=1)[0] for i in range(batch)])
            # target_value = tf.Variable([-10 for i in range(batch)])
            action = 2
    else:
        if random.random() < 0.5:
            input_state = [[2, 4, 2] for i in range(batch)]
            target_value = tf.Variable([random.choices(rewards_1, p_1, k=1)[0] for i in range(batch)])
            # target_value = tf.Variable([-0.1 for i in range(batch)])
            action = 2
        else:
            input_state = [[2, 4, 2] for i in range(batch)]
            target_value = tf.Variable([random.choices(rewards, p, k=1)[0] for i in range(batch)])
            # target_value = tf.Variable([-10 for i in range(batch)])
            action = 1

    input_state = [[2, 2, 4] for i in range(batch//2)]
    actions += [1 for i in range(batch//4)]
    target_value = [random.choices(rewards_1, p_1, k=1)[0] for i in range(batch//4)]
    actions.extend([2 for i in range(batch//4)])
    target_value.extend([random.choices(rewards, p, k=1)[0] for i in range(batch//4)])
    input_state += [[2, 4, 2] for i in range(batch//2)]
    actions += [2 for i in range(batch//4)]
    target_value.extend([random.choices(rewards_1, p_1, k=1)[0] for i in range(batch//4)])
    actions.extend([1 for i in range(batch//4)])
    target_value.extend([random.choices(rewards, p, k=1)[0] for i in range(batch//4)])

    indices = tf.constant(actions)
    row_indices = tf.range(tf.shape(indices)[0])
    indices_to_gather = tf.stack([row_indices, indices], axis=1)
    with tf.GradientTape() as tape:
        y_pred = model(tf.constant(input_state))
        y_pred = tf.gather_nd(y_pred, indices_to_gather)
        loss = loss_fn(target_value, y_pred)
        loss = tf.reduce_mean(loss)
        total_loss += loss.numpy()
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    if (i+1) % 1000 == 0:
        print("iter: {}, avg loss: {}".format(i+1, total_loss / 1000))
        check_output(model, [2, 2, 4])
        check_output(model, [2, 4, 2])
        total_loss = 0.

