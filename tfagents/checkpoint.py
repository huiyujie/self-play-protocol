import os
import tensorflow as tf
from tf_agents.policies import policy_saver



def save_policy(save_dir, policy):
    print(f"Saved policy to {save_dir}")
    tf_policy_saver = policy_saver.PolicySaver(policy)
    tf_policy_saver.save(save_dir)

def restore_policy(load_dir):
    saved_policy = tf.saved_model.load(load_dir)
    return saved_policy