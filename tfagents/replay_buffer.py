
import reverb
from tf_agents.specs import tensor_spec

from tf_agents.replay_buffers import reverb_replay_buffer
from tf_agents.replay_buffers import reverb_utils


from utils import log

def init_tf_replay_buffer(agent):
    pass

def init_reverb_replay_buffer(agent, table_name):
    this_func = "init_replay_buffer"
    log(this_func, f"data_spec: {agent.collect_data_spec}")
    replay_buffer_signature = tensor_spec.from_spec(
        agent.collect_data_spec)
    replay_buffer_signature = tensor_spec.add_outer_dim(
        replay_buffer_signature)
    log(this_func, f"replay_buffer_signature: {replay_buffer_signature}")

    table = reverb.Table(
        table_name,
        max_size=10000,
        sampler=reverb.selectors.Prioritized(0.8),
        remover=reverb.selectors.Fifo(),
        rate_limiter=reverb.rate_limiters.MinSize(1),
        signature=replay_buffer_signature)

    reverb_server = reverb.Server([table])

    replay_buffer = reverb_replay_buffer.ReverbReplayBuffer(
        agent.collect_data_spec,
        table_name=table_name,
        sequence_length=2,
        local_server=reverb_server)

    rb_observer = reverb_utils.ReverbAddTrajectoryObserver(
        replay_buffer.py_client,
        table_name,
        sequence_length=2)

    return rb_observer, replay_buffer