
def construct_bits_string(states):
    # states: value for string
    # : format
    # 0: use 0 to padding
    # 3: length to padding
    # b: binary representation
    s = f'{states:03b}' #TODO: now the size of states and actions are fixed at 3 bits
    return s
