
def construct_bits_string(states, n):
    # states: value for string
    # : format
    # 0: use 0 to padding
    # 3: length to padding
    # b: binary representation
    s = f'{states:0{n}b}' #TODO: now the size of states and actions are fixed at 3 bits
    return s

def ternary (n):
    if n == 0:
        return '0'
    nums = []
    while n:
        n, r = divmod(n, 3)
        nums.append(str(r))
    return ''.join(reversed(nums))

def construct_string_tenary(i):
    temp = ternary(i)
    while len(temp) < 3:
        temp = '0' + temp
    return temp
