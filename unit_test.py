from utils import construct_bits_string


def test_construct_bits_string():
    for i in range(8):
        print(construct_bits_string(i))


test_construct_bits_string()