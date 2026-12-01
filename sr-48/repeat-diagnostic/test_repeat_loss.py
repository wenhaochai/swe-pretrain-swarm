from repeat_loss import repeat_loss


def test_groups():
    prefix = b'abcdefghijklmnopqrstuvwxyz01234'
    pieces = [prefix+b'X', b'|', prefix, b'X', b'z', b'new']
    groups = repeat_loss(pieces, [2,3,4], [2,3,4], [1,2,3])
    assert groups == {'long':[1,1,2,1], 'short':[1,1,3,2], 'unseen':[1,3,4,3]}
    # A matching 32-byte tail alone cannot make a novel 33-byte token a copy.
    assert repeat_loss([b'a'*32,b'B'+b'a'*32], [0],[1],[1])['unseen'][1] == 33
    # No overlapping match through the target, nor a match only in the future.
    assert repeat_loss([b'a',b'aa',b'aa'], [0],[1],[1])['unseen'][1] == 2
    assert repeat_loss([b'x',b'\xc3\xa9'], [0],[1],[1])['unseen'][1] == 2
