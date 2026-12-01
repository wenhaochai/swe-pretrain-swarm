"""Checkpoint all loop visits except an explicitly selected final-pass sliding block."""


def checkpoint_visit(enabled, pass_index, total_passes, block, keep_layer):
    return enabled and not (pass_index > 0 and pass_index == total_passes - 1
                            and block.layer_idx == keep_layer and block.is_sliding)
