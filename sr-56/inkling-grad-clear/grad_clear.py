def make_grad_clear(model):
    """Use after final device placement, only when parameter identities stay fixed."""
    params = tuple(model.parameters())

    def clear():
        for p in params:
            p.grad = None

    return clear
