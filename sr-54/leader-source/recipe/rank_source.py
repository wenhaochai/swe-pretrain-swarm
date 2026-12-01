"""Only rank zero preprocesses, but dynamic holdout evaluation reads source on every rank."""


def open_rank_source(rank, dyn_eval, train_dir, tokenizer_path, load_tokens, make_decoder):
    if rank == 0 or dyn_eval:
        toks, offsets = load_tokens(train_dir)
        return toks, offsets, make_decoder(tokenizer_path)
    return None, None, None
