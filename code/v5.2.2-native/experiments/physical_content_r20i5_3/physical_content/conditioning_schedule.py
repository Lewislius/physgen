"""IT3 joint conditioning dropout, independent of the training phase."""


def condition_mode(draw, update, cfg):
    null_probability = float(cfg['train']['condition_dropout'])
    if float(draw) < null_probability:
        return 'null'
    return 'full'
