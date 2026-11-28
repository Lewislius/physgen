"""Three observed condition combinations without changing sample/noise draws."""


def condition_mode(draw, update, cfg):
    null_probability = float(cfg['train']['condition_dropout'])
    if float(draw) < null_probability:
        return 'null'
    joint = update > cfg['train']['interface_updates']
    if joint and float(draw) < null_probability + cfg['train']['physical_only_dropout']:
        return 'text_only'
    return 'full'
