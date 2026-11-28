"""Paired inference interventions; native inputs always belong to the case."""

MODES = ('normal', 'no_c', 'value_off', 'process_off', 'request_off', 'text_reuse', 'text_frozen', 'reasoning_swapped',
         'global_train_mean')

def physics_evidence(own, replacement):
    """Replace physical analysis while retaining the current request words.

    Image-conditioned word vectors retain the donor's contextual encoding.
    This is a physical-evidence intervention, not a re-encoding of the donor
    sentence against the current image. The native I2V image remains unchanged.
    """
    result = dict(own)
    for key in ('words', 'word_groups', 'word_positions', 'word_strings',
                'native_words', 'native_condition', 'relations', 'analysis'):
        if key in replacement:
            result[key] = replacement[key]
        else:
            result.pop(key, None)
    return result


def fixed_content(own, replacement):
    """Install fixed C without replacing the current native text context."""
    return dict(own, routing=replacement['routing'], execution=replacement['execution'])


def velocity_mode(mode):
    if mode not in MODES:
        raise ValueError(mode)
    return {'no_c': 'off', 'process_off': 'process_off', 'request_off': 'request_off',
            'value_off': 'value_off', 'text_reuse': 'text_reuse',
            'text_frozen': 'text_frozen'}.get(mode, 'normal')
