"""Full R text/native anchors with explicit current-request source context."""
import copy

from .source_encoder import ReasoningTokenizer


def source_condition(evidence):
    if not any(str(line).strip() for line in evidence['relations']):
        return dict(relations=list(evidence['relations']))
    required = ('relations', 'word_strings', 'native_condition')
    if any(name not in evidence for name in required):
        raise ValueError('Complete reasoning and matching native word values are required')
    if [word for line in evidence['relations'] for word in line.split()] != evidence['word_strings']:
        raise ValueError('Reasoning text and actual source-word identities differ')
    optional = ('word_positions', 'word_groups', 'sample', 'source_sample',
                'reasoning_source_sample', 'reasoning_revision')
    return {name:evidence[name] for name in (*required, *optional) if name in evidence}


class SourceConditionTokenizer:
    def __init__(self, tokenizer, *, device='cuda'):
        self.normal = ReasoningTokenizer(tokenizer, device=device)

    def __call__(self, evidence, *, target_request, presentation_seconds):
        if not any(str(line).strip() for line in evidence['relations']):
            return None
        return self.normal(source_condition(evidence), target_request=target_request,
                           presentation_seconds=presentation_seconds)


def swap_reasoning(original, donor):
    if any(not any(str(line).strip() for line in item['relations'])
           for item in (original, donor)):
        raise ValueError('Swap two complete actual reasoning sources')
    result = {name:value for name,value in original.items()
        if name not in ('words', 'request_words', 'request_word_strings',
                        'reasoning_encoding_caption', 'reasoning_encoding_duration')}
    for name in ('relations', 'native_condition', 'word_strings', 'word_positions', 'word_groups'):
        if name in donor:
            result[name] = copy.deepcopy(donor[name])
        elif name in ('word_positions', 'word_groups'):
            result.pop(name, None)
        else:
            raise ValueError('Donor reasoning/native word identities are incomplete')
    if donor['relations'] == original['relations']:
        raise ValueError('The intervention needs different reasoning')
    result['reasoning_source_sample'] = donor.get('sample', donor.get('reasoning_source_sample'))
    return result
