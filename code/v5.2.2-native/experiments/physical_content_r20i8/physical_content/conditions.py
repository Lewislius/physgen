"""Explicit full-R conditions, with no cached donor-request feature input."""
import copy

from experiments.physical_content_r20i8.physical_content.source_encoder import ReasoningTokenizer


def source_condition(evidence):
    """Keep the complete R and same-word native anchors at the model boundary.

    Caption/text and video times remain separate native inputs. Old cached
    Qwen/request rows cannot accidentally become this source's execution values.
    This does not erase or re-encode anything in the existing cache.
    """
    if not any(str(line).strip() for line in evidence['relations']):
        return dict(relations=list(evidence['relations']))
    required = ('relations', 'word_strings', 'native_condition')
    if any(name not in evidence for name in required):
        raise ValueError('Complete reasoning text and native word anchors are required')
    if [word for line in evidence['relations'] for word in line.split()] != evidence['word_strings']:
        raise ValueError('Reasoning text and native word identities disagree')
    optional = ('word_positions', 'word_groups', 'sample', 'source_sample',
                'reasoning_source_sample', 'reasoning_revision')
    return {name:evidence[name] for name in (*required, *optional) if name in evidence}


class SourceConditionTokenizer:
    def __init__(self, tokenizer, *, device='cuda'):
        self.normal = ReasoningTokenizer(tokenizer, device=device)
        self.without_instruction = ReasoningTokenizer(tokenizer, device=device,
                                                      reading_instruction='')

    def __call__(self, evidence, *, reading_instruction_enabled=True):
        if not any(str(line).strip() for line in evidence['relations']):
            return None
        tokenize = self.normal if reading_instruction_enabled else self.without_instruction
        return tokenize(source_condition(evidence))


def swap_reasoning(original, donor):
    """Swap full R and its same-word T5 anchors; keep target text/time context.

    The new encoder reads these words afresh. Cached Qwen rows (which include
    request context) are deliberately absent from this condition representation.
    """
    if any(not any(str(line).strip() for line in item['relations'])
           for item in (original, donor)):
        raise ValueError('Swap two complete present sources, not a null-condition control')
    result = {name:value for name,value in original.items()
              if name not in ('words', 'request_words', 'request_word_strings',
                              'reasoning_encoding_caption', 'reasoning_encoding_duration')}
    for name in ('relations','native_condition','word_strings','word_positions','word_groups'):
        if name in donor:
            result[name] = copy.deepcopy(donor[name])
        elif name in ('word_positions','word_groups'):
            result.pop(name,None)
        else:
            raise ValueError('A donor must retain complete reasoning and matching native words')
    if donor['relations'] == original['relations']:
        raise ValueError('A reasoning-swap control requires different source text')
    source_sample = next((donor.get(name) for name in
        ('source_sample', 'reasoning_source_sample', 'sample') if donor.get(name) is not None), None)
    for name in ('sample', 'reasoning_revision'):
        if name in donor:
            result[name] = copy.deepcopy(donor[name])
        else:
            result.pop(name, None)
    result['source_sample'] = source_sample
    result['reasoning_source_sample'] = source_sample
    return result
