"""Depth/ownership assertions shared by CPU audit and full-size preflight."""
import torch


def underlying(layer):
    return layer.base if hasattr(layer, 'base') else layer


def check_copy(copied, source, identities):
    original = dict(source.named_parameters())
    for name, parameter in copied.named_parameters():
        torch.testing.assert_close(parameter, original[name].float(), rtol=0, atol=0)
        assert parameter.requires_grad and parameter.data_ptr() != original[name].data_ptr()
        identities.append(parameter.data_ptr())


def verify_depth_initialization(model):
    if tuple(model.injection_layers) != (0, 7, 14, 21, 28):
        raise AssertionError('Wrong source/injection depth contract')
    identities = []
    for depth, site in zip(model.injection_layers, model.physical_blocks):
        native = model.wan.blocks[depth]
        for name in ('q', 'k', 'v', 'o'):
            copied = getattr(site.reader, name)
            source = getattr(native.cross_attn, name)
            check_copy(copied, source, identities)
        check_copy(site.reader.query_norm, native.norm3, identities)
        check_copy(site.reader.norm_q, native.cross_attn.norm_q, identities)
        check_copy(site.reader.norm_k, native.cross_attn.norm_k, identities)
        assert site.reader.v.bias is None and site.reader.o.bias is None
        assert site.reasoning_output.weight.count_nonzero() == 0
        assert (site.interaction is not None) == (depth in model.execution_layers)
        if site.interaction is not None:
            for name in ('q', 'k', 'v', 'o'):
                copied = getattr(site.interaction, name)
                source = underlying(getattr(native.self_attn, name))
                check_copy(copied, source, identities)
            check_copy(site.interaction.norm_q, native.self_attn.norm_q, identities)
            check_copy(site.interaction.norm_k, native.self_attn.norm_k, identities)
            assert site.output.weight.count_nonzero() == 0
    assert len(identities) == len(set(identities)), 'Cross-depth physical parameters must be independent'


def required_gradient_names(model):
    names = ['enhancement.word_update.weight']
    for index in range(2):
        names.extend(f'enhancement.blocks.{index}.'+n for n in ('attention.q.weight', 'ffn.0.weight'))
    for index, site in enumerate(model.physical_blocks):
        names.extend(f'physical_blocks.{index}.'+n for n in
                     ('reader.q.weight', 'reader.k.weight', 'reader.v.weight', 'reader.o.weight',
                      'reader.local_query.weight', 'reader.time_query.weight',
                      'local.conv.weight', 'reasoning_output.weight'))
        if site.interaction is not None:
            names.extend(f'physical_blocks.{index}.'+n for n in
                         ('interaction.q.weight', 'interaction.k.weight', 'interaction.v.weight',
                          'interaction.o.weight', 'interaction.q_condition.weight',
                          'interaction.k_condition.weight', 'condition.weight', 'visual.weight', 'output.weight'))
    return names
