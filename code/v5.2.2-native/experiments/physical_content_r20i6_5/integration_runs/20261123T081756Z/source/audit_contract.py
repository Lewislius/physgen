"""Depth initialization and parameter ownership of the actual candidate paths."""
import torch


def base_weight(layer):
    return layer.base.weight if hasattr(layer,'base') else layer.weight


def verify_depth_initialization(model):
    if len(model.injection_layers)!=len(model.physical_blocks):raise ValueError('Missing physical depth')
    for depth,site in zip(model.injection_layers,model.physical_blocks):
        native=model.wan.blocks[depth]
        for name in ('q','k','v','o'):
            source=base_weight(getattr(native.cross_attn,name))
            copied=getattr(site.reader,name).weight
            torch.testing.assert_close(copied,source.float(),rtol=0,atol=0)
            assert copied.data_ptr()!=source.data_ptr()
            assert copied.requires_grad==(name in ('q','k'))
        if site.execution is not None:
            for name in ('q','k','v','o'):
                source=base_weight(getattr(native.self_attn,name))
                copied=getattr(site.execution,name).weight
                torch.testing.assert_close(copied,source.float(),rtol=0,atol=0)
                assert copied.data_ptr()!=source.data_ptr()
                assert copied.requires_grad==(name in ('q','k'))
    return True


def required_gradient_names(model):
    names=['enhancement.word_update.weight','enhancement.blocks.0.attention.q.weight']
    for i,site in enumerate(model.physical_blocks):
        prefix=f'physical_blocks.{i}.'
        names += [prefix+'reader.q.weight',prefix+'reader.k.weight']
        if site.caption_route is not None:names += [prefix+'caption_route.read_query.weight']
        if site.execution is not None:
            names += [prefix+'execution.'+name+'.weight' for name in
                      ('q','k','key_condition','condition','visual','output')]
            if site.execution.time_condition is not None:
                names.append(prefix+'execution.time_condition.weight')
    return names
