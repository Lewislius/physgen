"""One bounded actual-small-Wan check. This cannot establish video quality."""
import copy
import importlib
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bootstrap  # noqa: F401
from physical_content.architecture import PhysicalVideoModel
from physical_content.model import PhysicalModel
from physical_content.objectives import backward_micro
from sampling import sample as sample_video
from physical_content.process_supervision import process_loss


def main():
    torch.set_num_threads(2)
    torch.manual_seed(621)
    package = types.ModuleType('wan')
    package.__path__ = ['/home/liuzhirui/model/Wan2.1/wan']
    package.__package__ = 'wan'
    sys.modules.setdefault('wan', package)
    with patch.object(torch.cuda, 'current_device', lambda: 0):
        wan = importlib.import_module('wan.modules.model')
    # CPU substitute for the same attention operation; actual Wan layer,
    # modulation, normalization, text attention, FFN, and 3D RoPE are retained.
    wan.flash_attention = lambda q,k,v,**kw: F.scaled_dot_product_attention(
        q.transpose(1,2).float(), k.transpose(1,2).float(), v.transpose(1,2).float()).transpose(1,2)
    base = wan.WanModel(model_type='t2v', dim=128, ffn_dim=256, num_heads=4,
        num_layers=30, text_len=12, text_dim=64, freq_dim=16,
        in_dim=4, out_dim=4, patch_size=(1,2,2)).eval()
    torch.nn.init.normal_(base.head.head.weight, std=.04)
    model = PhysicalVideoModel(copy.deepcopy(base),
        dict(mean=torch.zeros(32), scale=torch.tensor(1.)), qwen_width=32,
        q_heads=4, queries=5, checkpointing=True)
    positive = dict(words=torch.randn(9,32), request_words=torch.randn(6,32),
                    native_condition=torch.randn(9,128), relations=['one process'])
    negative = dict(words=torch.randn(7,32), request_words=positive['request_words'],
                    native_condition=torch.randn(7,128), relations=['different process'])
    caption = torch.randn(1,7,64)
    target = torch.randn(1,4,5,4,10)
    noise = torch.randn_like(target)
    sigma = torch.tensor(.5)
    noisy = (1-sigma)*target+sigma*noise
    valid = torch.ones(4,10)
    checks = {}
    for physical, depth in zip(model.physical_blocks, model.injection_layers):
        originals = dict(base.blocks[depth].named_parameters())
        for name,p in physical.native.named_parameters():
            torch.testing.assert_close(p, originals[name], rtol=0, atol=0)
            assert p.data_ptr() != originals[name].data_ptr()
        assert all(p.requires_grad for p in physical.reader.parameters())
    checks['source_layers'] = list(model.injection_layers)
    checks['private_readers_trainable'] = True
    with torch.no_grad():
        content = model.prepare_content(positive, caption)
        assert content['memory'].shape == (1,9,128)
        torch.testing.assert_close(content['memory'][0], positive['native_condition'], rtol=0, atol=0)
        initial,_ = model(noisy, sigma, content)
        off,_ = model(noisy, sigma, content, mode='off')
        torch.testing.assert_close(initial, off, rtol=0, atol=0)
    checks['initial_native_error'] = float((initial-off).abs().max())
    checks['complete_word_count_not_query_count'] = [9,5]

    # A common key shift adds the same offset to all attention logits and
    # cannot change the consumed read. It must not improve source matching.
    with torch.no_grad():
        reader=model.physical_blocks[0].reader
        query=torch.randn(1,4,11,32)
        keys=torch.randn(1,4,9,32)
        values=torch.randn_like(keys)
        requirement=torch.randn(1,11,128)
        read=reader.execute_read(query,keys,values)
        shifted=reader.execute_read(query,keys+torch.randn(1,4,1,32),values)
        torch.testing.assert_close(read,shifted,rtol=2e-5,atol=2e-6)
        torch.testing.assert_close(reader.compatibility(read,requirement),
                                   reader.compatibility(shifted,requirement),rtol=2e-5,atol=2e-6)
    checks['matching_common_key_shift_invariant']=True

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
    required = ['enhancement.seed', 'enhancement.word_update.weight']
    for i in range(5):
        required.extend(f'physical_blocks.{i}.'+n for n in (
            'reader.q.weight', 'reader.k.weight', 'reader.v.weight', 'local.conv.weight',
            'query_update.weight', 'key_update.weight', 'ffn_update.weight',
            'native.cross_attn.q.weight', 'native.ffn.0.weight'))
    named = dict(model.named_parameters())
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        content = model.prepare_content(positive, caption, negative)
        prediction, aux = model(noisy, sigma, content)
        process, _ = process_loss(noisy-sigma*prediction, target, valid, cell=2)
        loss = F.mse_loss(prediction, noise-target)+.03*aux['read_matching']+.03*process
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
    checks['generation_and_matching_gradients'] = {
        n: float(named[n].grad.norm()) if named[n].grad is not None else 0. for n in required}
    assert min(checks['generation_and_matching_gradients'].values()) > 0
    assert not any(p.requires_grad for p in model.wan.parameters())
    for name,p in model.wan.named_parameters():
        torch.testing.assert_close(p, dict(base.named_parameters())[name], rtol=0, atol=0)

    optimizer.zero_grad(set_to_none=True)
    prediction, _ = model(noisy, sigma, model.prepare_content(positive, caption))
    F.mse_loss(prediction, noise-target).backward()
    generation_names = ['enhancement.seed', 'enhancement.word_update.weight',
        'physical_blocks.0.reader.q.weight', 'physical_blocks.0.reader.k.weight',
        'physical_blocks.0.reader.v.weight', 'physical_blocks.0.local.conv.weight',
        'physical_blocks.0.ffn_update.weight']
    checks['generation_only_gradients'] = {n: float(named[n].grad.norm()) for n in generation_names}
    assert min(checks['generation_only_gradients'].values()) > 0

    optimizer.zero_grad(set_to_none=True)
    _,extra=model(noisy,sigma,model.prepare_content(positive,caption,negative))
    extra['read_matching'].backward()
    match_names=['enhancement.word_update.weight','physical_blocks.0.reader.k.weight',
                 'physical_blocks.0.reader.v.weight','physical_blocks.0.reader.o.weight']
    checks['matching_consumed_content_gradients']={n:float(named[n].grad.norm()) for n in match_names}
    assert min(checks['matching_consumed_content_gradients'].values())>0

    optimizer.zero_grad(set_to_none=True)
    content = model.prepare_content(positive, caption)
    prediction, _ = model(noisy, sigma, content)
    process, parts = process_loss(noisy-sigma*prediction, target, valid, cell=2)
    process.backward()
    process_names = ['enhancement.word_update.weight', 'physical_blocks.0.reader.q.weight',
                     'physical_blocks.0.ffn_update.weight']
    checks['process_only_gradients'] = {n: float(named[n].grad.norm()) for n in process_names}
    assert min(checks['process_only_gradients'].values()) > 0

    with torch.no_grad():
        predicted, _ = model(noisy,sigma,model.prepare_content(positive,caption))
        swapped, _ = model(noisy,sigma,model.prepare_content(negative,caption))
        no_local, _ = model(noisy,sigma,model.prepare_content(positive,caption),mode='local_off')
        no_ffn, _ = model(noisy,sigma,model.prepare_content(positive,caption),mode='ffn_condition_off')
        checks['output_sensitivity'] = {name:float((predicted-value).norm()) for name,value in
            [('different_source',swapped),('local_off',no_local),('ffn_condition_off',no_ffn)]}
        assert min(checks['output_sensitivity'].values()) > 0
        empty = model.prepare_content(dict(positive,relations=[]),caption)
        zero,_ = model(noisy,sigma,empty)
        off,_ = model(noisy,sigma,content,mode='off')
        torch.testing.assert_close(zero, off, rtol=0, atol=0)
        restored = copy.deepcopy(model)
        restored.load_state_dict(model.state_dict())
        restored_pred,_ = restored(noisy,sigma,restored.prepare_content(positive,caption))
        torch.testing.assert_close(restored_pred,predicted,rtol=0,atol=0)
        correct,_ = process_loss(target,target,valid,cell=2)
        stalled = target.clone()
        stalled[:,:,3:] = target[:,:,2:3]
        stalled_loss,_ = process_loss(stalled,target,valid,cell=2)
        static = target[:,:,:1].expand_as(target).clone()
        static_loss,_ = process_loss(static,static,valid,cell=2)
        assert abs(float(correct)) < 1e-7 and abs(float(static_loss)) < 1e-7
        assert stalled_loss > correct
        checks['process_contract'] = dict(correct=float(correct),static=float(static_loss),
                                          artificial_stall=float(stalled_loss))

    # The real training wrapper, stage switch, null arm, and inference loader
    # must agree, not only the isolated physical block.
    cfg=json.loads((ROOT/'configs/r20it6.json').read_text())
    cfg['model'].update(qwen_width=32,q_heads=4,q_tokens=5)
    cfg['loss']['state_cell']=2
    wrapped=PhysicalModel(cfg,device='cpu',wan=copy.deepcopy(base),
                          interface=dict(mean=torch.zeros(32),scale=torch.tensor(1.)))
    wrapped.set_phase(1)
    assert not any(p.requires_grad for p in wrapped.wan.parameters())
    empty=dict(positive,relations=[])
    sample=dict(latent=target,valid=valid)
    backward_micro(wrapped,empty,None,sample,caption,sigma,noise,1,4)
    assert all(p.grad is None for p in wrapped.parameters())
    wrapped.set_phase(129)
    backward_micro(wrapped,empty,None,sample,caption,sigma,noise,129,4)
    grads=[p.grad.norm() for n,p in wrapped.wan.named_parameters() if n.endswith('lora_b')]
    assert all(g is not None and g>0 for g in grads)
    assert not any(p.requires_grad for n,p in wrapped.wan.named_parameters() if '.cross_attn.' in n)
    record=dict(config=cfg,model=wrapped.trainable_state(),constants=wrapped.constants(),
                source_layers=list(wrapped.injection_layers),lora_targets=wrapped.video_lora_targets)
    restored=PhysicalModel(cfg,device='cpu',wan=copy.deepcopy(base),
                           interface=dict(mean=torch.zeros(32),scale=torch.tensor(1.)))
    restored.restore_weights(record)
    with torch.no_grad():
        before,_=wrapped(noisy,sigma,wrapped.prepare_content(positive,caption))
        after,_=restored(noisy,sigma,restored.prepare_content(positive,caption))
        torch.testing.assert_close(before,after,rtol=0,atol=0)
    wrong=dict(record,source_layers=[0,1,2,3,4])
    try:
        restored.restore_weights(wrong)
        raise AssertionError('Wrong physical source depths were accepted')
    except ValueError:
        pass
    checks['training_stage_null_arm_checkpoint_contract']=True

    policy=dict(steps=2,shift=5.,cfg=5.)
    null_text=torch.zeros_like(caption)
    with torch.no_grad():
        generated=sample_video(restored,noise,positive,empty,caption,null_text,policy)
        manual=noise.clone();grid=torch.tensor([1.,5./6.,0.])
        pc=restored.prepare_content(positive,caption)
        nc=restored.prepare_content(empty,null_text)
        for index in range(2):
            vp,_=restored(manual,grid[index],pc)
            vn,_=restored(manual,grid[index],nc)
            manual=manual+(grid[index+1]-grid[index])*(vn+5*(vp-vn))
        torch.testing.assert_close(generated,manual,rtol=0,atol=0)
    checks['sampling_uses_same_forward_and_two_arm_cfg']=True
    checks.update(status='passed', scope='actual small Wan and synthetic targets only',
                  quality_improvement_proven=False, trained_checkpoint=False)
    report = ROOT/'reports/mechanism_checks.json'
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(checks,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in checks.items() if 'gradients' not in k},ensure_ascii=False))


if __name__ == '__main__':
    main()
