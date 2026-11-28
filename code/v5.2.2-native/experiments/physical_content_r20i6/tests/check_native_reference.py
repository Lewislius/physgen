"""Check the native control against untouched candidate-native traversal."""
import copy
import importlib
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));import bootstrap
from physical_content.architecture import PhysicalVideoModel
from native_baseline import NativeBaseline


def main():
    torch.set_num_threads(2);torch.manual_seed(6206)
    package=types.ModuleType('wan');package.__path__=['/home/liuzhirui/model/Wan2.2/wan'];package.__package__='wan';sys.modules.setdefault('wan',package)
    with patch.object(torch.cuda,'current_device',lambda:0):wan=importlib.import_module('wan.modules.model')
    wan.flash_attention=lambda q,k,v,**kw:F.scaled_dot_product_attention(q.transpose(1,2).float(),k.transpose(1,2).float(),v.transpose(1,2).float()).transpose(1,2)
    base=wan.WanModel(model_type='ti2v',dim=128,ffn_dim=256,num_heads=4,num_layers=30,
        text_len=12,text_dim=64,freq_dim=16,in_dim=4,out_dim=4,patch_size=(1,2,2)).eval()
    torch.nn.init.normal_(base.head.head.weight,std=.04)
    native=NativeBaseline({},'cpu',copy.deepcopy(base))
    candidate=PhysicalVideoModel(copy.deepcopy(base),dict(mean=torch.zeros(32),scale=torch.tensor(1.)),qwen_width=32,q_heads=4,queries=5,checkpointing=False)
    text=torch.randn(1,7,64);evidence=dict(words=torch.randn(9,32),request_words=torch.randn(7,32),native_condition=torch.randn(9,128),relations=['test'])
    latent=torch.randn(1,4,5,4,10);errors=[]
    with torch.no_grad():
        for noise in (.1,.5,1.):
            sigma=torch.tensor(noise)
            expected,_=candidate(latent,sigma,candidate.prepare_content(evidence,text),mode='off')
            actual,_=native(latent,sigma,native.prepare_content(None,text))
            torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)
            errors.append(float((actual-expected).abs().max()))
    report=dict(status='passed',scope='small actual Wan; official forward vs untouched candidate native path',
        maximum_absolute_errors=errors,project_weights_used=False,quality_improvement_proven=False)
    (ROOT/'reports/native_reference_check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
