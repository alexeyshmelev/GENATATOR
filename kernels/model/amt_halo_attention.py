"""Staged module-local FP32 T1024 local suffix attention; no public binding."""
from contextlib import contextmanager,ExitStack
import torch
import torch.nn.functional as F
from transformers.models.modernbert.modeling_modernbert import apply_rotary_pos_emb
from kernels.selected.core import method

def prepare_halo_layout(mask,heads):
    biases=[]
    for tile in range(16):
        indices=torch.arange((tile-1)*64,(tile+2)*64,device=mask.device)
        valid=(indices>=0)&(indices<1024)
        bias=mask[:,:,tile*64:(tile+1)*64].index_select(-1,indices.clamp(0,1023)).clone()
        bias[...,~valid]=-torch.finfo(mask.dtype).max
        biases.append(bias)
    zero=torch.zeros((64,heads,64),device=mask.device,dtype=mask.dtype)
    return torch.cat(biases,dim=0),zero

def halo_sdpa(q,k,v,bias,zero,native):
    heads=q.shape[1]
    qt=q.transpose(1,2).reshape(16,64,heads,64).transpose(1,2)
    kh=torch.cat((zero,k.transpose(1,2)[0],zero),dim=0)
    vh=torch.cat((zero,v.transpose(1,2)[0],zero),dim=0)
    shape=(16,192,heads,64);strides=(64*heads*64,heads*64,64,1)
    kt=kh.as_strided(shape,strides).transpose(1,2)
    vt=vh.as_strided(shape,strides).transpose(1,2)
    out=native(qt,kt,vt,attn_mask=bias,dropout_p=0.)
    return out.transpose(1,2).reshape(1,1024,heads,64).transpose(1,2)

class HaloAttention:
    """Record-time scope for an already admitted full two-role AMT body.

    The caller retains the model, prepared body, halo buffers, and native SDPA
    callable through graph lifetime. Prediction uses the captured graph only.
    """
    def __init__(self,body,*,enabled=False):
        self.body=body;self.enabled=enabled;self.native_sdpa=F.scaled_dot_product_attention
        self.targets=()
        if enabled:
            assert len(body.padded)==2 and body.masks[-1][1].shape[-2:]==(1024,1024)
            assert body.compact_first and body.last_only and not body.packed_suffix
            self.targets=tuple((index,layer.layer.attn) for index,layer in enumerate(body.layers) if layer.layer.attn.local_attention==(64,64))
            assert self.targets
            heads=self.targets[0][1].num_heads
            assert all(owner.head_dim==64 and owner.num_heads==heads and not owner.training and owner.config._attn_implementation=='sdpa' for _,owner in self.targets)
            self.bias,self.zero=prepare_halo_layout(body.masks[-1][1],heads)
    @contextmanager
    def scope(self):
        body=self.body
        with ExitStack() as stack:
            for index,owner in self.targets:
                original=owner.forward
                def forward(owner,hidden_states,output_attentions=False,_original=original,_index=index,**kwargs):
                    if body.current_role!=len(body.padded)-1 or output_attentions or hidden_states.shape!=(1,1024,owner.all_head_size) or hidden_states.dtype!=torch.float32:
                        return _original(hidden_states,output_attentions=output_attentions,**kwargs)
                    qkv=owner.Wqkv(hidden_states).view(1,-1,3,owner.num_heads,owner.head_dim)
                    q,k,v=qkv.transpose(3,1).unbind(dim=2)
                    if body.a5:q,k=body.kernels.rope(q,k,body.tables[_index])
                    else:
                        cos,sin=owner.rotary_emb(qkv,position_ids=kwargs['position_ids'])
                        q,k=apply_rotary_pos_emb(q,k,cos,sin)
                    out=halo_sdpa(q,k,v,self.bias,self.zero,self.native_sdpa)
                    out=out.transpose(1,2).contiguous().view(1,-1,owner.all_head_size)
                    return (owner.out_drop(owner.Wo(out)),)
                stack.enter_context(method(owner,'forward',forward))
            yield
