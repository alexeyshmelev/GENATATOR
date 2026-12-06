"""Prepared Base AMT compact prefix, rank20 memory, and local halo attention."""
from contextlib import contextmanager,ExitStack
import torch
import torch.nn.functional as F
from genatator_core.sequence_models import _binary_sequence_loss
from kernels.selected.amt import AMTBody
from kernels.selected.core import method
from kernels.model.amt_halo_attention import HaloAttention

class MixedAMTBody(AMTBody):
    def __init__(self,*args,full=False,projection=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.last_only=True;self.compact_first=full;self.packed_suffix=False;self.projection=projection;self.qualifying=False;self.factors={};self.last_index=torch.zeros_like(self.index)
        self.native_attention=tuple(layer.layer.attn.forward for layer in self.layers)
        if full:
            device=self.padded[0].device;self.keep=torch.cat((torch.arange(20,device=device),torch.arange(1004,1024,device=device))).long()
            self.compact_positions=self.positions[0].index_select(1,self.keep);self.compact_padding=self.padded[0].index_select(1,self.keep)
            self.compact_masks=tuple(m.index_select(-2,self.keep).index_select(-1,self.keep) for m in self.masks[0])
        self.halo=HaloAttention(self,enabled=full)
    @contextmanager
    def scope(self):
        with super().scope(),ExitStack() as stack:
            if self.compact_first:
                def encoder(owner,*args,**kwargs):
                    if self.current_role==0:
                        kwargs['inputs_embeds']=kwargs['inputs_embeds'].index_select(1,self.keep);kwargs['position_ids']=self.compact_positions;kwargs['attention_mask']=self.compact_padding
                    else:kwargs['position_ids']=self.positions[self.current_role]
                    return self.original_encoder(*args,**kwargs)
                def masks(owner,attention_mask,output_attentions=False):return self.compact_masks if self.current_role==0 else self.masks[self.current_role]
                stack.enter_context(method(self.encoder,'forward',encoder));stack.enter_context(method(self.encoder,'_update_attention_mask',masks))
                for layer,native in zip(self.layers,self.native_attention):
                    current=layer.layer.attn.forward
                    def attention(owner,*args,_native=native,_current=current,**kwargs):return _native(*args,**kwargs) if self.current_role==0 else _current(*args,**kwargs)
                    stack.enter_context(method(layer.layer.attn,'forward',attention))
                for index,layer in enumerate(self.layers):
                    def update(owner,tokens,_index=index):
                        key=F.normalize(owner.phi(owner._to_heads(owner.W_mk(tokens))),dim=-1,p=2.)
                        fresh=owner._to_heads(owner.W_mv(tokens));delta=fresh-torch.zeros_like(fresh)
                        beta=owner._to_heads(torch.sigmoid(owner.W_mb(tokens)));gated=delta*beta
                        self.factors[_index]=(key,gated)
                        owner.z=torch.zeros(owner.z.shape,device=tokens.device,dtype=owner.z.dtype)+key.sum(dim=-2)
                        owner.seg_num+=1;owner.first_seg=False
                    def associate(owner,hidden_states,_index=index):
                        key,gated=self.factors[_index]
                        query=F.normalize(owner.phi(owner._to_heads(owner.W_mq(hidden_states))),dim=-1,p=2.)
                        numerator=(query@key.transpose(-1,-2))@gated
                        denominator=torch.einsum('ihk,ihjk->ihj',owner.z,query)[...,None]+1e-5
                        return owner._from_heads(numerator/denominator)
                    stack.enter_context(method(layer,'update_mem',update));stack.enter_context(method(layer,'associate',associate))
            if self.projection is not None:
                stack.enter_context(self.projection.scope(predicate=lambda:len(self.padded)==1 or self.current_role>0,qualify=self.qualifying,qualified_only=True))
            stack.enter_context(self.halo.scope())
            yield
    def __call__(self,input_ids,attention_mask,labels=None):
        self.cursor=0;self.current_role=0;self.factors={}
        with self.scope():hidden=self.original(input_ids=input_ids.unsqueeze(0),attention_mask=attention_mask.unsqueeze(0),output_only_last_segment=True).logits
        logits=self.model.classifier(hidden[self.batch_index,self.last_index])
        return {'logits':logits,'loss':_binary_sequence_loss(logits,labels)}
