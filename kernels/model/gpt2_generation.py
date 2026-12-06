"""Prepared generation-only GPT2 shifted replay, preserving native learned positions."""
from contextlib import contextmanager,ExitStack
import torch
from transformers.cache_utils import EncoderDecoderCache
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions
from kernels.selected.core import method
from kernels.model.gemma_attention import explicit_attention
from kernels.model.q1_fp32 import split_attention

def cpu(value):return value.detach().cpu().contiguous().clone()
def raw(left,right):return left.shape==right.shape and left.dtype==right.dtype and torch.equal(left.reshape(-1).view(torch.uint8),right.reshape(-1).view(torch.uint8))

class TerminalReplay:
 def __init__(self,head,window,encoder,position,mask,encoder_mask,native_input):
  self.head=head;self.position=position;self.mask=mask;self.encoder_mask=encoder_mask
  hidden=head.decoder.drop(window+head.decoder.wpe(position.unsqueeze(0)))
  assert raw(cpu(hidden),cpu(native_input)),'Native GPT2 embedding preparation mismatch'
  for block in head.decoder.h:
   assert block.attn.scale_attn_weights and not block.attn.scale_attn_by_inverse_layer_idx and not block.attn.reorder_and_upcast_attn and not block.training
 def attention(self,owner,q,k,v,mask,cache,*,cross):
  if cache is not None:
   target=cache.cross_attention_cache if cross else cache.self_attention_cache
   k,v=target.update(k,v,owner.layer_idx,{'cache_position':None if cross else self.position})
   if cross:cache.is_updated[owner.layer_idx]=True
  output=split_attention(q,k,v,mask,owner.head_dim**-.5)
  return owner.resid_dropout(owner.c_proj(output.transpose(1,2).reshape(1,1,owner.embed_dim).contiguous()))
 def predict(self,window,encoder,cache):
  decoder=self.head.decoder;hidden=decoder.drop(window+decoder.wpe(self.position.unsqueeze(0)))
  for block in decoder.h[:-1]:
   hidden=block(hidden,past_key_value=cache,cache_position=self.position,attention_mask=self.mask,head_mask=None,encoder_hidden_states=encoder,encoder_attention_mask=self.encoder_mask,use_cache=True,output_attentions=False)[0]
  block=decoder.h[-1];residual=hidden[:,-1:,:];normalized=block.ln_1(hidden);owner=block.attn
  q,k,v=owner.c_attn(normalized).split(owner.split_size,dim=2)
  shape=(*k.shape[:-1],-1,owner.head_dim);q=q.view(shape).transpose(1,2)[:,:,-1:,:];k=k.view(shape).transpose(1,2);v=v.view(shape).transpose(1,2)
  mask=self.mask[:,:,-1:,:] if self.mask is not None else None
  hidden=self.attention(owner,q,k,v,mask,cache,cross=False)+residual
  residual=hidden;normalized=block.ln_cross_attn(hidden);owner=block.crossattention
  q=owner.q_attn(normalized).view(1,1,owner.num_heads,owner.head_dim).transpose(1,2)
  k,v=owner.c_attn(encoder).split(owner.split_size,dim=2);shape=(*k.shape[:-1],-1,owner.head_dim);k=k.view(shape).transpose(1,2);v=v.view(shape).transpose(1,2)
  hidden=residual+self.attention(owner,q,k,v,self.encoder_mask,cache,cross=True)
  residual=hidden;hidden=block.ln_2(hidden);hidden=residual+block.mlp(hidden);hidden=decoder.ln_f(hidden)
  return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=hidden,past_key_values=cache)

class GPT2GenerationScope:
    def __init__(self,head):
        self.head=head;self.terminal=None;self.cache=None
    @contextmanager
    def scope(self):
        head=self.head;native_decoder=head.decoder.forward
        with ExitStack() as stack:
            for block in head.decoder.h:
                for owner in (block.attn,block.crossattention):
                    original=owner.forward
                    def attention(owner,hidden_states,past_key_value=None,cache_position=None,attention_mask=None,head_mask=None,encoder_hidden_states=None,encoder_attention_mask=None,output_attentions=False,_original=original,**kwargs):
                        if hidden_states.shape[1]!=1:
                            return _original(hidden_states,past_key_value=past_key_value,cache_position=cache_position,attention_mask=attention_mask,head_mask=head_mask,encoder_hidden_states=encoder_hidden_states,encoder_attention_mask=encoder_attention_mask,output_attentions=output_attentions,**kwargs)
                        cross=encoder_hidden_states is not None
                        if past_key_value is not None:
                            updated=past_key_value.is_updated.get(owner.layer_idx) if isinstance(past_key_value,EncoderDecoderCache) else False
                            cache=past_key_value.cross_attention_cache if cross else past_key_value.self_attention_cache
                        if cross:
                            q=owner.q_attn(hidden_states);attention_mask=encoder_attention_mask
                            if past_key_value is not None and updated:k=cache.layers[owner.layer_idx].keys;v=cache.layers[owner.layer_idx].values
                            else:
                                k,v=owner.c_attn(encoder_hidden_states).split(owner.split_size,dim=2);shape=(*k.shape[:-1],-1,owner.head_dim);k=k.view(shape).transpose(1,2);v=v.view(shape).transpose(1,2)
                        else:
                            q,k,v=owner.c_attn(hidden_states).split(owner.split_size,dim=2);shape=(*k.shape[:-1],-1,owner.head_dim);k=k.view(shape).transpose(1,2);v=v.view(shape).transpose(1,2)
                        q=q.view(*q.shape[:-1],-1,owner.head_dim).transpose(1,2)
                        if past_key_value is not None and (not cross or not updated):
                            k,v=cache.update(k,v,owner.layer_idx,{'cache_position':None if cross else cache_position})
                            if cross:past_key_value.is_updated[owner.layer_idx]=True
                        mask=attention_mask[:,:,:,:k.shape[-2]] if attention_mask is not None else None
                        output=explicit_attention(q,k,v,mask,owner.head_dim**-.5).transpose(1,2).contiguous().reshape(*hidden_states.shape[:-1],owner.embed_dim)
                        return owner.resid_dropout(owner.c_proj(output)),None
                    stack.enter_context(method(owner,'forward',attention))
            def decoder(owner,*args,**kwargs):
                inputs=kwargs['inputs_embeds']
                if inputs.shape[1]==1:output=native_decoder(*args,**kwargs)
                else:
                    if self.terminal is None:
                        observed={};first=head.decoder.h[0];original=first.forward
                        def record(owner,hidden_states,*a,**kw):
                            observed.update(input=hidden_states.detach().clone(),mask=kw.get('attention_mask'),encoder_mask=kw.get('encoder_attention_mask'));return original(hidden_states,*a,**kw)
                        witness=dict(kwargs);witness['past_key_values']=head._new_generation_cache(device=inputs.device,dtype=inputs.dtype)
                        with method(first,'forward',record):native_decoder(*args,**witness)
                        self.terminal=TerminalReplay(head,inputs,kwargs['encoder_hidden_states'],kwargs['cache_position'],observed['mask'],observed['encoder_mask'],observed['input'])
                    output=self.terminal.predict(inputs,kwargs['encoder_hidden_states'],kwargs['past_key_values'])
                self.cache=output.past_key_values
                return output
            stack.enter_context(method(head.decoder,'forward',decoder))
            yield

class PreparedGPT2Generation:
    def __init__(self,head,projected,*,original=None):
        self.head=head;self.original=head._generate_single if original is None else original;self.scope=GPT2GenerationScope(head)
        context=head.context_size
        window=projected.new_zeros((1,context,head.decoder_hidden_size))
        position=torch.arange(context,device=projected.device)
        start,end=head._encoder_window_bounds(context,projected.shape[1]);encoder=projected[:,start:end,:]
        observed={};first=head.decoder.h[0];original=first.forward
        def record(owner,hidden_states,*args,**kwargs):
            observed.update(input=hidden_states.detach().clone(),mask=kwargs.get('attention_mask'),encoder_mask=kwargs.get('encoder_attention_mask'))
            return original(hidden_states,*args,**kwargs)
        cache=head._new_generation_cache(device=projected.device,dtype=projected.dtype)
        with method(first,'forward',record):
            head.decoder(inputs_embeds=window,attention_mask=None,position_ids=position.unsqueeze(0),cache_position=position,encoder_hidden_states=encoder,encoder_attention_mask=None,past_key_values=cache,use_cache=True)
        self.scope.terminal=TerminalReplay(head,window,encoder,position,observed['mask'],observed['encoder_mask'],observed['input'])
        warm_cache=head._new_generation_cache(device=projected.device,dtype=projected.dtype)
        self.scope.terminal.predict(window,encoder,warm_cache)
    def predict(self,projected):
        with self.scope.scope():return self.original(projected)
