"""Module-local Q1 FP32 attention adapter, pinned HF 4.55.4 SDPA semantics.

Projection, rotary, cache update, reshape and output projection follow the
loaded native T5Gemma self/cross implementation. Only its attention leaf varies.
"""
from contextlib import contextmanager,ExitStack
import torch
from transformers.models.t5gemma.modeling_t5gemma import apply_rotary_pos_emb
from kernels.selected.core import method
from kernels.model.q1_fp32 import split_attention

def explicit_attention(q,k,v,mask=None,scale=.125):
 scores=torch.matmul(q,k.transpose(-1,-2))*scale
 if mask is not None:scores=scores+mask
 return torch.matmul(torch.softmax(scores,dim=-1),v)

class AttentionScope:
 def __init__(self,head,attention=split_attention):self.head=head;self.attention=attention
 @contextmanager
 def scope(self):
  attention=self.attention
  with ExitStack() as stack:
   for layer in self.head.decoder.layers:
    def self_forward(owner,hidden_states,position_embeddings,attention_mask,past_key_value=None,cache_position=None,**kwargs):
     input_shape=hidden_states.shape[:-1];hidden_shape=(*input_shape,-1,owner.head_dim)
     q=owner.q_proj(hidden_states).view(hidden_shape).transpose(1,2)
     k=owner.k_proj(hidden_states).view(hidden_shape).transpose(1,2)
     v=owner.v_proj(hidden_states).view(hidden_shape).transpose(1,2)
     cos,sin=position_embeddings;q,k=apply_rotary_pos_emb(q,k,cos,sin)
     if past_key_value is not None:k,v=past_key_value.update(k,v,owner.layer_idx,{'sin':sin,'cos':cos,'cache_position':cache_position})
     output=attention(q,k,v,attention_mask,owner.scaling).transpose(1,2).contiguous()
     return owner.o_proj(output.reshape(*input_shape,-1).contiguous()),None
    def cross_forward(owner,hidden_states,attention_mask,encoder_hidden_states,past_key_value=None,**kwargs):
     input_shape=hidden_states.shape[:-1];hidden_shape=(*input_shape,-1,owner.head_dim)
     q=owner.q_proj(hidden_states).view(hidden_shape).transpose(1,2)
     if past_key_value is not None:updated=past_key_value.is_updated.get(owner.layer_idx);cache=past_key_value.cross_attention_cache
     if past_key_value is None or not updated:
      encoder_shape=(*encoder_hidden_states.shape[:-1],-1,owner.head_dim)
      k=owner.k_proj(encoder_hidden_states).view(encoder_shape).transpose(1,2);v=owner.v_proj(encoder_hidden_states).view(encoder_shape).transpose(1,2)
      if past_key_value is not None:k,v=cache.update(k,v,owner.layer_idx);past_key_value.is_updated[owner.layer_idx]=True
     else:k=cache.layers[owner.layer_idx].keys;v=cache.layers[owner.layer_idx].values
     output=attention(q,k,v,attention_mask,owner.scaling).transpose(1,2).contiguous()
     return owner.o_proj(output.reshape(*input_shape,-1).contiguous()),None
    stack.enter_context(method(layer.self_attn,'forward',self_forward));stack.enter_context(method(layer.cross_attn,'forward',cross_forward))
   yield
