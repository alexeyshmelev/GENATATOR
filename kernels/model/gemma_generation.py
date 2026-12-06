"""Prepared native Gemma generation: split-Q1 short graph and chronological long loop."""
from contextlib import contextmanager,ExitStack
from types import MethodType
import torch
from genatator_core.gpt_head import T5GemmaSegmentationHead
from kernels.selected.core import method
from kernels.model.gemma_attention import AttentionScope,explicit_attention

class AnchoredGraph:
 def __init__(self,head,projected):
  assert type(head) is T5GemmaSegmentationHead and not head.training and 1<projected.shape[1]<=head.context_size
  self.head=head;self.N=projected.shape[1];self.encoder=projected.clone();self.cache,self.first=self.prefill(projected)
  for layer in self.cache.self_attention_cache.layers:
   def update(owner,keys,values,cache_kwargs=None):
    owner.keys.index_copy_(2,cache_kwargs['cache_position'],keys.to(owner.keys.dtype));owner.values.index_copy_(2,cache_kwargs['cache_position'],values.to(owner.values.dtype))
    return owner.keys,owner.values
   layer.update=MethodType(update,layer)
  self.targets=tuple(getattr(layer,field) for name in ('self_attention_cache','cross_attention_cache') for layer in getattr(self.cache,name).layers for field in ('keys','values'))
  self.position=torch.ones((1,),device=projected.device,dtype=torch.long);self.previous=self.first.argmax(-1).clone()
  self.mask=torch.full((1,1,1,head.context_size),torch.finfo(projected.dtype).min,device=projected.device,dtype=projected.dtype);self.mask[...,0]=0
  self.output=torch.empty((1,self.N,2),device=projected.device,dtype=self.first.dtype)
  stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
   for _ in range(3):self.step()
  torch.cuda.current_stream().wait_stream(stream);self.graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(self.graph,stream=stream):self.step()
  torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
 def prefill(self,projected):
  head=self.head;cache=head._new_generation_cache(device=projected.device,dtype=projected.dtype);cache=head._prepare_generation_cache(cache)
  token=head._bos_embedding(device=projected.device).to(dtype=projected.dtype);position=torch.zeros((1,),device=projected.device,dtype=torch.long)
  out=head.decoder(inputs_embeds=token,attention_mask=head._bounded_generation_self_attention_mask(filled_length=1,cache_length=head.context_size,device=projected.device,dtype=token.dtype),position_ids=position.unsqueeze(0),cache_position=position,encoder_hidden_states=projected,encoder_attention_mask=head._unmasked_cross_attention(),past_key_values=cache,use_cache=True)
  return out.past_key_values,head.classifier(out.last_hidden_state[:,-1:,:])
 def step(self):
  with AttentionScope(self.head).scope():return self.native_step()
 def native_step(self):
  head=self.head
  inputs=head.label_embedding(self.previous).to(dtype=self.encoder.dtype)
  if head.add_encoder_to_decoder_input:inputs=inputs+self.encoder.index_select(1,self.position-1)
  self.mask.index_fill_(-1,self.position,0)
  out=head.decoder(inputs_embeds=inputs,attention_mask={'sliding_attention':self.mask},position_ids=self.position.unsqueeze(0),cache_position=self.position,encoder_hidden_states=self.encoder,encoder_attention_mask=head._unmasked_cross_attention(),past_key_values=self.cache,use_cache=True)
  logits=head.classifier(out.last_hidden_state[:,-1:,:]);self.output.index_copy_(1,self.position,logits);self.previous.copy_(logits.argmax(-1));self.position.add_(1)
 def predict(self,projected):
  fresh,first=self.prefill(projected)
  sources=tuple(getattr(layer,field) for name in ('self_attention_cache','cross_attention_cache') for layer in getattr(fresh,name).layers for field in ('keys','values'))
  for source,target in zip(sources,self.targets):target.copy_(source)
  self.encoder.copy_(projected);self.position.fill_(1);self.previous.copy_(first.argmax(-1));self.mask.fill_(torch.finfo(projected.dtype).min);self.mask[...,0]=0;self.output[:,:1].copy_(first)
  for _ in range(self.N-1):self.graph.replay()
  return self.output.clone()
 def close(self):
  torch.cuda.synchronize()
  if hasattr(self,'graph'):self.graph.reset()
  cache=getattr(self,'cache',None)
  if cache is not None:
   for layer in cache.self_attention_cache.layers:
    if 'update' in layer.__dict__:delattr(layer,'update')
  self.cache=None;self.targets=();self.encoder=None;self.output=None;self.previous=None;self.mask=None;self.position=None;self.head=None

class ChronologicalGeneration:
    def __init__(self,head,*,original=None):
        self.head=head
        self.original=head._generate_single if original is None else original
    @contextmanager
    def cache_scope(self):
        original=self.head._new_generation_cache
        owned=[]
        def create(owner,**kwargs):
            cache=original(**kwargs)
            for layer in cache.self_attention_cache.layers:
                native=layer.update
                counter={'step':0}
                def update(owner,keys,values,cache_kwargs=None,_native=native,_counter=counter):
                    step=_counter['step'];_counter['step']+=1
                    if step>=owner.max_cache_len:return _native(keys,values,cache_kwargs)
                    if owner.device!=keys.device:
                        owner.device=keys.device;owner.keys=owner.keys.to(owner.device);owner.values=owner.values.to(owner.device)
                    owner.keys.index_copy_(2,cache_kwargs['cache_position'],keys.to(owner.keys.dtype))
                    owner.values.index_copy_(2,cache_kwargs['cache_position'],values.to(owner.values.dtype))
                    return owner.keys,owner.values
                layer.update=MethodType(update,layer);owned.append(layer)
            return cache
        try:
            with method(self.head,'_new_generation_cache',create):yield
        finally:
            for layer in owned:
                if 'update' in layer.__dict__:delattr(layer,'update')
    def predict(self,projected):
        with AttentionScope(self.head,explicit_attention).scope(),self.cache_scope():
            return self.original(projected)
