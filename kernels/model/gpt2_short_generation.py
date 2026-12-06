"""One fixed real-N GPT2 pre-context graph, with native positions and prepared masks."""
from types import MethodType
from contextlib import contextmanager,ExitStack
import torch
from transformers.cache_utils import StaticCache,EncoderDecoderCache
from kernels.model.gpt2_generation import GPT2GenerationScope

class ShortGraph:
    def __init__(self,head,projected):
        assert 5<=projected.shape[1]<=head.context_size and projected.shape[0]==1 and projected.dtype==torch.float32
        self.head=head;self.N=projected.shape[1];self.encoder=projected.clone();fresh,first=self.prefill(projected)
        static=StaticCache(config=head.decoder.config,max_batch_size=1,max_cache_len=self.N,device=projected.device,dtype=projected.dtype)
        self.cache=EncoderDecoderCache(static,fresh.cross_attention_cache);self.cache.is_updated=dict(fresh.is_updated)
        self.cross_targets=tuple(getattr(layer,name) for layer in self.cache.cross_attention_cache.layers for name in ('keys','values'))
        self.position=torch.ones((1,),device=projected.device,dtype=torch.long);self.previous=first.argmax(-1).clone();self.mask=projected.new_full((1,1,1,self.N),torch.finfo(projected.dtype).min);self.mask[...,0]=0;self.output=projected.new_empty((1,self.N,2));self.reset(fresh,first,projected)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.step()
        torch.cuda.current_stream().wait_stream(stream);self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):self.step()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
    def prefill(self,projected):
        head=self.head;cache=head._new_generation_cache(device=projected.device,dtype=projected.dtype);position=torch.zeros((1,),device=projected.device,dtype=torch.long)
        output=head.decoder(inputs_embeds=head._bos_embedding(device=projected.device).to(projected.dtype),attention_mask=None,position_ids=position.unsqueeze(0),cache_position=position,encoder_hidden_states=projected,encoder_attention_mask=None,past_key_values=cache,use_cache=True)
        return output.past_key_values,head.classifier(output.last_hidden_state[:,-1:,:])
    def reset(self,fresh,first,projected):
        for source,target in zip(fresh.self_attention_cache.layers,self.cache.self_attention_cache.layers):
            target.keys.zero_();target.values.zero_();target.keys[:,:,:1,:].copy_(source.keys);target.values[:,:,:1,:].copy_(source.values)
        sources=tuple(getattr(layer,name) for layer in fresh.cross_attention_cache.layers for name in ('keys','values'))
        for source,target in zip(sources,self.cross_targets):target.copy_(source)
        self.encoder.copy_(projected);self.position.fill_(1);self.previous.copy_(first.argmax(-1));self.mask.fill_(torch.finfo(projected.dtype).min);self.mask[...,0]=0;self.output[:,:1,:].copy_(first)
    def step(self):
        head=self.head;decoder=head.decoder;inputs=head.label_embedding(self.previous).to(self.encoder.dtype)
        if head.add_encoder_to_decoder_input:inputs=inputs+self.encoder.index_select(1,self.position-1)
        hidden=decoder.drop(inputs+decoder.wpe(self.position.unsqueeze(0)));self.mask.index_fill_(-1,self.position,0)
        with GPT2GenerationScope(head).scope():
            for block in decoder.h:
                hidden=block(hidden,past_key_value=self.cache,cache_position=self.position,attention_mask=self.mask,head_mask=None,encoder_hidden_states=self.encoder,encoder_attention_mask=None,use_cache=True,output_attentions=False)[0]
        hidden=decoder.ln_f(hidden);logits=head.classifier(hidden);self.output.index_copy_(1,self.position,logits);self.previous.copy_(logits.argmax(-1));self.position.add_(1)
    def predict(self,projected):
        fresh,first=self.prefill(projected);self.reset(fresh,first,projected)
        for _ in range(self.N-1):self.graph.replay()
        return self.output.clone()
    def close(self):
        torch.cuda.synchronize()
        if hasattr(self,'graph'):self.graph.reset()
        self.cache=None;self.cross_targets=();self.encoder=None;self.output=None;self.previous=None;self.position=None;self.mask=None;self.head=None
