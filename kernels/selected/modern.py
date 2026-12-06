"""Selected ModernGENA Direct/RMT computation, separate from verification scripts."""
from contextlib import ExitStack
import torch
from genatator_core.sequence_models import get_word_embeddings,_special_token_positions,_binary_sequence_loss,_sequence_labels
from kernels.model.pointwise_lanes.api import Leaves
from kernels.model.residual_norm_bf16.api import Leaf as Fixed768
from kernels.model.residual_norm_bf16_native_tails.api import Leaf as Tail768
from kernels.model.residual_norm_bf16_h1024.api import Leaf as Fixed1024
from kernels.model.residual_norm_bf16_h1024_native_tails.api import Leaf as Tail1024
from .core import PreparedPlan,PreparedLinearWeights,NativeEntry,copy_rows,capture,eager_encoder
from .ops import residual_scope,geglu_scope

class NativeEagerEntry(NativeEntry):
    def __init__(self,model,batch,precision,config,restore):super().__init__(model,batch,precision);self.config=config;self.restore=restore
    def predict_cpu(self):
        self.config.reference_compile=False
        try:return super().predict_cpu()
        finally:self.config.reference_compile=self.restore

class ModernBody(torch.nn.Module):
    def __init__(self,model,profile,lengths,positions,identity,cu,weights,leaves,fixed,tail):
        super().__init__();self.model=model;self.profile=profile;self.lengths=lengths;self.positions=positions;self.identity=identity;self.cu=cu;self.weights=weights;self.leaves=leaves;self.fixed=fixed;self.tail=tail;self.training=False
        self.encoder=model.model._encoder() if profile.family=='rmt' else model.hidden_backbone._encoder();self.active=torch.zeros(1,device=identity.device,dtype=torch.long)
    def encode(self,role,**kwargs):
        length=self.lengths[role]
        use_norm=(length>=21) if self.profile.size=='base' else 21<=length<=1024
        use_geglu=use_norm
        with ExitStack() as stack:
            if use_norm:stack.enter_context(residual_scope(self.encoder,self.fixed if length in (1024,44) else self.tail))
            if use_geglu:stack.enter_context(geglu_scope(self.encoder,self.leaves))
            return self.encoder(**kwargs)
    def forward(self,ids,mask,labels=None):
        model=self.model;result={}
        with self.weights.scope():
            if self.profile.family=='rmt':
                embeddings=get_word_embeddings(model.model,context='RMT.sequence.forward');memory=embeddings(model.mem_token_ids).unsqueeze(0).expand(1,-1,-1)
                for role,length in enumerate(self.lengths):
                    if model.bptt_depth>-1 and len(self.lengths)-role>model.bptt_depth:memory=memory.detach()
                    segment=ids[role];segment_mask=segment.ne(model.pad_token_id).long();embedded=embeddings(segment);embedded=torch.cat((embedded[:,:1],memory.index_select(0,self.active),embedded[:,1+model.num_mem_tokens:]),dim=1)
                    hidden=self.encode(role,input_ids=None,inputs_embeds=embedded.view(-1,model.hidden_size)[:length],attention_mask=segment_mask,indices=self.identity[:length],cu_seqlens=self.cu[length],max_seqlen=length,batch_size=1,seq_len=model.segment_size,output_hidden_states=False,output_attentions=False,return_dict=True).last_hidden_state
                    memory=memory.index_copy(0,self.active,hidden[1:1+model.num_mem_tokens].unsqueeze(0));result.update({f'input_{role}':embedded,f'hidden_{role}':hidden,f'memory_{role}':memory,f'mask_{role}':segment_mask})
            else:
                length=self.lengths[0];hidden=self.encode(0,input_ids=ids.flatten()[:length],attention_mask=mask,indices=self.identity[:length],cu_seqlens=self.cu[length],max_seqlen=length,batch_size=1,seq_len=mask.shape[1],output_hidden_states=False,output_attentions=False,return_dict=True).last_hidden_state;result['hidden_0']=hidden
            pooled=hidden.unsqueeze(0)[torch.arange(1,device=hidden.device),self.positions];logits=model.classifier(pooled);return dict(result,logits=logits,loss=_binary_sequence_loss(logits,labels))

def prepare_modern(model,profile,rows):
    device=next(model.parameters()).device;owned=copy_rows(rows,device);entries={};graphs={};resources=[];lengths_by_id={}
    encoder=model.model._encoder() if profile.family=='rmt' else model.hidden_backbone._encoder()
    original_compile=encoder.config.reference_compile
    try:
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False),eager_encoder(encoder):
            # Native warm planning establishes the largest rotary layout before any
            # captured program holds its addresses. It is not a numerical audit.
            first=max(owned,key=lambda i:int(owned[i]['cpu']['attention_mask'].sum()));model(**owned[first]['gpu'])
            weights=PreparedLinearWeights(model);resources.append(weights);leaves=Leaves();fixed=Fixed768() if profile.size=='base' else Fixed1024();tail=Tail768() if profile.size=='base' else Tail1024()
            identity=torch.arange(1024,device=device,dtype=torch.long);lens=torch.arange(1025,dtype=torch.int32);cu=torch.stack((torch.zeros_like(lens),lens),dim=1).to(device)
            for row_id,row in owned.items():
                cpu,gpu=row['cpu'],row['gpu']
                if profile.family=='rmt':
                    roles=model._segments(gpu['input_ids'],gpu.get('attention_mask'));segments=tuple(torch.stack(role) for role in roles);lengths=tuple(int(s.ne(model.pad_token_id).sum()) for s in segments);ids=torch.stack(segments);positions=_special_token_positions(segments[-1],int(model.cls_token.item()),attention_mask=segments[-1].ne(model.pad_token_id),token_name='CLS')
                else:
                    active=cpu['attention_mask'][0].bool();length=int(active.sum())
                    if not bool(active[:length].all()) or bool(active[length:].any()):entries[row_id]=NativeEagerEntry(model,gpu,profile.configured_precision,encoder.config,original_compile);continue
                    lengths=(length,);ids=gpu['input_ids'];positions=_special_token_positions(cpu['input_ids'],int(model.cls_token_id.item()),attention_mask=cpu['attention_mask'],token_name='CLS').to(device)
                labels=_sequence_labels(gpu.get('transcript_type'),gpu.get('labels'));key=(lengths,None if labels is None else (tuple(labels.shape),labels.dtype),tuple(positions.cpu().tolist()));args={'ids':ids,'mask':gpu['attention_mask'],'labels':labels};lengths_by_id[row_id]=lengths
                if key not in graphs:
                    body=ModernBody(model,profile,lengths,positions,identity,cu,weights,leaves,fixed,tail);graphs[key]=capture(body,args);resources.append(graphs[key])
                entries[row_id]=graphs[key].entry(args)
        return PreparedPlan(entries,resources,{'profile':profile.name,'recipe':'R7_exact_GeGLU_owned_BF16_head','graph_count':len(graphs),'role_lengths':lengths_by_id})
    except BaseException:
        for resource in reversed(resources):
            try:resource.close()
            except BaseException:pass
        raise
