"""Prepared per-role RMT U-Net encoder replay with live memory and native padding."""
from contextlib import contextmanager,ExitStack
import torch
from transformers.modeling_outputs import BaseModelOutput,TokenClassifierOutput
from transformers.models.modernbert.modeling_modernbert import _pad_modernbert_output
from kernels.selected.core import Captured,PreparedLinearWeights,method,copy_rows
from kernels.selected.ops import residual_scope,geglu_scope
from kernels.model.pointwise_lanes.api import Leaves

def owned(x):return None if x is None else x.detach().cpu().contiguous().clone()
class Body:
    def __init__(self,p,call):
        self.p=p;self.physical=call['inputs'].shape[1];self.history=call['history']
        self.indices=call['mask'].flatten().nonzero().flatten();self.length=self.indices.numel();self.cu=torch.tensor([0,self.length],device=self.indices.device,dtype=torch.int32)
    def __call__(self,inputs,mask):
        p=self.p
        with ExitStack() as stack:
            if p.mode=='R7':
                stack.enter_context(p.weights.scope())
                if self.length>=21:stack.enter_context(residual_scope(p.encoder,p.fixed if self.length in (44,1024) else p.tail));stack.enter_context(geglu_scope(p.encoder,p.leaves))
            packed=inputs.reshape(-1,inputs.shape[-1]).index_select(0,self.indices)
            out=p.original(input_ids=None,inputs_embeds=packed,attention_mask=mask,indices=self.indices,cu_seqlens=self.cu,max_seqlen=self.length,batch_size=1,seq_len=self.physical,output_hidden_states=self.history,output_attentions=False,return_dict=True)
        pad=lambda x:_pad_modernbert_output(inputs=x,indices=self.indices,batch=1,seqlen=self.physical)
        values={'hidden':pad(out.last_hidden_state)}
        if self.history:
            for i,x in enumerate(out.hidden_states):values['history_'+str(i)]=pad(x)
        return values
class RMTPlan:
    def __init__(self,model,rows,mode=None):
        self.model=model;self.encoder=model.model._encoder();self.original=self.encoder.forward;self.mode=mode or ('R7' if self.encoder.config.reference_compile is False else 'native_graph')
        self.owned=copy_rows(rows,next(model.parameters()).device);self.calls={};self.captures={};self.closed=False
        if model.hidden_size==768:
            from kernels.model.residual_norm_bf16.api import Leaf as Fixed
            from kernels.model.residual_norm_bf16_native_tails.api import Leaf as Tail
        else:
            from kernels.model.residual_norm_bf16_h1024.api import Leaf as Fixed
            from kernels.model.residual_norm_bf16_h1024_native_tails.api import Leaf as Tail
        self.fixed=Fixed();self.tail=Tail();self.leaves=Leaves();self.weights=PreparedLinearWeights(self.encoder) if self.mode=='R7' else None
        try:
            for row_id,item in self.owned.items():
                calls=[]
                def collect(owner,*a,**kw):
                    assert not a and kw['input_ids'] is None and kw['inputs_embeds'].shape[0]==1
                    out=self.original(**kw);mask=kw['attention_mask'].clone();signature=(tuple(mask.shape),tuple(mask.detach().cpu().flatten().tolist()),kw['output_hidden_states'])
                    calls.append({'inputs':kw['inputs_embeds'].clone(),'mask':mask,'history':kw['output_hidden_states'],'key':signature,'active':int(mask.sum()),
                      'expected':{'hidden':owned(out.last_hidden_state),**{'history_'+str(i):owned(x) for i,x in enumerate(out.hidden_states or ())}}});return out
                with method(self.encoder,'forward',collect):model(**item['gpu'])
                self.calls[row_id]=calls
            # All native row witnesses must run before any graph owns rotary pointers.
            self.rotary_cache_refs=[value for module in self.encoder.modules() for name,value in vars(module).items() if ('cos_cached' in name or 'sin_cached' in name) and isinstance(value,torch.Tensor)]
            self.rotary_cache_witness=[{'shape':list(x.shape),'dtype':str(x.dtype),'pointer':x.data_ptr()} for x in self.rotary_cache_refs]
            for calls in self.calls.values():
                for call in calls:
                    if call['key'] not in self.captures:self.captures[call['key']]=Captured(Body(self,call),{'inputs':call['inputs'],'mask':call['mask']})
        except BaseException:self.close();raise
    @contextmanager
    def scope(self,row_id):
        cursor=[0]
        def forward(owner,*a,**kw):
            call=self.calls[row_id][cursor[0]];cursor[0]+=1;capture=self.captures[call['key']]
            # Copy the actual role embedding after native memory injection.
            capture.static_args['inputs'].copy_(kw['inputs_embeds']);capture.static_args['mask'].copy_(kw['attention_mask']);capture.graph.replay()
            values={k:v.clone() for k,v in capture.outputs.items()};hist=tuple(values['history_'+str(i)] for i in range(len(values)-1)) if call['history'] else None
            return BaseModelOutput(last_hidden_state=values['hidden'],hidden_states=hist)
        with method(self.encoder,'forward',forward):yield
        assert cursor[0]==len(self.calls[row_id])
    def predict(self,row_id):
        with self.scope(row_id):return self.model(**self.owned[row_id]['gpu'])
    def predict_cpu(self,row_id):
        out=self.predict(row_id);return TokenClassifierOutput(logits=owned(out.logits),loss=owned(out.loss))
    def close(self):
        if self.closed:return
        for capture in self.captures.values():capture.close()
        if self.weights is not None:self.weights.close()
        self.closed=True

def prepare_rmt_unet(model,rows,*,profile,hidden_size):
    from genatator_core.legacy_rmt import RMTEncoderForLetterLevelTokenClassificationUNETsegmentedRepeater as NativeRMT
    from kernels.model.unet_encoder_prepared import PreparedUNet,_raw
    for row_id,row in rows.items():
        ids=row.get('input_ids')
        if not isinstance(ids,torch.Tensor) or ids.ndim!=2 or ids.shape[0]!=1:
            shape=None if not isinstance(ids,torch.Tensor) else tuple(ids.shape)
            raise ValueError(f'Prepared U-Net requires whole-model batch size 1 and rank-2 input_ids; row {row_id!r} has shape {shape}')
    compatible=(type(model) is NativeRMT and not model.training and not model.encoder_only and model.hidden_size==hidden_size
                and model.model.backbone_kind=='moderngena' and model.num_labels==5 and model.num_mem_tokens==20
                and model.rmt_segment_size==1024 and model.unet_chunk_size==8192 and model.cycles==1
                and next(model.parameters()).device.type=='cuda' and torch.cuda.get_device_capability(next(model.parameters()).device)==(8,0))
    if not compatible:return PreparedUNet(model,rows,profile,reason='outside_verified_B1_RMT_UNet_configuration')
    encoder=model.model._encoder();before=encoder.config.reference_compile;inner=None
    # Base R7 and Large native math are the independently qualified strategies.
    mode='R7' if hidden_size==768 and before is False else 'native_graph'
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        snapshot=copy_rows(rows,next(model.parameters()).device)
        expected={i:(owned(out.logits),owned(out.loss)) for i,item in snapshot.items() for out in (model(**item['gpu']),)}
        try:
            inner=RMTPlan(model,{i:item['gpu'] for i,item in snapshot.items()},mode=mode)
            for calls in inner.calls.values():
                for call in calls:
                    capture=inner.captures[call['key']];capture.static_args['inputs'].copy_(call['inputs']);capture.static_args['mask'].copy_(call['mask']);capture.graph.replay();torch.cuda.synchronize()
                    if not all(_raw(call['expected'][k],owned(v)) for k,v in capture.outputs.items()):raise ValueError('RMT_role_history_raw_admission_failed')
            for i in rows:
                out=inner.predict_cpu(i)
                if not _raw(expected[i][0],out.logits) or not _raw(expected[i][1],out.loss):raise ValueError('RMT_public_raw_admission_failed')
            segments={i:[c['active'] for c in calls] for i,calls in inner.calls.items()}
            for calls in inner.calls.values():
                for call in calls:call['expected'].clear()
            plan=PreparedUNet(model,rows,profile);plan.inner=inner
            plan.metadata.update(route='prepared_native_RMT_roles',admitted_rows=len(rows),mode=mode,encoder_graphs=len(inner.captures),segments=segments,
                                 rotary_tensors_retained=len(inner.rotary_cache_refs),raw_preparation_admission=True,reference_compile_before=before,reference_compile_resolved=encoder.config.reference_compile)
            return plan
        except Exception as error:
            if inner is not None:inner.close()
            return PreparedUNet(model,rows,profile,reason=type(error).__name__+': '+str(error))
