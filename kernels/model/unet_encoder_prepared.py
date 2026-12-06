"""Prepared B1 plain U-Net encoder replay; original sample/chunk/head loops remain native."""
from contextlib import contextmanager,ExitStack
import torch
from transformers.modeling_outputs import BaseModelOutput,TokenClassifierOutput
from kernels.selected.core import Captured,PreparedLinearWeights,method,copy_rows,eager_encoder
from kernels.selected.ops import residual_scope,geglu_scope
from kernels.model.pointwise_lanes.api import Leaves
from kernels.model.residual_norm_bf16.api import Leaf as Fixed
from kernels.model.residual_norm_bf16_native_tails.api import Leaf as Tail

def owned(x):return None if x is None else x.detach().cpu().contiguous().clone()
class EncoderBody:
    def __init__(self,plan,length,history):
        self.plan=plan;self.length=length;self.history=history
        self.indices=torch.arange(length,device=next(plan.model.parameters()).device);self.cu=torch.tensor([0,length],device=self.indices.device,dtype=torch.int32)
    def __call__(self,ids,mask):
        p=self.plan
        with ExitStack() as stack:
            if p.mode=='eager_R7':
                stack.enter_context(eager_encoder(p.encoder));stack.enter_context(p.weights.scope())
                if self.length>=21:
                    stack.enter_context(residual_scope(p.encoder,p.fixed if self.length in (44,1024) else p.tail));stack.enter_context(geglu_scope(p.encoder,p.leaves))
            out=p.original(input_ids=ids.flatten(),attention_mask=mask,indices=self.indices,cu_seqlens=self.cu,max_seqlen=self.length,batch_size=1,seq_len=self.length,output_hidden_states=self.history,output_attentions=False,return_dict=True)
        result={'hidden':out.last_hidden_state.unsqueeze(0)}
        if self.history:
            for i,x in enumerate(out.hidden_states):result['history_'+str(i)]=x.unsqueeze(0)
        return result

class EncoderPlan:
    def __init__(self,model,rows,mode='eager_R7'):
        assert mode in ('eager_R7','stock_graph');self.mode=mode;self.model=model;self.encoder=model.hidden_backbone._encoder();self.original=self.encoder.forward
        self.owned=copy_rows(rows,next(model.parameters()).device);self.calls={};self.captures={};self.closed=False;self.metrics={}
        self.weights=PreparedLinearWeights(self.encoder) if mode=='eager_R7' else None
        self.fixed=Fixed();self.tail=Tail();self.leaves=Leaves()
        try:
            for row_id,item in self.owned.items():
                calls=[]
                def collect(owner,*a,**kw):
                    assert not a and kw['input_ids'] is not None and kw['input_ids'].shape[0]==1 and bool(kw['attention_mask'].all())
                    out=self.original(**kw)
                    calls.append({'ids':kw['input_ids'].clone(),'mask':kw['attention_mask'].clone(),'history':kw['output_hidden_states'],
                      'expected':{'hidden':owned(out.last_hidden_state),**{'history_'+str(i):owned(x) for i,x in enumerate(out.hidden_states or ())}}})
                    return out
                with method(self.encoder,'forward',collect):self.model(**item['gpu'])
                self.calls[row_id]=calls
                for call in calls:
                    key=(call['ids'].shape[1],call['history'])
                    if key not in self.captures:self.captures[key]=Captured(EncoderBody(self,*key),{'ids':call['ids'],'mask':call['mask']})
        except BaseException:self.close();raise
    @contextmanager
    def scope(self,row_id):
        assert not self.closed;cursor=[0];calls=self.calls[row_id]
        def forward(owner,*a,**kw):
            expected=calls[cursor[0]];cursor[0]+=1;ids=kw['input_ids'];mask=kw['attention_mask'];key=(ids.shape[1],kw['output_hidden_states'])
            assert ids.shape==expected['ids'].shape and mask.shape==expected['mask'].shape
            captured=self.captures[key];captured.static_args['ids'].copy_(ids);captured.static_args['mask'].copy_(mask);captured.graph.replay()
            values={k:v.clone() for k,v in captured.outputs.items()}
            histories=tuple(values['history_'+str(i)] for i in range(len(values)-1)) if key[1] else None
            return BaseModelOutput(last_hidden_state=values['hidden'],hidden_states=histories)
        with method(self.encoder,'forward',forward):yield
        assert cursor[0]==len(calls)
    def predict(self,row_id):
        with self.scope(row_id):return self.model(**self.owned[row_id]['gpu'])
    def predict_cpu(self,row_id):
        out=self.predict(row_id);return TokenClassifierOutput(logits=owned(out.logits),loss=owned(out.loss))
    def close(self):
        if self.closed:return
        for captured in self.captures.values():captured.close()
        if self.weights is not None:self.weights.close()
        self.closed=True

def _raw(a,b):
    return a is None and b is None or a is not None and b is not None and bool(torch.equal(a.detach().contiguous().reshape(-1).view(torch.uint8),b.detach().contiguous().reshape(-1).view(torch.uint8)))

class PreparedUNet:
    def __init__(self,model,rows,profile,inner=None,reason=None):
        self.model=model;self.inner=inner;self.rows=copy_rows(rows,next(model.parameters()).device);self.closed=False
        self.metadata={'profile':profile,'route':'prepared_native_encoder' if inner is not None else 'native','admitted_rows':len(rows) if inner is not None else 0,'fallback_reason':reason}
        if inner is not None:
            self.metadata.update(mode=inner.mode,encoder_graphs=len(inner.captures),segments={i:[c['ids'].shape[1] for c in calls] for i,calls in inner.calls.items()})
    def predict_cpu(self,row_id):
        if self.closed:raise RuntimeError('Prepared U-Net plan is closed')
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            if self.inner is not None:return self.inner.predict_cpu(row_id)
            out=self.model(**self.rows[row_id]['gpu']);return TokenClassifierOutput(logits=owned(out.logits),loss=owned(out.loss))
    __call__=predict_cpu
    def close(self):
        if self.closed:return
        if self.inner is not None:self.inner.close()
        self.rows.clear();self.closed=True
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def prepare_plain_unet(model,rows,*,profile,hidden_size):
    from genatator_core.token_models import TokenClassifierWithUNet
    for row_id,row in rows.items():
        ids=row.get('input_ids')
        if not isinstance(ids,torch.Tensor) or ids.ndim!=2 or ids.shape[0]!=1:
            shape=None if not isinstance(ids,torch.Tensor) else tuple(ids.shape)
            raise ValueError(f'Prepared U-Net requires whole-model batch size 1 and rank-2 input_ids; row {row_id!r} has shape {shape}')
    compatible=(type(model) is TokenClassifierWithUNet and not model.training and model.hidden_size==hidden_size and model.hidden_backbone.backbone_kind=='moderngena'
                and model.num_labels==5 and model.unet_chunk_size==8192 and model.unet_cycles==1
                and next(model.parameters()).device.type=='cuda' and torch.cuda.get_device_capability(next(model.parameters()).device)==(8,0))
    if not compatible:return PreparedUNet(model,rows,profile,reason='outside_verified_B1_plain_UNet_configuration')
    encoder=model.hidden_backbone._encoder();before=encoder.config.reference_compile
    mode='eager_R7' if before is False and hidden_size==768 else 'stock_graph'
    inner=None
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        # Native warmup preserves the builder's normal None -> True resolution.
        snapshot=copy_rows(rows,next(model.parameters()).device)
        expected={i:(owned(out.logits),owned(out.loss)) for i,item in snapshot.items() for out in (model(**item['gpu']),)}
        try:
            inner=EncoderPlan(model,{i:item['gpu'] for i,item in snapshot.items()},mode)
            for calls in inner.calls.values():
                for call in calls:
                    capture=inner.captures[(call['ids'].shape[1],call['history'])]
                    capture.static_args['ids'].copy_(call['ids']);capture.static_args['mask'].copy_(call['mask']);capture.graph.replay();torch.cuda.synchronize()
                    if not all(_raw(call['expected'][k],owned(v)) for k,v in capture.outputs.items()):raise ValueError('encoder_raw_admission_failed')
            for i in rows:
                out=inner.predict_cpu(i)
                if not _raw(expected[i][0],out.logits) or not _raw(expected[i][1],out.loss):raise ValueError('whole_UNet_raw_admission_failed')
            for calls in inner.calls.values():
                for call in calls:call['expected'].clear()
            plan=PreparedUNet(model,rows,profile,inner)
            plan.metadata.update(reference_compile_before=before,reference_compile_resolved=encoder.config.reference_compile,raw_preparation_admission=True)
            return plan
        except Exception as error:
            if inner is not None:inner.close()
            return PreparedUNet(model,rows,profile,reason=type(error).__name__+': '+str(error))
