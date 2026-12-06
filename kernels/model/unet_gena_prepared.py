"""Native BERT encoder graph bridge; no ModernBERT metadata or R7 operations."""
from contextlib import contextmanager
import torch
from transformers.modeling_outputs import BaseModelOutput,TokenClassifierOutput
from kernels.selected.core import Captured,copy_rows,method
from kernels.model.unet_encoder_prepared import PreparedUNet,owned,_raw

class Body:
    def __init__(self,plan,history):self.plan=plan;self.history=history
    def __call__(self,ids,mask,types=None):
        out=self.plan.original(input_ids=ids,attention_mask=mask,token_type_ids=types,inputs_embeds=None,output_hidden_states=self.history,return_dict=True)
        result={'hidden':out.last_hidden_state}
        for i,x in enumerate(out.hidden_states or ()):result['history_'+str(i)]=x
        return result
class GenaPlan:
    def __init__(self,model,rows):
        self.model=model;self.encoder=model.hidden_backbone._encoder();self.original=self.encoder.forward;self.mode='native_BERT_graph';self.owned=copy_rows(rows,next(model.parameters()).device);self.calls={};self.captures={};self.closed=False
        try:
            for row_id,item in self.owned.items():
                calls=[]
                def collect(owner,*a,**kw):
                    out=self.original(*a,**kw);types=kw.get('token_type_ids');key=(tuple(kw['input_ids'].shape),kw['output_hidden_states'],types is not None)
                    calls.append({'ids':kw['input_ids'].clone(),'mask':kw['attention_mask'].clone(),'types':None if types is None else types.clone(),'history':kw['output_hidden_states'],'key':key,
                        'expected':{'hidden':owned(out.last_hidden_state),**{'history_'+str(i):owned(x) for i,x in enumerate(out.hidden_states or ())}}});return out
                with method(self.encoder,'forward',collect):model(**item['gpu'])
                self.calls[row_id]=calls
            for calls in self.calls.values():
                for call in calls:
                    if call['key'] not in self.captures:self.captures[call['key']]=Captured(Body(self,call['history']),{k:call[k] for k in ('ids','mask','types')})
        except BaseException:self.close();raise
    @contextmanager
    def scope(self,row_id):
        cursor=[0]
        def forward(owner,*a,**kw):
            call=self.calls[row_id][cursor[0]];cursor[0]+=1;cap=self.captures[call['key']]
            for k,value in (('ids',kw['input_ids']),('mask',kw['attention_mask']),('types',kw.get('token_type_ids'))):
                if value is not None:cap.static_args[k].copy_(value)
            cap.graph.replay();out={k:v.clone() for k,v in cap.outputs.items()};hist=tuple(out['history_'+str(i)] for i in range(len(out)-1)) if call['history'] else None
            return BaseModelOutput(last_hidden_state=out['hidden'],hidden_states=hist)
        with method(self.encoder,'forward',forward):yield
        assert cursor[0]==len(self.calls[row_id])
    def predict_cpu(self,row_id):
        with self.scope(row_id):out=self.model(**self.owned[row_id]['gpu'])
        return TokenClassifierOutput(logits=owned(out.logits),loss=owned(out.loss))
    def close(self):
        if self.closed:return
        for cap in self.captures.values():cap.close()
        self.closed=True

def prepare_gena_unet(model,rows,*,profile,hidden_size):
    from genatator_core.token_models import TokenClassifierWithUNet
    for row_id,row in rows.items():
        ids=row.get('input_ids')
        if not isinstance(ids,torch.Tensor) or ids.ndim!=2 or ids.shape[0]!=1:raise ValueError(f'Prepared U-Net requires whole-model batch size 1 and rank-2 input_ids; row {row_id!r}')
    compatible=(type(model) is TokenClassifierWithUNet and not model.training and model.hidden_size==hidden_size and model.hidden_backbone.backbone_kind=='gena'
                and model.hidden_backbone.context_limit()==512 and model.num_labels==5 and model.unet_chunk_size==8192 and model.unet_cycles==1 and next(model.parameters()).device.type=='cuda' and torch.cuda.get_device_capability(next(model.parameters()).device)==(8,0))
    if not compatible:return PreparedUNet(model,rows,profile,reason='outside_verified_B1_GENA_UNet_configuration')
    inner=None
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        snapshot=copy_rows(rows,next(model.parameters()).device);expected={i:(owned(out.logits),owned(out.loss)) for i,item in snapshot.items() for out in (model(**item['gpu']),)}
        try:
            inner=GenaPlan(model,{i:item['gpu'] for i,item in snapshot.items()})
            for calls in inner.calls.values():
                for call in calls:
                    cap=inner.captures[call['key']]
                    for k in ('ids','mask','types'):
                        if call[k] is not None:cap.static_args[k].copy_(call[k])
                    cap.graph.replay();torch.cuda.synchronize()
                    if not all(_raw(call['expected'][k],owned(v)) for k,v in cap.outputs.items()):raise ValueError('GENA_encoder_history_raw_admission_failed')
            for i in rows:
                out=inner.predict_cpu(i)
                if not _raw(expected[i][0],out.logits) or not _raw(expected[i][1],out.loss):raise ValueError('GENA_public_raw_admission_failed')
            segments={i:[c['ids'].shape[1] for c in calls] for i,calls in inner.calls.items()}
            for calls in inner.calls.values():
                for call in calls:call['expected'].clear()
            plan=PreparedUNet(model,rows,profile);plan.inner=inner;plan.metadata.update(route='prepared_native_BERT_encoder',admitted_rows=len(rows),mode=inner.mode,segments=segments,encoder_graphs=len(inner.captures),raw_preparation_admission=True);return plan
        except Exception as error:
            if inner is not None:inner.close()
            return PreparedUNet(model,rows,profile,reason=type(error).__name__+': '+str(error))
