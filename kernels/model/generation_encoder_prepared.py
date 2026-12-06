"""Inference-only native FP32 annotation encoder graph scopes.

Calls are collected through the original .generate and original expansion;
only _generate_single is temporarily replaced during witness collection.
All native witnesses precede captures, preserving rotary table ownership.
"""
from contextlib import contextmanager
import torch
from transformers.modeling_outputs import BaseModelOutput
from kernels.selected.core import Captured, copy_rows, method
from kernels.model.unet_encoder_prepared import EncoderBody, _raw
from kernels.model.unet_rmt_prepared import Body as RMTBody


def cpu(value):
    return value.detach().cpu().contiguous().clone()


class GenerationEncoderPlan:
    def __init__(self, model, rows, *, recurrent=False, max_shapes=32):
        if model.training or torch.is_grad_enabled() or torch.is_autocast_enabled():
            raise ValueError('Generation encoder preparation requires eval/no_grad/native FP32')
        if not rows or len(rows)>32:
            raise ValueError('Encoder preparation budget supports 1 to 32 frozen rows')
        if any(parameter.dtype!=torch.float32 for parameter in model.parameters()):
            raise ValueError('Generation encoder requires native FP32 master parameters')
        self.model=model;self.recurrent=recurrent
        self.encoder=model.rmt_encoder.model._encoder() if recurrent else model.hidden_backbone._encoder()
        self.original=self.encoder.forward;self.mode='native_graph' if recurrent else 'stock_graph'
        self.calls={};self.captures={};self.closed=False;self.weights=None
        self.owned=copy_rows(rows,next(model.parameters()).device);self.projected={}
        try:
            for row_id,item in self.owned.items():
                calls=[]
                def collect(owner,*pos,**kw):
                    assert not pos
                    out=self.original(**kw);mask=kw['attention_mask'].clone();history=kw['output_hidden_states']
                    expected={'hidden':cpu(out.last_hidden_state),**{'history_'+str(i):cpu(x) for i,x in enumerate(out.hidden_states or ())}}
                    if recurrent:
                        assert kw['input_ids'] is None and kw['inputs_embeds'].shape[0]==1
                        key=(tuple(mask.shape),tuple(mask.detach().cpu().flatten().tolist()),history)
                        calls.append({'inputs':kw['inputs_embeds'].clone(),'mask':mask,'history':history,'key':key,'expected':expected,'active':int(mask.sum())})
                    else:
                        ids=kw['input_ids'];assert ids.shape[0]==1 and bool(mask.all())
                        calls.append({'ids':ids.clone(),'mask':mask,'history':history,'key':(ids.shape[1],history),'expected':expected,'active':int(mask.sum())})
                    return out
                def observe(owner,projected):
                    self.projected[row_id]=cpu(projected)
                    return projected.new_zeros((1,projected.shape[1],2))
                with method(self.encoder,'forward',collect),method(model.gpt_head,'_generate_single',observe):
                    model.generate(**item['gpu'])
                self.calls[row_id]=calls
            keys={call['key'] for calls in self.calls.values() for call in calls}
            if len(keys)>max_shapes or sum(map(len,self.calls.values()))>256:
                raise ValueError('Encoder role/shape preparation budget exceeded')
            self.rotary_cache_refs=[value for module in self.encoder.modules() for name,value in vars(module).items() if ('cos_cached' in name or 'sin_cached' in name) and isinstance(value,torch.Tensor)]
            for calls in self.calls.values():
                for call in calls:
                    if call['key'] not in self.captures:
                        if recurrent:
                            body=RMTBody(self,call);arguments={'inputs':call['inputs'],'mask':call['mask']}
                        else:
                            body=EncoderBody(self,*call['key']);arguments={'ids':call['ids'],'mask':call['mask']}
                        self.captures[call['key']]=Captured(body,arguments)
            # Independently audit every full native role and all returned history.
            for calls in self.calls.values():
                for call in calls:
                    capture=self.captures[call['key']]
                    for key,value in capture.static_args.items():value.copy_(call[key])
                    capture.graph.replay();torch.cuda.synchronize()
                    if not all(_raw(call['expected'][key],cpu(value)) for key,value in capture.outputs.items()):
                        raise ValueError('Native encoder role/history raw admission failed')
            for row_id,item in self.owned.items():
                projected={}
                def observe(owner,value):
                    projected['value']=cpu(value);return value.new_zeros((1,value.shape[1],2))
                with self.scope(row_id),method(model.gpt_head,'_generate_single',observe):model.generate(**item['gpu'])
                if not _raw(self.projected[row_id],projected['value']):
                    raise ValueError('Native complete projected encoder raw admission failed')
            for calls in self.calls.values():
                for call in calls:call['expected'].clear()
            self.metadata={'mode':self.mode,'graphs':len(self.captures),'segments':{i:[c['active'] for c in calls] for i,calls in self.calls.items()},'full_role_and_history_raw':True,'complete_projected_encoder_raw':True,'precision':'native standalone FP32','reference_compile':self.encoder.config.reference_compile,'rotary_tensors_retained':len(self.rotary_cache_refs)}
        except BaseException:
            self.close();raise

    @contextmanager
    def scope(self,row_id):
        if self.closed:raise RuntimeError('Generation encoder plan is closed')
        cursor=[0];calls=self.calls[row_id]
        def forward(owner,*pos,**kw):
            call=calls[cursor[0]];cursor[0]+=1;capture=self.captures[call['key']]
            source=kw['inputs_embeds'] if self.recurrent else kw['input_ids'];key='inputs' if self.recurrent else 'ids'
            assert source.shape==capture.static_args[key].shape and kw['attention_mask'].shape==call['mask'].shape
            capture.static_args[key].copy_(source);capture.static_args['mask'].copy_(kw['attention_mask']);capture.graph.replay()
            values={key:value.clone() for key,value in capture.outputs.items()}
            history=tuple(values['history_'+str(i)] for i in range(len(values)-1)) if call['history'] else None
            return BaseModelOutput(last_hidden_state=values['hidden'],hidden_states=history)
        with method(self.encoder,'forward',forward):yield
        assert cursor[0]==len(calls)

    def close(self):
        if self.closed:return
        for capture in self.captures.values():capture.close()
        self.captures.clear();self.calls.clear();self.owned.clear();self.projected.clear();self.rotary_cache_refs=[];self.closed=True
