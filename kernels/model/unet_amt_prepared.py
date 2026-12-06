"""Exact FP32 AMT U-Net DPFP scope; no role/state/head loop replacement."""
from contextlib import contextmanager,ExitStack
import torch
from transformers.modeling_outputs import TokenClassifierOutput
from kernels.selected.core import copy_rows
from kernels.model.pointwise_lanes.api import Leaves
from kernels.model.unet_encoder_prepared import owned,_raw

class AMTUNetPlan:
    def __init__(self,model,rows,profile,enabled=False,reason=None):
        self.model=model;self.rows=copy_rows(rows,next(model.parameters()).device);self.enabled=enabled;self.closed=False;self.kernel=Leaves() if enabled else None
        self.layers=tuple(model.amt.memory_cell.get_layers()) if enabled else ()
        self.metadata={'profile':profile,'route':'exact_FP32_DPFP' if enabled else 'native_FP32','admitted_rows':len(rows) if enabled else 0,'fallback_reason':reason,'tokens':[20,1024],'all_other_role_lengths_native':True,'all_Wz_updates_native':True}
    @contextmanager
    def scope(self,check=False):
        with ExitStack() as stack:
            for layer in self.layers:
                previous=layer.phi
                def phi(x,_native=previous):
                    eligible=x.ndim==4 and x.dtype==torch.float32 and x.shape[:2]==(1,1) and x.shape[-1]==64 and x.shape[-2] in (20,1024)
                    if not eligible:return _native(x)
                    out=self.kernel.dpfp(x)
                    if check and not _raw(out,_native(x)):raise ValueError('AMT_DPFP_raw_admission_failed')
                    return out
                layer.phi=phi;stack.callback(setattr,layer,'phi',previous)
            yield
    def predict_cpu(self,row_id):
        if self.closed:raise RuntimeError('Prepared U-Net plan is closed')
        with torch.no_grad(),torch.autocast('cuda',enabled=False),self.scope():
            out=self.model(**self.rows[row_id]['gpu']);return TokenClassifierOutput(logits=owned(out.logits),loss=owned(out.loss))
    __call__=predict_cpu
    def close(self):
        if self.closed:return
        self.rows.clear();self.closed=True
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def prepare_amt_unet(model,rows,*,profile,hidden_size):
    from genatator_core.amt_models import AMTTokenClassifier
    for row_id,row in rows.items():
        ids=row.get('input_ids')
        if not isinstance(ids,torch.Tensor) or ids.ndim!=2 or ids.shape[0]!=1:
            raise ValueError(f'Prepared U-Net requires whole-model batch size 1 and rank-2 input_ids; row {row_id!r}')
    compatible=(type(model) is AMTTokenClassifier and not model.training and model.use_unet and not model.encoder_only and model.hidden_size==hidden_size
                and model.num_labels==5 and model.unet_chunk_size==8192 and model.unet_cycles==1 and next(model.parameters()).device.type=='cuda'
                and torch.cuda.get_device_capability(next(model.parameters()).device)==(8,0) and all(p.dtype==torch.float32 for p in model.parameters()))
    if not compatible:return AMTUNetPlan(model,rows,profile,reason='outside_verified_B1_FP32_AMT_UNet_configuration')
    plan=AMTUNetPlan(model,rows,profile,True)
    with torch.no_grad(),torch.autocast('cuda',enabled=False):
        for row_id,item in plan.rows.items():
            native=model(**item['gpu']);expected=(owned(native.logits),owned(native.loss))
            if not all(x is None or bool(torch.isfinite(x).all()) for x in expected):plan.close();return AMTUNetPlan(model,rows,profile,reason='nonfinite_native_output')
            try:
                with plan.scope(check=True):out=model(**item['gpu'])
                if not _raw(expected[0],owned(out.logits)) or not _raw(expected[1],owned(out.loss)):raise ValueError('AMT_public_raw_admission_failed')
            except Exception as error:plan.close();return AMTUNetPlan(model,rows,profile,reason=type(error).__name__+': '+str(error))
    plan.metadata['raw_preparation_admission']=True;return plan
