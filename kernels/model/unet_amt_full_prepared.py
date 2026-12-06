"""Inactive candidate AMT U-Net full-output encoder graph composition."""
import torch
from transformers.modeling_outputs import TokenClassifierOutput
from kernels.model.unet_amt_prepared import prepare_amt_unet
from kernels.model.amt_annotation_prepared import AMTEncoderPlan


def owned(value):return value.detach().cpu().contiguous().clone() if isinstance(value,torch.Tensor) else value

def public_close(expected,actual):
    if expected is None or actual is None:return expected is actual
    return expected.shape==actual.shape and expected.dtype==actual.dtype and bool(torch.isfinite(actual).all()) and float((actual-expected).abs().max())<=.004

class FullUNetPlan:
    def __init__(self,current,encoder,previous_policy):
        self.current=current;self.encoder=encoder;self.previous_policy=previous_policy;self.closed=False;self.model=current.model
        self.metadata=dict(current.metadata);self.metadata.update(encoder=dict(encoder.metadata) if encoder is not None else {'enabled':False},full_model_batch=1,serial_UNet_loops_native=True)
    def predict_cpu(self,row_id):
        if self.closed:raise RuntimeError('Prepared AMT U-Net is closed')
        if self.encoder is None or not self.encoder.metadata['enabled']:return self.current.predict_cpu(row_id)
        with torch.no_grad(),torch.autocast('cuda',enabled=False),self.encoder.scope(row_id):
            output=self.model(**self.current.rows[row_id]['gpu'])
            return TokenClassifierOutput(logits=owned(output.logits),loss=owned(output.loss))
    __call__=predict_cpu
    def close(self):
        if self.closed:return
        if self.encoder is not None:self.encoder.close()
        self.current.close();self.model.amt.memory_cell.model.config.reference_compile=self.previous_policy;self.closed=True
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def prepare_amt_unet_full(model,rows,*,profile,hidden_size):
    previous=model.amt.memory_cell.model.config.reference_compile
    current=prepare_amt_unet(model,rows,profile=profile,hidden_size=hidden_size);encoder=None
    try:
        if current.enabled:
            encoder=AMTEncoderPlan(model,rows,mode='fp16x3')
            if encoder.metadata['enabled']:
                with torch.no_grad(),torch.autocast('cuda',enabled=False):
                    for row_id in rows:
                        reference=current.predict_cpu(row_id)
                        with encoder.scope(row_id):output=model(**current.rows[row_id]['gpu'])
                        logits,loss=owned(output.logits),owned(output.loss)
                        if not public_close(reference.logits,logits) or not public_close(reference.loss,loss) or not torch.equal(reference.logits>=0,logits>=0):
                            encoder.close();encoder.metadata.update(enabled=False,fallback_reason='full_UNet_public_preparation_gate_failed');break
        return FullUNetPlan(current,encoder,previous)
    except BaseException:
        if encoder is not None:encoder.close()
        current.close();model.amt.memory_cell.model.config.reference_compile=previous
        raise
