"""Prepared operation/lifetime machinery. Prediction contains no validation scans."""
from contextlib import contextmanager,ExitStack
from types import MethodType
import torch
from transformers.modeling_outputs import SequenceClassifierOutput
from kernels.model.native import _map

def owned_cpu(value):return _map(value,lambda x:x.detach().cpu().contiguous().clone())
def copy_rows(rows,device):
    result={}
    for i,row in rows.items():
        cpu={k:v.detach().cpu().contiguous().clone() if isinstance(v,torch.Tensor) else v for k,v in row.items()};result[i]={'cpu':cpu,'gpu':{k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in cpu.items()}}
    return result

@contextmanager
def eager_encoder(encoder):
    previous=encoder.config.reference_compile;encoder.config.reference_compile=False
    try:yield
    finally:encoder.config.reference_compile=previous

@contextmanager
def method(owner,name,function):
    existed=name in owner.__dict__;previous=owner.__dict__.get(name);setattr(owner,name,MethodType(function,owner))
    try:yield
    finally:
        if existed:setattr(owner,name,previous)
        else:delattr(owner,name)

class ReplayEntry:
    def __init__(self,capture,args):
        self.graph=capture.graph;self.copies=tuple((value,capture.static_args[key]) for key,value in args.items() if isinstance(value,torch.Tensor));self.logits=capture.outputs['logits'];self.loss=capture.outputs.get('loss')
    def predict_cpu(self):
        for source,target in self.copies:target.copy_(source)
        self.graph.replay()
        return SequenceClassifierOutput(logits=self.logits.detach().cpu().contiguous().clone(),loss=self.loss.detach().cpu().contiguous().clone())

class UnlabeledReplayEntry(ReplayEntry):
    def predict_cpu(self):
        for source,target in self.copies:target.copy_(source)
        self.graph.replay()
        return SequenceClassifierOutput(logits=self.logits.detach().cpu().contiguous().clone())

class Captured:
    def __init__(self,body,args):
        self.body=body;self.static_args=_map(args,lambda x:x.detach().clone());stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):body(**self.static_args)
        torch.cuda.current_stream().wait_stream(stream);self.graph=torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(self.graph,stream=stream):self.outputs=body(**self.static_args)
            torch.cuda.current_stream().wait_stream(stream);self.graph.replay();torch.cuda.synchronize()
        except BaseException:self.close();raise
    def entry(self,args):return (ReplayEntry if self.outputs.get('loss') is not None else UnlabeledReplayEntry)(self,args)
    def close(self):
        torch.cuda.synchronize();self.graph.reset();self.outputs=None;self.static_args=None;self.body=None

def capture(body,args):return Captured(body,args)

class NativeEntry:
    def __init__(self,model,batch,precision):self.model=model;self.batch=batch;self.precision=precision
    def predict_cpu(self):
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.precision=='BF16 autocast',cache_enabled=False):return owned_cpu(self.model(**self.batch))

class PreparedPlan:
    def __init__(self,entries,resources=(),metadata=None):self._entries=entries;self._resources=list(resources);self.metadata=metadata or {}
    def predict_cpu(self,row_id):return self._entries[row_id].predict_cpu()
    __call__=predict_cpu
    def close(self):
        torch.cuda.synchronize();self._entries.clear()
        for resource in reversed(self._resources):
            if hasattr(resource,'close'):resource.close()
        self._resources.clear()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()

class PreparedLinearWeights:
    def __init__(self,model):
        self.rows=[];cache={}
        with torch.no_grad(),torch.autocast('cuda',enabled=False):
            for module in model.modules():
                if type(module) is torch.nn.Linear:
                    values=[]
                    for tensor in (module.weight,module.bias):
                        if tensor is None:values.append(None)
                        else:
                            key=id(tensor)
                            if key not in cache:cache[key]=tensor.detach().to(torch.bfloat16)
                            values.append(cache[key])
                    self.rows.append((module,*values))
        self.buffers=cache
    @contextmanager
    def scope(self):
        with ExitStack() as stack:
            for module,weight,bias in self.rows:
                def forward(owner,inputs,_weight=weight,_bias=bias):
                    with torch.autocast('cuda',enabled=False):return torch.nn.functional.linear(inputs.to(torch.bfloat16),_weight,_bias)
                stack.enter_context(method(module,'forward',forward))
            yield
    def close(self):torch.cuda.synchronize();self.rows.clear();self.buffers.clear()
