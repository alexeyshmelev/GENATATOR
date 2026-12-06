"""Owned corrected FP16 cuBLAS projections with FP32 accumulators and outputs.

Master parameters remain FP32. Qualification is performed while preparing a
frozen plan; graph replay contains no Python precision or range checks.
"""
from kernels.model.aot import aot_library
from contextlib import contextmanager,ExitStack
import ctypes
import torch
from kernels.selected.core import method

class CorrectedProjection:
    def __init__(self,model):
        self.records=[];self.qualified={};self.witnesses={};self.calls=0;self.native_fallback_calls=0;self.scratch={};self.handle=ctypes.c_void_p()
        for index,wrapper in enumerate(model.amt.memory_cell.get_layers()):
            layer=wrapper.layer
            for name,module in (('QKV',layer.attn.Wqkv),('attention_Wo',layer.attn.Wo),('Wi',layer.mlp.Wi),('Wo',layer.mlp.Wo)):
                high=module.weight.detach().to(torch.float16).contiguous()
                low=((module.weight.detach()-high.float())*2048.).to(torch.float16).contiguous()
                self.records.append((index,name,module,torch.cat((low,high),dim=1).contiguous()))
        self.workspace=torch.empty(32*1024**2,device=next(model.parameters()).device,dtype=torch.uint8)
        self.library=ctypes.CDLL(str(aot_library("amt_projection/cublas_ec.cu", "libec.so", cublas=True)))
        self.library.ec_create.argtypes=[ctypes.POINTER(ctypes.c_void_p),ctypes.c_void_p,ctypes.c_size_t];self.library.ec_create.restype=ctypes.c_int
        self.library.ec_launch.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*3+[ctypes.c_size_t];self.library.ec_launch.restype=ctypes.c_int
        self.library.ec_destroy.argtypes=[ctypes.c_void_p];self.library.ec_destroy.restype=ctypes.c_int
        status=self.library.ec_create(ctypes.byref(self.handle),self.workspace.data_ptr(),self.workspace.numel())
        if status:raise RuntimeError('Corrected projection setup '+str(status))
    def linear(self,inputs,weight):
        shape=inputs.shape;left=inputs.reshape(-1,shape[-1]);m,k=left.shape;n=weight.shape[0]
        if (m,k) not in self.scratch:self.scratch[(m,k)]=torch.empty((m,2*k),device=inputs.device,dtype=torch.float16)
        output=torch.empty((m,n),device=inputs.device,dtype=torch.float32)
        status=self.library.ec_launch(self.handle,left.data_ptr(),weight.data_ptr(),self.scratch[(m,k)].data_ptr(),output.data_ptr(),m,n,k,torch.cuda.current_stream().cuda_stream)
        if status:raise RuntimeError('Corrected projection recording '+str(status))
        self.calls+=1
        return output.view(*shape[:-1],n)
    @contextmanager
    def scope(self,predicate=None,qualify=False,qualified_only=False):
        with ExitStack() as stack:
            for index,name,module,weight in self.records:
                original=module.forward
                def forward(owner,inputs,_weight=weight,_key=(index,name),_original=original):
                    if predicate is not None and not predicate():return _original(inputs)
                    key=(*_key,tuple(inputs.shape))
                    if qualify:
                        nonzero=inputs.detach().abs();positive=nonzero[nonzero!=0]
                        finite=bool(torch.isfinite(inputs).all()) and bool(torch.isfinite(_weight).all())
                        maximum=float(nonzero.max());minimum=float(positive.min()) if positive.numel() else 0.
                        safe=finite and inputs.is_contiguous() and maximum<=32768 and owner.bias is None and _weight.is_contiguous()
                        self.qualified[key]=self.qualified.get(key,True) and safe
                        self.witnesses[str(key)]={'finite':finite,'contiguous':inputs.is_contiguous(),'maximum_abs':maximum,'minimum_nonzero_abs':minimum,'qualified':self.qualified[key]}
                    if qualified_only and not self.qualified.get(key,False):self.native_fallback_calls+=1;return _original(inputs)
                    return self.linear(inputs,_weight)
                stack.enter_context(method(module,'forward',forward))
            yield
    def close(self):
        torch.cuda.synchronize()
        if self.handle.value:self.library.ec_destroy(self.handle);self.handle=ctypes.c_void_p()
        self.records.clear();self.scratch.clear();self.workspace=None
