"""Private fixed H16 T1024 FP32 Q/K RoPE with native table preparation."""
from kernels.model.aot import aot_library
import ctypes
from contextlib import contextmanager,ExitStack
import torch
import torch.nn.functional as F
from kernels.selected.core import method
from kernels.model.amt_halo_attention import HaloAttention,halo_sdpa

BUILD=b'Torch2.5.1;SM80;B1-H16-T1024-D64;QK-pitch3072;BTHD-output1024;separate-RNE-products;alpha1-final-FFMA;bit-neg;no-V'
class Rope16:
    def __init__(self):
        self.library=ctypes.CDLL(str(aot_library("amt_projection/rope16.cu", "librope16.so")))
        self.library.rope_build_id.restype=ctypes.c_char_p
        assert self.library.rope_build_id()==BUILD
        self.library.rope_launch.argtypes=[ctypes.c_void_p]*6+[ctypes.c_size_t];self.library.rope_launch.restype=ctypes.c_int
        self.library.rope_attributes.argtypes=[ctypes.POINTER(ctypes.c_int)];self.library.rope_attributes.restype=ctypes.c_int
        attrs=(ctypes.c_int*4)();assert self.library.rope_attributes(attrs)==0 and attrs[0]==80
        self.attributes=dict(zip(('binary_version','registers','local_bytes','shared_bytes'),attrs))
    def __call__(self,q,k,table):
        assert q.shape==k.shape==(1,16,1024,64) and q.stride()==k.stride()==(3145728,64,3072,1) and q.dtype==k.dtype==torch.float32
        out_q=torch.empty_strided((1,16,1024,64),(1048576,64,1024,1),device=q.device,dtype=q.dtype)
        out_k=torch.empty_strided((1,16,1024,64),(1048576,64,1024,1),device=k.device,dtype=k.dtype)
        status=self.library.rope_launch(q.data_ptr(),k.data_ptr(),table[0].data_ptr(),table[1].data_ptr(),out_q.data_ptr(),out_k.data_ptr(),torch.cuda.current_stream().cuda_stream)
        if status:raise RuntimeError('H16 RoPE launch '+str(status))
        return out_q,out_k

class RopeHaloAttention(HaloAttention):
    """Module-local exact H16 RoPE with native global and halo local attention."""
    def __init__(self,body,rope_kernel,*,enabled=False):
        super().__init__(body,enabled=enabled);self.rope_kernel=rope_kernel;self.tables=[]
        if enabled:
            self.targets=tuple((index,layer.layer.attn) for index,layer in enumerate(body.layers))
            prototype=torch.empty((1,1024,3,16,64),device=body.positions[-1].device,dtype=torch.float32)
            for _,owner in self.targets:
                assert owner.num_heads==16 and owner.head_dim==64
                table=owner.rotary_emb(prototype,position_ids=body.positions[-1])
                assert all(x.dtype==torch.float32 and x.shape==(1,1024,64) and x.stride()==(65536,64,1) for x in table)
                assert all(torch.equal(x[...,:32].contiguous().view(torch.uint8),x[...,32:].contiguous().view(torch.uint8)) for x in table)
                self.tables.append(table)
    @contextmanager
    def scope(self):
        body=self.body
        with ExitStack() as stack:
            for index,owner in self.targets:
                original=owner.forward;table=self.tables[index]
                def forward(owner,hidden_states,output_attentions=False,_original=original,_table=table,**kw):
                    if body.current_role!=len(body.padded)-1 or output_attentions:return _original(hidden_states,output_attentions=output_attentions,**kw)
                    qkv=owner.Wqkv(hidden_states).view(1,-1,3,16,64)
                    q,k,v=qkv.transpose(3,1).unbind(dim=2);q,k=self.rope_kernel(q,k,_table)
                    if owner.local_attention!=(-1,-1):out=halo_sdpa(q,k,v,self.bias,self.zero,self.native_sdpa)
                    else:out=self.native_sdpa(q,k,v,attn_mask=kw['attention_mask'],dropout_p=0.)
                    out=out.transpose(1,2).contiguous().view(1,-1,owner.all_head_size)
                    return (owner.out_drop(owner.Wo(out)),)
                stack.enter_context(method(owner,'forward',forward))
            yield
