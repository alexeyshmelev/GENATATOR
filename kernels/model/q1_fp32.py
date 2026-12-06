"""Prepared FP32 one-query split-KV attention, two-pass stable reduction."""
import torch
import triton
import triton.language as tl

@triton.jit
def partial(Q,K,V,M,P,L:tl.constexpr,H:tl.constexpr,QH:tl.constexpr,KH:tl.constexpr,KT:tl.constexpr,VH:tl.constexpr,VT:tl.constexpr,MH:tl.constexpr,MT:tl.constexpr,HAS_MASK:tl.constexpr,SCALE:tl.constexpr,BK:tl.constexpr,S:tl.constexpr):
 h=tl.program_id(0);s=tl.program_id(1);r=s*BK+tl.arange(0,BK);d=tl.arange(0,64)
 q=tl.load(Q+h*QH+d);k=tl.load(K+h*KH+r[:,None]*KT+d[None,:],r[:,None]<L,0)
 scores=tl.sum(k*q[None,:],axis=1)*SCALE
 if HAS_MASK:
  bias=tl.load(M+h*MH+r*MT,r<L,float('-inf'))
  scores=tl.where(bias>-3.0e38,scores+bias,float('-inf'))
 scores=tl.where(r<L,scores,float('-inf'));maximum=tl.max(scores,axis=0)
 probability=tl.where((r<L)&(scores!=float('-inf')),tl.exp2((scores-maximum)*1.4426950408889634),0.)
 values=tl.load(V+h*VH+r[:,None]*VT+d[None,:],r[:,None]<L,0)
 numerator=tl.sum(probability[:,None]*values,axis=0);denominator=tl.sum(probability,axis=0)
 base=(h*S+s)*66;tl.store(P+base+d,numerator);tl.store(P+base+64,maximum);tl.store(P+base+65,denominator)

@triton.jit
def merge(P,O,S:tl.constexpr,BS:tl.constexpr):
 h=tl.program_id(0);s=tl.arange(0,BS);d=tl.arange(0,64);base=(h*S+s)*66
 maximum=tl.load(P+base+64,s<S,float('-inf'));global_max=tl.max(maximum,axis=0)
 weights=tl.where(s<S,tl.exp2((maximum-global_max)*1.4426950408889634),0.)
 denominator=tl.sum(weights*tl.load(P+base+65,s<S,0.),axis=0)
 numerator=tl.load(P+base[:,None]+d[None,:],s[:,None]<S,0.)
 output=tl.sum(numerator*weights[:,None],axis=0)/denominator;tl.store(O+h*64+d,output)

def split_attention(q,k,v,mask=None,scale=.125):
 h=q.shape[1];length=k.shape[-2];block=64 if length<=2048 else 128;splits=triton.cdiv(length,block)
 parts=torch.empty((h,splits,66),device=q.device,dtype=torch.float32);output=torch.empty((1,h,1,64),device=q.device,dtype=torch.float32)
 mh=mask.stride(-3) if mask is not None and mask.shape[-3]!=1 else 0;mt=mask.stride(-1) if mask is not None else 0
 partial[(h,splits)](q,k,v,q if mask is None else mask,parts,length,h,q.stride(1),k.stride(1),k.stride(2),v.stride(1),v.stride(2),mh,mt,mask is not None,scale,block,splits,num_warps=4,enable_fp_fusion=False)
 merge[(h,)](parts,output,splits,triton.next_power_of_2(splits),num_warps=4,enable_fp_fusion=False)
 return output
