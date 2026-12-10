"""Educational decoder-only Transformer; randomly initialized weights only."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class CausalAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.heads=cfg['heads']; self.width=cfg['d_model']//self.heads
        self.qkv=nn.Linear(cfg['d_model'],3*cfg['d_model']); self.out=nn.Linear(cfg['d_model'],cfg['d_model'])
        self.dropout=nn.Dropout(cfg['dropout'])

    def forward(self, x, attention_mask):
        b,t,d=x.shape
        q,k,v=self.qkv(x).chunk(3,dim=-1)
        q,k,v=[a.view(b,t,self.heads,self.width).transpose(1,2) for a in (q,k,v)]
        scores=(q@k.transpose(-2,-1))/math.sqrt(self.width)
        allowed=torch.ones(t,t,dtype=torch.bool,device=x.device).tril()[None,None,:,:]
        if attention_mask is not None: allowed=allowed & attention_mask[:,None,None,:].bool()
        weights=self.dropout(scores.masked_fill(~allowed,float('-inf')).softmax(dim=-1))
        return self.out((weights@v).transpose(1,2).contiguous().view(b,t,d))


class DecoderBlock(nn.Module):
    def __init__(self,cfg):
        super().__init__(); d=cfg['d_model']; self.norm1=nn.LayerNorm(d); self.norm2=nn.LayerNorm(d)
        self.attention=CausalAttention(cfg); self.dropout=nn.Dropout(cfg['dropout'])
        self.mlp=nn.Sequential(nn.Linear(d,cfg['ffn']),nn.GELU(),nn.Linear(cfg['ffn'],d))

    def forward(self,x,mask):
        x=x+self.dropout(self.attention(self.norm1(x),mask))
        return x+self.dropout(self.mlp(self.norm2(x)))


class TinyTransformer(nn.Module):
    def __init__(self,config):
        super().__init__(); self.config=dict(config); d=config['d_model']
        if d % config['heads']: raise ValueError('d_model must divide heads')
        self.token_embedding=nn.Embedding(config['vocab_size'],d)
        self.position_embedding=nn.Embedding(config['context'],d)
        self.dropout=nn.Dropout(config['dropout'])
        self.blocks=nn.ModuleList([DecoderBlock(config) for _ in range(config['layers'])])
        self.norm=nn.LayerNorm(d); self.lm_head=nn.Linear(d,config['vocab_size'],bias=False)

    def forward(self,input_ids,attention_mask=None):
        if input_ids.ndim!=2 or input_ids.size(1)>self.config['context']: raise ValueError('Input exceeds context or wrong rank')
        x=self.dropout(self.token_embedding(input_ids)+self.position_embedding(torch.arange(input_ids.size(1),device=input_ids.device)))
        for block in self.blocks: x=block(x,attention_mask)
        return self.lm_head(self.norm(x))


def target_loss(logits,labels):
    shifted=labels[:,1:].contiguous(); count=int((shifted!=-100).sum())
    if not count: raise ValueError('Batch has no target tokens')
    total=F.cross_entropy(logits[:,:-1,:].contiguous().view(-1,logits.size(-1)),shifted.view(-1),ignore_index=-100,reduction='sum')
    return total/count,count
