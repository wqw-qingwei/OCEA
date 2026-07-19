from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import copy
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .att_model import pack_wrapper, AttModel
from .blocknocnn import DANetHead

def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = F.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn


def subsequent_mask(size):
    attn_shape = (1, size, size)
    subsequent_mask = np.triu(np.ones(attn_shape), k=1).astype('uint8')
    return torch.from_numpy(subsequent_mask) == 0

class ContrastiveLoss(nn.Module):
    def __init__(self, init_temp=0.07, learnable=True):
        super().__init__()
        self.learnable = learnable
        
        if learnable:
            self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / init_temp))
        else:
            self.register_buffer('temperature', torch.tensor(init_temp))
            
    def forward(self, image_features, text_features):

        image_features = image_features.mean(dim=1)
        text_features = text_features.mean(dim=1)
        
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        
    
        if self.learnable:
            scale = self.logit_scale.exp()
            logits = scale * (image_features @ text_features.t())
        else:
            logits = (image_features @ text_features.t()) / self.temperature
            
   
        batch_size = image_features.shape[0]
        labels = torch.arange(batch_size, device=image_features.device)
        
        loss_i = F.cross_entropy(logits, labels)
        loss_t = F.cross_entropy(logits.t(), labels)
        
        return (loss_i + loss_t) / 2

class Transformer(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed, tgt_tag_embed,
                 d_model, src_attn, self_attn, feed_forward, dropout):
        super(Transformer, self).__init__()

        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.tgt_tag_embed = tgt_tag_embed

        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward

        self.sublayer = clones(SublayerConnection(d_model, dropout), 4)

        self.arfg = ARFGFusion(d_model, dropout)


    def forward(self, src, tgt, src_mask, tgt_mask,tag):
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask,tag)

    def encode(self, src, src_mask):
        x = self.src_embed(src)
        batch_size, seq_len, feat_dim = x.shape
        if seq_len == 98:
            split_x = x.chunk(2, dim=1)  
            x1, x2 = split_x  
            x = (x1 + x2)/2
        
        
        
        return self.encoder(x, src_mask)

    def decode(self, hidden_states, src_mask, tgt, tgt_mask, tag):
        tag_mask = tag.new_ones(tag.shape[:2], dtype=torch.long)
        tag_mask = tag_mask.unsqueeze(-2)
        #print(tag.shape)    
        tag = self.tgt_tag_embed(tag)
        
        batch_size_q = hidden_states.size(0)
        batch_size_k = tag.size(0)
        if batch_size_q==3*batch_size_k:
            
            expand_factor = batch_size_q // batch_size_k
            tag = tag.unsqueeze(1)  # (16, 1, 6, 512)
            tag = tag.expand(batch_size_k, expand_factor, tag.size(2), tag.size(3))  # (16, 3, 6, 512)
            tag = tag.contiguous().view(batch_size_q, tag.size(2), tag.size(3))  # (48, 6, 512)
            tag_mask = tag_mask.unsqueeze(1)  # (16, 1, 1, 6)
            tag_mask = tag_mask.expand(batch_size_k, expand_factor, tag_mask.size(2), tag_mask.size(3))  # (16, 3, 1, 6)
            tag_mask = tag_mask.contiguous().view(batch_size_q, tag_mask.size(2), tag_mask.size(3))  # (48, 1, 6)
         
        v = hidden_states
        tag = self.sublayer[0](tag, lambda tag: self.self_attn(tag, tag, tag, tag_mask))
        v_tag = self.sublayer[1](v, lambda v: self.src_attn(v, tag, tag, tag_mask))
        v_tag = self.sublayer[2](v_tag, self.feed_forward)
        
        
        v_tag, arfg_gate = self.arfg(xo=tag, xi=v_tag, ifeats=v, xo_mask=tag_mask, if_mask=src_mask) 
    
    
        
        embeddings = self.tgt_embed(tgt)
        embeddings = self.sublayer[3](embeddings, lambda tag: self.self_attn(embeddings, embeddings, embeddings, tgt_mask))

        return self.decoder(embeddings, v_tag, src_mask, tgt_mask),hidden_states,v_tag,embeddings


class Encoder(nn.Module):
    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.d_model)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(d_model, dropout), 2)
        self.d_model = d_model
        self.dualatt = DANetHead(512,512)

    def forward(self, x, mask):
        
        batch_size, seq_len, feat_dim = x.shape
        x_reshaped = x.permute(0, 2, 1)
        x_2d = x_reshaped.reshape(batch_size, feat_dim, 7, 7)
        
        f = self.dualatt(x_2d)
        
        batch_size, channels, height, width = x_2d.shape
        feat_flat = f.reshape(batch_size, channels, -1)
        features_restored = feat_flat.permute(0, 2, 1)
            
        
        x = self.sublayer[0](features_restored, lambda x: features_restored)
        return self.sublayer[1](x, self.feed_forward)

class SublayerConnection(nn.Module):
    def __init__(self, d_model, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))

class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class Decoder(nn.Module):
    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.d_model)
     
    def forward(self, x, hidden_states, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, hidden_states, src_mask, tgt_mask)
        return self.norm(x)


class DecoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, src_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.d_model = d_model
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(ConditionalSublayerConnection(d_model, dropout), 3)
    

    def forward(self, x, hidden_states, src_mask, tgt_mask):
        v = hidden_states
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, v, v, src_mask))
        
        return self.sublayer[2](x, self.feed_forward)
 
        
        
class ConditionalSublayerConnection(nn.Module):
    def __init__(self, d_model, dropout):
        super(ConditionalSublayerConnection, self).__init__()       
        self.norm = LayerNorm(d_model)      
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):       
        return x + self.dropout(sublayer(self.norm(x)))


class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)
        query, key, value = \
            [l(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
             for l, x in zip(self.linears, (query, key, value))]

        x, self.attn = attention(query, key, value, mask=mask, dropout=self.dropout)

        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)

class ARFGFusion(nn.Module):
    """
    ARFG: Adaptive Relevance Fusion Gate

    Xo: self-attended tag features,        [B, T_tag, D]
    If: original image features,           [B, N_img, D]
    Xi: tag-enhanced image features,       [B, N_img, D]

    output:
        Ie = gate * Xi + (1 - gate) * If
    """

    def __init__(self, d_model, dropout=0.1):
        super(ARFGFusion, self).__init__()

        self.tag_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )

        self.img_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )

    def masked_mean_pool(self, x, mask=None):
        """
        x:    [B, L, D]
        mask: [B, 1, L] or [B, L]
        """
        if mask is None:
            return x.mean(dim=1)

        if mask.dim() == 3:
            mask = mask.squeeze(1)  # [B, L]

        mask = mask.float().unsqueeze(-1)  # [B, L, 1]

        x = x * mask
        denom = mask.sum(dim=1).clamp(min=1e-6)

        return x.sum(dim=1) / denom

    def forward(self, xo, xi, ifeats, xo_mask=None, if_mask=None):
        """
        xo:     Xo, self-attended tag features
        xi:     Xi, tag-enhanced image features, namely v_tag
        ifeats: If, original image features, namely hidden_states
        """

        assert xi.shape == ifeats.shape, \
            f"xi and ifeats must have the same shape, got {xi.shape} and {ifeats.shape}"

        # MLP
        xo_proj = self.tag_mlp(xo)        # [B, T_tag, D]
        if_proj = self.img_mlp(ifeats)    # [B, N_img, D]

        # Pool
        xo_pool = self.masked_mean_pool(xo_proj, xo_mask)   # [B, D]
        if_pool = self.masked_mean_pool(if_proj, if_mask)   # [B, D]

        # Cosine similarity
        sim = F.cosine_similarity(xo_pool, if_pool, dim=-1)  # [B]

        # Sigmoid gate
        gate = torch.sigmoid(sim).view(-1, 1, 1)  # [B, 1, 1]

        # Weighted fusion
        ie = gate * xi + (1.0 - gate) * ifeats   # [B, N_img, D]

        return ie, gate


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class EncoderDecoder(AttModel):

    def make_model(self, tgt_vocab):
        c = copy.deepcopy
        attn = MultiHeadedAttention(self.num_heads, self.d_model)
        ff = PositionwiseFeedForward(self.d_model, self.d_ff, self.dropout)
        position = PositionalEncoding(self.d_model, self.dropout)
        model = Transformer(
            Encoder(EncoderLayer(self.d_model, c(attn), c(ff), self.dropout), self.num_layers),
            Decoder(
                DecoderLayer(self.d_model, c(attn), c(attn), c(ff), self.dropout), self.num_layers),
            lambda x: x,
            nn.Sequential(Embeddings(self.d_model, tgt_vocab), c(position)),
            nn.Sequential(Embeddings(self.d_model, tgt_vocab), c(position)),
            self.d_model, c(attn),c(attn), c(ff), self.dropout,)
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        return model

    def __init__(self, args, tokenizer):
        super(EncoderDecoder, self).__init__(args, tokenizer)
        self.args = args
        self.num_layers = args.num_layers
        self.d_model = args.d_model
        self.d_ff = args.d_ff
        self.num_heads = args.num_heads
        self.dropout = args.dropout

        tgt_vocab = self.vocab_size + 1

        self.contrastive_loss_fn = ContrastiveLoss(init_temp=0.07, learnable=True)
        self.model = self.make_model(tgt_vocab)
        self.logit = nn.Linear(args.d_model, tgt_vocab)

    def init_hidden(self, bsz):
        return []

    def _prepare_feature(self, fc_feats, att_feats, att_masks):

        att_feats, seq, att_masks, seq_mask = self._prepare_feature_forward(att_feats, att_masks)
        memory = self.model.encode(att_feats, att_masks)

        return fc_feats[..., :1], att_feats[..., :1], memory, att_masks

    def _prepare_feature_forward(self, att_feats, att_masks=None, seq=None):
        att_feats, att_masks = self.clip_att(att_feats, att_masks)
        if att_masks is not None:
            att_masks = None
        #print(f"att_masks: {att_masks}")
        att_feats = pack_wrapper(self.att_embed, att_feats, att_masks)

        if att_masks is None:
            att_masks = att_feats.new_ones(att_feats.shape[:2], dtype=torch.long)
        batch_size, seq_len = att_masks.shape
        if seq_len == 98:
            att_masks = att_masks[:, :seq_len//2]
        att_masks = att_masks.unsqueeze(-2)

        if seq is not None:
            seq = seq[:, :-1]
            seq_mask = (seq.data > 0)
            seq_mask[:, 0] += True

            seq_mask = seq_mask.unsqueeze(-2)
            seq_mask = seq_mask & subsequent_mask(seq.size(-1)).to(seq_mask)
        else:
            seq_mask = None

        return att_feats, seq, att_masks, seq_mask

    def _forward(self, fc_feats, att_feats, seq, tag, att_masks=None):
        att_feats, seq, att_masks, seq_mask = self._prepare_feature_forward(att_feats, att_masks, seq)
        out ,visual_feats,img_vtag,txt_feats= self.model(att_feats, seq, att_masks, seq_mask, tag)
        outputs = F.log_softmax(self.logit(out), dim=-1)
        con_loss = self.contrastive_loss_fn(visual_feats,txt_feats)
        return outputs,con_loss,img_vtag

    def core(self, it, fc_feats_ph, att_feats_ph, memory, state, mask,tag):
        if len(state) == 0:
            ys = it.unsqueeze(1)
        else:
            ys = torch.cat([state[0][0], it.unsqueeze(1)], dim=1)
        #print(tag.shape)
      #  print(tag)
      #  print(memory.shape)
      #  print(memory)

        
        out , _ ,_,_ = self.model.decode(memory, mask, ys, subsequent_mask(ys.size(1)).to(memory.device),tag)
        return out[:, -1], [ys.unsqueeze(0)]

