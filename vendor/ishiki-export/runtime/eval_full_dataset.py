import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
class TransposeLast(nn.Module):
    def forward(self, x): return x.transpose(-2, -1)

class SamePad(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.remove = 1 if kernel_size % 2 == 0 else 0
    def forward(self, x):
        return x[:, :, :-self.remove] if self.remove > 0 else x

class FastFairseqSelfAttention(nn.Module):
    def __init__(self, embed_dim=1024, num_heads=16):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)

class FastFairseqEncoderLayer(nn.Module):
    def __init__(self, embed_dim=1024, ffn_dim=4096, num_heads=16):
        super().__init__()
        self.self_attn = FastFairseqSelfAttention(embed_dim, num_heads)
        self.self_attn_layer_norm = nn.LayerNorm(embed_dim)
        self.fc1 = nn.Linear(embed_dim, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, embed_dim)
        self.final_layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        r = x
        x = F.layer_norm(x.float(), (1024,), self.self_attn_layer_norm.weight.float(), self.self_attn_layer_norm.bias.float()).type_as(r)
        x = r + self.self_attn(x)
        r = x
        x = F.layer_norm(x.float(), (1024,), self.final_layer_norm.weight.float(), self.final_layer_norm.bias.float()).type_as(r)
        x = r + self.fc2(F.gelu(self.fc1(x)))
        return x

class FastFairseqWav2Vec2(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = [(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2
        blocks = []
        in_d = 1
        for out_d, k, s in cfg:
            blocks.append(nn.Sequential(
                nn.Conv1d(in_d, out_d, k, stride=s, bias=True),
                nn.Dropout(0.0),
                nn.Sequential(TransposeLast(), nn.LayerNorm(out_d, elementwise_affine=True), TransposeLast()),
                nn.GELU(),
            ))
            in_d = out_d
        self.feature_extractor = nn.Module()
        self.feature_extractor.conv_layers = nn.ModuleList(blocks)
        self.layer_norm = nn.LayerNorm(512)
        self.post_extract_proj = nn.Linear(512, 1024)
        self.encoder = nn.Module()
        pos_conv = nn.Conv1d(1024, 1024, kernel_size=128, padding=64, groups=16)
        pos_conv = nn.utils.weight_norm(pos_conv, name='weight', dim=2)
        self.encoder.pos_conv = nn.Sequential(pos_conv, SamePad(128), nn.GELU())
        self.encoder.layers = nn.ModuleList([FastFairseqEncoderLayer() for _ in range(24)])
        self.encoder.layer_norm = nn.LayerNorm(1024)

    def forward(self, source, mask=False, features_only=True):
        x = source.unsqueeze(1)
        for conv in self.feature_extractor.conv_layers:
            x = conv[0](x)
            x = F.layer_norm(x.transpose(-2, -1).float(), (512,), conv[2][1].weight.float(), conv[2][1].bias.float()).transpose(-2, -1).type_as(x)
            x = F.gelu(x)
        x = x.transpose(1, 2)
        x = F.layer_norm(x.float(), (512,), self.layer_norm.weight.float(), self.layer_norm.bias.float())
        x = self.post_extract_proj(x)
        x = x + self.encoder.pos_conv(x.transpose(1, 2)).transpose(1, 2)
        with torch.amp.autocast('cuda', dtype=torch.float16):
            for layer in self.encoder.layers:
                x = layer(x)
        x = F.layer_norm(x.float(), (1024,), self.encoder.layer_norm.weight.float(), self.encoder.layer_norm.bias.float())
        return {'x': x}

def run_aasist_from_ssl(model, ssl_feat):
    x = model.LL(ssl_feat)
    x = x.transpose(1, 2).unsqueeze(dim=1)
    x = F.max_pool2d(x, (3, 3))
    x = model.first_bn(x)
    x = model.selu(x)
    x = model.encoder(x)
    x = model.first_bn1(x)
    x = model.selu(x)
    w = model.attention(x)
    w1 = F.softmax(w, dim=-1)
    m_s = torch.sum(x * w1, dim=-1)
    e_S = m_s.transpose(1, 2) + model.pos_S
    gat_S = model.GAT_layer_S(e_S)
    out_S = model.pool_S(gat_S)
    w2 = F.softmax(w, dim=-2)
    m1 = torch.sum(x * w2, dim=-2)
    e_T = m1.transpose(1, 2)
    gat_T = model.GAT_layer_T(e_T)
    out_T = model.pool_T(gat_T)
    out_T1, out_S1, master1 = model.HtrgGAT_layer_ST11(out_T, out_S, master=model.master1)
    out_S1 = model.pool_hS1(out_S1)
    out_T1 = model.pool_hT1(out_T1)
    out_T_aug, out_S_aug, master_aug = model.HtrgGAT_layer_ST12(out_T1, out_S1, master=master1)
    out_T1 = out_T1 + out_T_aug
    out_S1 = out_S1 + out_S_aug
    master1 = master1 + master_aug
    out_T2, out_S2, master2 = model.HtrgGAT_layer_ST21(out_T, out_S, master=model.master2)
    out_S2 = model.pool_hS2(out_S2)
    out_T2 = model.pool_hT2(out_T2)
    out_T_aug, out_S_aug, master_aug = model.HtrgGAT_layer_ST22(out_T2, out_S2, master=master2)
    out_T2 = out_T2 + out_T_aug
    out_S2 = out_S2 + out_S_aug
    master2 = master2 + master_aug
    out_T = torch.max(out_T1, out_T2)
    out_S = torch.max(out_S1, out_S2)
    master = torch.max(master1, master2)
    T_max, _ = torch.max(torch.abs(out_T), dim=1)
    T_avg = torch.mean(out_T, dim=1)
    S_max, _ = torch.max(torch.abs(out_S), dim=1)
    S_avg = torch.mean(out_S, dim=1)
    last_hidden = torch.cat([T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)
    logits = model.out_layer(last_hidden)
    return logits, last_hidden

def compute_c_stft_gpu(wav_batch, win):
    rms = torch.sqrt(torch.mean(wav_batch ** 2, dim=-1, keepdim=True) + 1e-8)
    w = wav_batch / rms
    mag = stft_abs(w,512,160,400,win,center=False)[:, 1:257, :400]
    log_mag = torch.log(mag.view(w.size(0), 64, 4, 400).mean(dim=2) + 1e-5)
    log_mag = (log_mag - log_mag.mean(dim=(-2, -1), keepdim=True)) / (log_mag.std(dim=(-2, -1), keepdim=True) + 1e-5)
    return torch.cat([log_mag.mean(dim=-1), log_mag.std(dim=-1)], dim=1)


def stft_abs(x,n_fft,hop_length,win_length,window,center=True):
    import numpy as np
    k=np.arange(n_fft//2+1,dtype=np.float64)[:,None]
    n=np.arange(n_fft,dtype=np.float64)[None,:]
    phi=2.0*np.pi*k*n/n_fft
    left=(n_fft-win_length)//2
    w=np.pad(0.5-0.5*np.cos(2*np.pi*np.arange(win_length)/win_length),(left,n_fft-win_length-left))
    bank=torch.tensor(np.concatenate((np.cos(phi),-np.sin(phi)),axis=0)*w[None,:],dtype=torch.float32,device=x.device)
    z=x[:,None,:]
    if center:z=F.pad(z,(n_fft//2,n_fft//2),mode="reflect")
    res=F.conv1d(z,bank[:,None,:],stride=hop_length)
    a,b=res.chunk(2,dim=1)
    return torch.sqrt(a*a+b*b)
