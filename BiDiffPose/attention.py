import torch.nn as nn
from timm.layers import DropPath
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, in_ch, out_ch, drop=0.):
        super().__init__()
        hidden_chs = in_ch *4
        self.fc1 = nn.Linear(in_ch, hidden_chs)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_chs, out_ch)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
    
class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=16, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.linear_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.linear_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.linear_v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x_1, x_2):
        B, N1, C = x_1.shape
        _, N2, _ = x_2.shape

        q = self.linear_q(x_1).reshape(B, N1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)  # [B, heads, N1, head_dim]
        k = self.linear_k(x_2).reshape(B, N2, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)  # [B, heads, N2, head_dim]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, heads, N1, N2]
        del q, k 
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        v = self.linear_v(x_2).reshape(B, N2, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)  # [B, heads, N2, head_dim]
        x = (attn @ v).transpose(1, 2).reshape(B, N1, C)  # [B, N1, C]
        del v, attn
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class FCAM(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0., drop_path=0., mlp_drop=0., ):
        super().__init__()
        self.norm_1 = nn.LayerNorm(dim)
        self.norm_2 = nn.LayerNorm(dim)

        self.attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=proj_drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm = nn.LayerNorm(dim)
        self.mlp = MLP(in_ch=dim, out_ch=dim, drop=mlp_drop)

    def forward(self, x_1, x_2):
        x = x_1 + self.drop_path(self.attn(self.norm_1(x_1), self.norm_2(x_2))) 
        x = x + self.drop_path(self.mlp(self.norm(x))) 
        return  x

class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads=16, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.linear_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.linear_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.linear_v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        q = self.linear_q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        k = self.linear_k(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale 
        del q, k
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        v = self.linear_v(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        del v, attn
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class FSAM(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0., drop_path=0., mlp_drop=0.):
        super().__init__()
        self.norm_1 = nn.LayerNorm(dim)

        self.attn = SelfAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=proj_drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm = nn.LayerNorm(dim)
        self.mlp = MLP(in_ch=dim, out_ch=dim, drop=mlp_drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm_1(x))) 
        x = x + self.drop_path(self.mlp(self.norm(x))) 
        return  x
