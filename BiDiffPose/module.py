import math
import torch
import torch.nn as nn

from timm.layers import DropPath
# 
from BiDiffPose.attention import MLP, SelfAttention, FSAM, FCAM

class TimeConditionalSelfAttnBlock(nn.Module):
    def __init__(self, x_in_ch, cond_ch, num_heads, attn_drop=0., proj_drop=0., drop_path=0., mlp_drop=0.):
        super().__init__()
        self.x_proj1 = nn.Linear(x_in_ch, x_in_ch + cond_ch)
        self.norm_1 = nn.LayerNorm(x_in_ch)

        self.attn = SelfAttention(x_in_ch + cond_ch, num_heads, attn_drop=attn_drop, proj_drop=proj_drop)
        self.drop_path_1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.x_proj2 = nn.Linear(x_in_ch + cond_ch, x_in_ch)
        self.norm_2 = nn.LayerNorm(x_in_ch + cond_ch)
        self.mlp = MLP(in_ch=x_in_ch + cond_ch, out_ch=x_in_ch, drop=mlp_drop)
        self.drop_path_2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, time_emb, cond_emb):
        residual1 = self.x_proj1(x)
        x = self.norm_1(x)
        x = x + time_emb[:, None, :]
        x = self.attn(torch.concat([x, cond_emb], dim=2))
        x = residual1 + self.drop_path_1(x)

        residual2 = self.x_proj2(x)
        x = self.norm_2(x)
        x = self.mlp(x)
        x = residual2 + self.drop_path_2(x)
        return x
    
class TimeSelfAttnBlock(nn.Module):
    def __init__(self, x_in_ch, num_heads, attn_drop=0., proj_drop=0., drop_path=0., mlp_drop=0.):
        super().__init__()

        self.norm_1 = nn.LayerNorm(x_in_ch)
        self.attn = SelfAttention(x_in_ch, num_heads, attn_drop=attn_drop, proj_drop=proj_drop)
        self.drop_path_1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm_2 = nn.LayerNorm(x_in_ch)
        self.mlp = MLP(in_ch=x_in_ch, out_ch=x_in_ch, drop=mlp_drop)
        self.drop_path_2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x, time_emb):
        x_norm = self.norm_1(x) + time_emb[:, None, :]
        x_attn = self.attn(x_norm)
        x = x + self.drop_path_1(x_attn)
        x_norm2 = self.norm_2(x)
        x_mlp = self.mlp(x_norm2)
        x = x + self.drop_path_2(x_mlp)
        return x

class SinePositionalEncoding2D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        assert dim % 4 == 0
        self.dim = dim

    def forward(self, x):
        B, C, H, W = x.shape
        device = x.device
        y, x_pos = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing="ij")
        y, x_pos = y.float(), x_pos.float()
        dim_half = self.dim // 2
        dim_quarter = self.dim // 4
        div_term = torch.exp(torch.arange(dim_quarter, device=device) * (-math.log(10000.0) / dim_quarter))
        pe = torch.zeros(1, self.dim, H, W, device=device)
        pe[0, 0:dim_quarter] = torch.sin(x_pos.unsqueeze(0) * div_term[:, None, None])
        pe[0, dim_quarter:dim_half] = torch.cos(x_pos.unsqueeze(0) * div_term[:, None, None])
        pe[0, dim_half:dim_half + dim_quarter] = torch.sin(y.unsqueeze(0) * div_term[:, None, None])
        pe[0, dim_half + dim_quarter:] = torch.cos(y.unsqueeze(0) * div_term[:, None, None])
        return x + pe

class BFI(nn.Module):
    def __init__(self, in_ch=[128, 256, 512], pc_in_ch=1024, out_ch=768, num_heads=32, trans_layers=1, rot_layers=1):
        super().__init__()
        hid_dim = out_ch

        self.p3_proj = nn.Conv2d(in_ch[1], hid_dim, 1) # 3, 2, 1
        self.p4_proj = nn.Conv2d(in_ch[2], hid_dim, 1)

        self.pc_proj = nn.Linear(pc_in_ch, hid_dim*2)

        self.pos_embed = SinePositionalEncoding2D(hid_dim)
        
        self.cross_scale_interact = nn.ModuleList([
                    FCAM(hid_dim, num_heads),
                    FCAM(hid_dim, num_heads)
                ])
        
        self.cross_modal_interact = nn.ModuleList([
                    FCAM(hid_dim, num_heads),
                    FCAM(hid_dim, num_heads)
                ])

        self.trans_branch = nn.ModuleList()
        for i in range(trans_layers):
            trans_cross_attn_rgb = FCAM(out_ch, num_heads)
            trans_self_attn = FSAM(out_ch, num_heads)
            self.trans_branch.append(nn.ModuleList([
                    trans_cross_attn_rgb,
                    trans_self_attn
                ]))
            
        self.rot_branch = nn.ModuleList()
        for i in range(rot_layers):
            rgb_self_attn = FSAM(hid_dim, num_heads)
            rot_attn_rgb = FCAM(hid_dim, num_heads)
            self.rot_branch.append(nn.ModuleList([
                    rgb_self_attn,
                    rot_attn_rgb
                ]))

    def forward(self, rgb_feats, pc_feat):
        _, p3, p4 = rgb_feats

        pc_feat = self.pc_proj(pc_feat).unsqueeze(1)
        trans_cond, rot_cond = pc_feat.chunk(2, dim=2)

        p3 = self.pos_embed(self.p3_proj(p3))
        p4 = self.pos_embed(self.p4_proj(p4))
        
        flat_p3 = p3.flatten(2).transpose(1, 2)
        flat_p4 = p4.flatten(2).transpose(1, 2)
        p3p4_feat = torch.concat([flat_p3, flat_p4], dim=1)

        trans_cond_new = self.cross_modal_interact[0](trans_cond, p3p4_feat)
        p3p4_feat_new = self.cross_modal_interact[1](p3p4_feat, trans_cond)

        for trans_cross_attn_rgb, trans_self_attn in self.trans_branch:
            trans_cond_new = trans_cross_attn_rgb(trans_cond_new, p3p4_feat_new)
            trans_cond_new = trans_self_attn(trans_cond_new) 
        
        flat_p3_new = self.cross_scale_interact[0](flat_p3, flat_p4)
        flat_p4_new = self.cross_scale_interact[1](flat_p4, flat_p3)
        cross_scale_feat = torch.concat([flat_p3_new, flat_p4_new], dim=1)

        for rgb_self_attn, rot_attn_rgb in self.rot_branch:
            cross_scale_feat = rgb_self_attn(cross_scale_feat)
            rot_cond = rot_attn_rgb(rot_cond, cross_scale_feat)

        return trans_cond_new, rot_cond # [B, 1, 1024]
    
class BFI_wo_branch(nn.Module):
    def __init__(self, in_ch=[128, 256, 512], pc_in_ch=1024, out_ch=768, num_heads=32, trans_layers=1, rot_layers=1):
        super().__init__()
        hid_dim = out_ch

        self.p3_proj = nn.Conv2d(in_ch[1], hid_dim, 1) # 3, 2, 1
        self.p4_proj = nn.Conv2d(in_ch[2], hid_dim, 1)

        self.pc_proj = nn.Linear(pc_in_ch, hid_dim*2)

        self.pos_embed = SinePositionalEncoding2D(hid_dim)
        
        self.cross_scale_interact = nn.ModuleList([
                    FCAM(hid_dim, num_heads),
                    FCAM(hid_dim, num_heads)
                ])
        
        self.cross_modal_interact = nn.ModuleList([
                    FCAM(hid_dim, num_heads),
                    FCAM(hid_dim, num_heads)
                ])

        # self.trans_branch = nn.ModuleList()
        # for i in range(trans_layers):
        #     trans_cross_attn_rgb = FCAM(out_ch, num_heads)
        #     trans_self_attn = FSAM(out_ch, num_heads)
        #     self.trans_branch.append(nn.ModuleList([
        #             trans_cross_attn_rgb,
        #             trans_self_attn
        #         ]))
            
        # self.rot_branch = nn.ModuleList()
        # for i in range(rot_layers):
        #     rgb_self_attn = FSAM(hid_dim, num_heads)
        #     rot_attn_rgb = FCAM(hid_dim, num_heads)
        #     self.rot_branch.append(nn.ModuleList([
        #             rgb_self_attn,
        #             rot_attn_rgb
        #         ]))

    def forward(self, rgb_feats, pc_feat):
        _, p3, p4 = rgb_feats

        pc_feat = self.pc_proj(pc_feat).unsqueeze(1)
        trans_cond, rot_cond = pc_feat.chunk(2, dim=2)

        p3 = self.pos_embed(self.p3_proj(p3))
        p4 = self.pos_embed(self.p4_proj(p4))
        
        flat_p3 = p3.flatten(2).transpose(1, 2)
        flat_p4 = p4.flatten(2).transpose(1, 2)
        p3p4_feat = torch.concat([flat_p3, flat_p4], dim=1)

        trans_cond_new = self.cross_modal_interact[0](trans_cond, p3p4_feat)

        rot_cond_new  = self.cross_modal_interact[1](rot_cond, p3p4_feat)

        # p3p4_feat_new = self.cross_modal_interact[1](p3p4_feat, trans_cond)

        # for trans_cross_attn_rgb, trans_self_attn in self.trans_branch:
        #     trans_cond_new = trans_cross_attn_rgb(trans_cond_new, p3p4_feat_new)
        #     trans_cond_new = trans_self_attn(trans_cond_new) 
        
        # flat_p3_new = self.cross_scale_interact[0](flat_p3, flat_p4)
        # flat_p4_new = self.cross_scale_interact[1](flat_p4, flat_p3)
        # cross_scale_feat = torch.concat([flat_p3_new, flat_p4_new], dim=1)

        # for rgb_self_attn, rot_attn_rgb in self.rot_branch:
        #     cross_scale_feat = rgb_self_attn(cross_scale_feat)
        #     rot_cond = rot_attn_rgb(rot_cond, cross_scale_feat)

        return trans_cond_new, rot_cond_new # [B, 1, 1024]
    
class BFI_P2P3(nn.Module):
    def __init__(self, in_ch=[128, 256, 512], pc_in_ch=1024, out_ch=768, num_heads=32, trans_layers=1, rot_layers=1):
        super().__init__()
        hid_dim = out_ch

        self.p3_proj = nn.Conv2d(in_ch[0], hid_dim, 1) # 3, 2, 1
        self.p4_proj = nn.Conv2d(in_ch[1], hid_dim, 1)

        self.pc_proj = nn.Linear(pc_in_ch, hid_dim*2)

        self.pos_embed = SinePositionalEncoding2D(hid_dim)
        
        self.cross_scale_interact = nn.ModuleList([
                    FCAM(hid_dim, num_heads),
                    FCAM(hid_dim, num_heads)
                ])
        
        self.cross_modal_interact = nn.ModuleList([
                    FCAM(hid_dim, num_heads),
                    FCAM(hid_dim, num_heads)
                ])

        self.trans_branch = nn.ModuleList()
        for i in range(trans_layers):
            trans_cross_attn_rgb = FCAM(out_ch, num_heads)
            trans_self_attn = FSAM(out_ch, num_heads)
            self.trans_branch.append(nn.ModuleList([
                    trans_cross_attn_rgb,
                    trans_self_attn
                ]))
            
        self.rot_branch = nn.ModuleList()
        for i in range(rot_layers):
            rgb_self_attn = FSAM(hid_dim, num_heads)
            rot_attn_rgb = FCAM(hid_dim, num_heads)
            self.rot_branch.append(nn.ModuleList([
                    rgb_self_attn,
                    rot_attn_rgb
                ]))

    def forward(self, rgb_feats, pc_feat):
        p3, p4, _ = rgb_feats

        pc_feat = self.pc_proj(pc_feat).unsqueeze(1)
        trans_cond, rot_cond = pc_feat.chunk(2, dim=2)

        p3 = self.pos_embed(self.p3_proj(p3))
        p4 = self.pos_embed(self.p4_proj(p4))
        
        flat_p3 = p3.flatten(2).transpose(1, 2)
        flat_p4 = p4.flatten(2).transpose(1, 2)
        p3p4_feat = torch.concat([flat_p3, flat_p4], dim=1)

        trans_cond_new = self.cross_modal_interact[0](trans_cond, p3p4_feat)
        p3p4_feat_new = self.cross_modal_interact[1](p3p4_feat, trans_cond)

        for trans_cross_attn_rgb, trans_self_attn in self.trans_branch:
            trans_cond_new = trans_cross_attn_rgb(trans_cond_new, p3p4_feat_new)
            trans_cond_new = trans_self_attn(trans_cond_new) 
        
        flat_p3_new = self.cross_scale_interact[0](flat_p3, flat_p4)
        flat_p4_new = self.cross_scale_interact[1](flat_p4, flat_p3)
        cross_scale_feat = torch.concat([flat_p3_new, flat_p4_new], dim=1)

        for rgb_self_attn, rot_attn_rgb in self.rot_branch:
            cross_scale_feat = rgb_self_attn(cross_scale_feat)
            rot_cond = rot_attn_rgb(rot_cond, cross_scale_feat)

        return trans_cond_new, rot_cond # [B, 1, 1024]
      