import math
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDPMScheduler, DDIMScheduler

from BiDiffPose.ResNet_pretrained import resnet18
from BiDiffPose.dgcnn_feature_pretrained import DGCNN_Feature

from BiDiffPose.module import TimeConditionalSelfAttnBlock as TC_SAB
from BiDiffPose.module import TimeSelfAttnBlock as T_SAB
from BiDiffPose.module import BFI

logger = logging.getLogger(__name__)

class TimeEmb(nn.Module):
    def __init__(self, out_ch=256):
        super().__init__()
        self.emb_dim = out_ch
        self.mlp = nn.Sequential(
            nn.Linear(out_ch, out_ch * 2),
            nn.SiLU(),
            nn.Linear(out_ch * 2, out_ch)
        )

    def get_timestep_embedding(self, timesteps, embedding_dim, max_period=10000):
        half_dim = embedding_dim // 2
        exponents = -math.log(max_period) * torch.arange(0, half_dim, dtype=torch.float32, device=timesteps.device) / half_dim
        freqs = torch.exp(exponents)
        args = timesteps[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return embedding
    
    def forward(self, timesteps):
        emb = self.get_timestep_embedding(timesteps, self.emb_dim)
        return self.mlp(emb)
    
class TransEncoder(nn.Module):
    def __init__(self, out_ch=512):
        super().__init__()
        self.posemlp = nn.Sequential(
            nn.Linear(3, 256),
            nn.ReLU(),
            nn.Linear(256, out_ch),
            nn.ReLU(),
        )
    def forward(self, diff_R):
        pose_emb = self.posemlp(diff_R)
        pose_emb = pose_emb.unsqueeze(1)
        return pose_emb

class TransDecoder(nn.Module):
    def __init__(self, in_ch=512):
        super().__init__()
        self.translation_estimator = nn.Sequential(
            nn.Linear(in_ch, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 3),
        )    
    def forward(self, pose_emb):
        t = self.translation_estimator(pose_emb)
        return t
    
class RotEncoder(nn.Module):
    def __init__(self, out_ch=512):
        super().__init__()
        self.rotmlp = nn.Sequential(
            nn.Linear(6, 256),
            nn.ReLU(),
            nn.Linear(256, out_ch),
            nn.ReLU(),
        )
    def forward(self, diff_R):
        pose_emb = self.rotmlp(diff_R)
        pose_emb = pose_emb.unsqueeze(1)
        return pose_emb

class RotDecoder(nn.Module):
    def __init__(self, in_ch=512):
        super().__init__()
        self.rot_estimator = nn.Sequential(
            nn.Linear(in_ch, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 6),
        )    
    def forward(self, pose_emb):
        t = self.rot_estimator(pose_emb)
        return t  
    
class BiDiffPose(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg.model
        dim = m.dim
        pc_dim = m.pc_dim
        cond_dim = m.cond_dim
        num_heads = m.num_heads
        
        self.noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
        self.ddim_scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            clip_sample=bool(getattr(cfg.test, 'clip_sample', True)),
        )
        self.ddim_scheduler.set_timesteps(num_inference_steps=cfg.test.num_inference_steps)
        self.max_step_size = 1000

        self.time_cond = TimeEmb(out_ch=dim)

        
        self.rgb_pretrained = bool(getattr(m, 'rgb_enc_pretrained', True))
        self.rgb_encoder = resnet18(pretrained=self.rgb_pretrained)
        self.freeze_rgb_encoder = bool(getattr(m, 'freeze_rgb_encoder', False))
        self._apply_encoder_freeze('rgb')
        logger.info(
            'rgb_encoder (ResNet18, %s): %s, BN %s',
            'ImageNet-1k 初始化' if self.rgb_pretrained else '随机初始化',
            '冻结' if self.freeze_rgb_encoder else '可训练',
            'eval（统计固定）' if self.freeze_rgb_encoder else 'train（统计随训练更新）',
        )

        self.pc_pretrained = bool(getattr(m, 'pc_enc_pretrained', True))
        self.pc_encoder = DGCNN_Feature(
            pretrained=self.pc_pretrained,
            download=True,
        )
        self.pc_norm_divisor = (cfg.dataset.mesh_diameter / 2.0) / 1000.0 # 米制最大半径
        self.freeze_pc_encoder = bool(getattr(m, 'freeze_pc_encoder', False))
        self._apply_encoder_freeze('pc')
        logger.info(
            'pc_encoder (DGCNN, %s): %s, BN %s',
            'ModelNet40 初始化' if self.pc_pretrained else '随机初始化',
            '冻结' if self.freeze_pc_encoder else '可训练',
            'eval（统计固定）' if self.freeze_pc_encoder else 'train（统计随训练更新）',
        )


        self.cond_encoder = BFI(
            pc_in_ch=pc_dim, out_ch=cond_dim, num_heads=num_heads, 
            trans_layers=cfg.model.trans_layers, rot_layers=cfg.model.rot_layers)

        self.trans_encoder = TransEncoder(out_ch=dim)
        self.trans_l1 = TC_SAB(dim, cond_dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.trans_l2 = T_SAB(dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.trans_l3 = T_SAB(dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.trans_l4 = T_SAB(dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.trans_l5 = T_SAB(dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.trans_l6 = T_SAB(dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.trans_l7 = T_SAB(dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.trans_proj_l34 = nn.Linear(dim*2, dim)
        self.trans_proj_l25 = nn.Linear(dim*2, dim)
        self.trans_proj_l16 = nn.Linear(dim*2, dim)
        self.trans_decoder = TransDecoder(in_ch=dim)

        self.rot_encoder = RotEncoder(out_ch=dim)
        self.rot_l1 = TC_SAB(dim, cond_dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.rot_l2 = T_SAB(dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.rot_l3 = T_SAB(dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.rot_l4 = T_SAB(dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.rot_l5 = T_SAB(dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.rot_l6 = T_SAB(dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.rot_l7 = T_SAB(dim, num_heads, 0.0, 0.0, 0.0, 0.0)
        self.rot_proj_l34 = nn.Linear(dim*2, dim)
        self.rot_proj_l25 = nn.Linear(dim*2, dim)
        self.rot_proj_l16 = nn.Linear(dim*2, dim)
        self.rot_decoder = RotDecoder(in_ch=dim)

    def train(self, mode: bool = True):
        """冻结时保持对应编码器处于 eval：DataParallel / 外部脚本调 .train() 都会被拦。"""
        super().train(mode)
        for name in self._ENCODERS:
            if getattr(self, self._ENCODER_FLAGS[name], False):
                getattr(self, f'{name}_encoder').eval()
        return self

    # ------------------------------------------------------------------ 编码器 冻结/解冻
    # 唯一落地入口：flags -> requires_grad + BN 模式，避免两处实现走偏。
    _ENCODERS = ('rgb', 'pc')
    _ENCODER_FLAGS = {'rgb': 'freeze_rgb_encoder', 'pc': 'freeze_pc_encoder'}

    def _apply_encoder_freeze(self, which='all'):
        """把 freeze 标志落地为 requires_grad + BN 模式（不改变标志本身）。"""
        if isinstance(which, str):
            which = self._ENCODERS if which == 'all' else (which,)
        for name in which:
            frozen = bool(getattr(self, self._ENCODER_FLAGS[name]))
            encoder = getattr(self, f'{name}_encoder')
            encoder.requires_grad_(not frozen)
            # 冻结 -> eval（BN 用固定统计）；解冻 -> 跟随父模块当前 train/eval 模式
            encoder.train(mode=(not frozen) and self.training)
        return self

    def is_encoder_frozen(self, which):
        return bool(getattr(self, self._ENCODER_FLAGS[which]))

    def set_encoder_frozen(self, frozen: bool = True, which='all'):
        """冻结/解冻编码器；which 支持 'all' / 'rgb' / 'pc'，可只动其中一个。"""
        if isinstance(which, str):
            which = self._ENCODERS if which == 'all' else (which,)
        for name in which:
            setattr(self, self._ENCODER_FLAGS[name], bool(frozen))
        self._apply_encoder_freeze(which)
        logger.info(
            'encoders[%s] -> %s (trainable params: %d)',
            ','.join(which), 'frozen' if frozen else 'trainable',
            sum(p.numel() for p in self.parameters() if p.requires_grad),
        )
        return self

    def pose_forward_diffusion(self, gt_t, delta_t, gt_r, delta_r, diffusion_steps):
        diff_t = self.noise_scheduler.add_noise(gt_t, delta_t, diffusion_steps)
        diff_r = self.noise_scheduler.add_noise(gt_r, delta_r, diffusion_steps)
        return diff_t, diff_r
    
    def pose_guassian(self, b, device):
        noise_t = torch.randn(b, 3, device=device)
        noise_r = torch.randn(b, 6, device=device)
        return noise_t, noise_r

    def forward(self, rgb, pts, gt_t, gt_r): # rgb, pts, gt_t, gt_r
        end_points = {}
        b = rgb.size(0)
        device = rgb.device

        # 点云：先减质心居中（质心同时作为 gt_t 的相对原点），再除以物体直径缩成 O(1) 送 DGCNN。
        # gt_t 保持米制（= 相对点云中心的平移），推理时再 + c 还原到相机系。
        c = torch.mean(pts, dim=1, keepdim=True)
        pts = (pts - c) / self.pc_norm_divisor
        gt_t = gt_t - c.squeeze(1)


        if self.freeze_rgb_encoder:
            with torch.no_grad(): # backbone 不建计算图，省显存与反传时间
                feats_list = self.rgb_encoder(rgb)
        else:
            feats_list = self.rgb_encoder(rgb)

        if self.freeze_pc_encoder:
            with torch.no_grad(): # 点云编码器同样不建计算图
                pc_feat = self.pc_encoder(pts)
        else:
            pc_feat = self.pc_encoder(pts)


        trans_cond_emb, rot_cond_emb = self.cond_encoder(feats_list, pc_feat) # [B, 1024]

        if self.training:
            diffusion_steps = torch.randint(0, self.max_step_size, (b,), dtype=torch.long, device=device)
            time_emb = self.time_cond(diffusion_steps)

            delta_t = torch.randn(b, 3, device=device)
            delta_r = torch.randn(b, 6, device=device)
            diff_t, diff_r = self.pose_forward_diffusion(gt_t, delta_t, gt_r, delta_r, diffusion_steps)

            t_emb = self.trans_encoder(diff_t) # [B, 1, 512]
            t_emb_1 = self.trans_l1(t_emb, time_emb, trans_cond_emb)
            t_emb_2 = self.trans_l2(t_emb_1, time_emb)
            t_emb_3 = self.trans_l3(t_emb_2, time_emb)
            t_emb_4 = self.trans_l4(t_emb_3, time_emb)
            t_34 = self.trans_proj_l34(torch.cat([t_emb_3, t_emb_4], dim=-1))
            t_emb_5 = self.trans_l5(t_34, time_emb)
            t_25 = self.trans_proj_l25(torch.cat([t_emb_2, t_emb_5], dim=-1))
            t_emb_6 = self.trans_l6(t_25, time_emb) 
            t_16 = self.trans_proj_l16(torch.cat([t_emb_1, t_emb_6], dim=-1))
            t_emb_7 = self.trans_l7(t_16, time_emb) 
            pred_t = self.trans_decoder(t_emb_7)
            pred_t = pred_t[:, 0, :]
            
            r_emb = self.rot_encoder(diff_r) # [B, 1, 512]
            r_emb_1 = self.rot_l1(r_emb, time_emb, rot_cond_emb)
            r_emb_2 = self.rot_l2(r_emb_1, time_emb)
            r_emb_3 = self.rot_l3(r_emb_2, time_emb)
            r_emb_4 = self.rot_l4(r_emb_3, time_emb)
            r_34 = self.rot_proj_l34(torch.cat([r_emb_3, r_emb_4], dim=-1))
            r_emb_5 = self.rot_l5(r_34, time_emb)
            r_25 = self.rot_proj_l25(torch.cat([r_emb_2, r_emb_5], dim=-1))
            r_emb_6 = self.rot_l6(r_25, time_emb) 
            r_16 = self.rot_proj_l16(torch.cat([r_emb_1, r_emb_6], dim=-1))
            r_emb_7 = self.rot_l7(r_16, time_emb) 
            pred_r = self.rot_decoder(r_emb_7)
            pred_r = pred_r[:, 0, :]
            
            end_points['pred_eps_t'] = pred_t
            end_points['pred_eps_r'] = pred_r
            end_points['eps_t'] = delta_t
            end_points['eps_r'] = delta_r
        else:
            sample_t, sample_r = self.pose_guassian(b, device)
            # pred_seq = []
            for _, t in enumerate(self.ddim_scheduler.timesteps):
                with torch.no_grad():
                    timestep = torch.full((b,), t, dtype=torch.long, device=device)
                    time_emb = self.time_cond(timestep)

                    t_emb = self.trans_encoder(sample_t) # [B, 1, 512]
                    t_emb_1 = self.trans_l1(t_emb, time_emb, trans_cond_emb)
                    t_emb_2 = self.trans_l2(t_emb_1, time_emb)
                    t_emb_3 = self.trans_l3(t_emb_2, time_emb)
                    t_emb_4 = self.trans_l4(t_emb_3, time_emb)
                    t_34 = self.trans_proj_l34(torch.cat([t_emb_3, t_emb_4], dim=-1))
                    t_emb_5 = self.trans_l5(t_34, time_emb)
                    t_25 = self.trans_proj_l25(torch.cat([t_emb_2, t_emb_5], dim=-1))
                    t_emb_6 = self.trans_l6(t_25, time_emb) 
                    t_16 = self.trans_proj_l16(torch.cat([t_emb_1, t_emb_6], dim=-1))
                    t_emb_7 = self.trans_l7(t_16, time_emb) 
                    pred_t = self.trans_decoder(t_emb_7)
                    pred_t = pred_t[:, 0, :]

                    r_emb = self.rot_encoder(sample_r) # [B, 1, 512]
                    r_emb_1 = self.rot_l1(r_emb, time_emb, rot_cond_emb)
                    r_emb_2 = self.rot_l2(r_emb_1, time_emb)
                    r_emb_3 = self.rot_l3(r_emb_2, time_emb)
                    r_emb_4 = self.rot_l4(r_emb_3, time_emb)
                    r_34 = self.rot_proj_l34(torch.cat([r_emb_3, r_emb_4], dim=-1))
                    r_emb_5 = self.rot_l5(r_34, time_emb)
                    r_25 = self.rot_proj_l25(torch.cat([r_emb_2, r_emb_5], dim=-1))
                    r_emb_6 = self.rot_l6(r_25, time_emb) 
                    r_16 = self.rot_proj_l16(torch.cat([r_emb_1, r_emb_6], dim=-1))
                    r_emb_7 = self.rot_l7(r_16, time_emb) 
                    pred_r = self.rot_decoder(r_emb_7)
                    pred_r = pred_r[:, 0, :]
                    
                    sample_t = self.ddim_scheduler.step(pred_t, t, sample_t).prev_sample
                    sample_r = self.ddim_scheduler.step(pred_r, t, sample_r).prev_sample

                # pred_seq.append([sample_t+c.squeeze(1), sample_r])
            # 推理过程中字典中新添加的键值对
            end_points['pred_t'] = sample_t + c.squeeze(1)
            end_points['pred_r'] = sample_r

        return end_points #, pred_seq
    
class SupervisedLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, output):
        epsilon_t = output['eps_t']
        epsilon_r = output['eps_r']

        pred_epsilon_t = output['pred_eps_t']
        pred_epsilon_r = output['pred_eps_r']

        t_loss = self.alpha * F.mse_loss(pred_epsilon_t, epsilon_t, reduction='mean')
        r_loss = self.beta * F.mse_loss(pred_epsilon_r, epsilon_r, reduction='mean')

        total_loss = t_loss + r_loss 
        return t_loss, r_loss, total_loss

class SpeedLoss(nn.Module): 
    def __init__(self, alpha=1.0, beta=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta

    def forward(self, output, gt_t, gt_r):
        pred_t = output['pred_t']
        pred_r = output['pred_r']

        trans_loss = F.mse_loss(pred_t, gt_t, reduction='none')  # [B, 3]
        trans_loss = self.alpha * trans_loss.norm(p=2, dim=1).mean()

        R_rel = torch.matmul(pred_r.transpose(1, 2), gt_r)  # [B, 3, 3]
        trace = R_rel[:, 0, 0] + R_rel[:, 1, 1] + R_rel[:, 2, 2]  # [B]
        trace = torch.clamp(trace, -1.0, 3.0)
        rot_error = torch.acos((trace - 1) / 2)
        rot_error = rot_error * (180.0 / torch.pi)
        rot_loss = self.beta * rot_error.mean()

        total_loss = trans_loss + rot_loss
        return trans_loss, rot_loss, total_loss
 