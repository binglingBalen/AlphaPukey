"""
V4 B580 XPU Actor-Critic Model matching upstream `pukey-engine` (`3c5293d`, MIT OR Apache-2.0).
Features:
- Exact 7-token Equivariant Attention (manual tiny-L=7 matmul, avoiding SDPA launch overhead)
- Fused Shared + Soft MoE Residual Blocks (DeepSeek-style, single fc1/fc2 matmuls)
- 3x-FLOP-reduced Entity Projection Heads (`project_entity_head`)
- Native Intel Arc B580 BF16 Autocast (FP32 precision guard on softmax/heads/losses)
- Exact `.pukey` binary exporter (`PUKEYWT2` + FNV-1a checksum) compatible with the isolated V4 Rust `CpuNet`
"""

from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GLOBAL_DIM = 186
SLOT_DIM = 26
OFFER_DIM = 48
OBS_DIM = GLOBAL_DIM + 3 * SLOT_DIM + 3 * OFFER_DIM  # 408
NUM_ACTIONS = 48

SLOT_INTACT_OFFSET = 12
OFFER_PRESENT_OFFSET = 0

NUM_VALUE_BINS = 65
VALUE_MIN = 0.0
VALUE_MAX = 99.0
BIN_WIDTH = (VALUE_MAX - VALUE_MIN) / (NUM_VALUE_BINS - 1)
HL_GAUSS_SIGMA = 0.75 * BIN_WIDTH
NEG_MASK_VAL = -1.0e9


@dataclass(frozen=True)
class ModelArch:
    hidden_dim: int
    entity_dim: int
    attn_heads: int
    token_ffn_dim: int
    entity_head_hidden: int
    critic_head_hidden: int
    moe_experts: int
    moe_expert_dim: int

    @property
    def head_dim(self) -> int:
        return self.entity_dim // self.attn_heads

    @property
    def moe_spec_dim(self) -> int:
        return self.moe_experts * self.moe_expert_dim

    @property
    def moe_total_dim(self) -> int:
        return self.hidden_dim + self.moe_spec_dim

    @property
    def trunk_in_dim(self) -> int:
        return GLOBAL_DIM + 5 * self.entity_dim


STUDENT_256 = ModelArch(
    hidden_dim=256,
    entity_dim=64,
    attn_heads=4,
    token_ffn_dim=128,
    entity_head_hidden=64,
    critic_head_hidden=128,
    moe_experts=4,
    moe_expert_dim=64,
)

TEACHER_512 = ModelArch(
    hidden_dim=512,
    entity_dim=128,
    attn_heads=8,
    token_ffn_dim=256,
    entity_head_hidden=128,
    critic_head_hidden=256,
    moe_experts=4,
    moe_expert_dim=128,
)


def _ortho_linear(in_dim: int, out_dim: int, gain: float) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def _masked_log_softmax(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = logits.float().masked_fill(~mask, NEG_MASK_VAL)
    return F.log_softmax(masked, dim=-1)


def hl_gauss_targets(targets: torch.Tensor, bin_edges: torch.Tensor) -> torch.Tensor:
    y = targets.float().clamp(VALUE_MIN, VALUE_MAX).unsqueeze(-1)
    inv_scale = 1.0 / (HL_GAUSS_SIGMA * math.sqrt(2.0))
    cdf = 0.5 * torch.erf((bin_edges - y) * inv_scale) + 0.5
    probs = cdf[:, 1:] - cdf[:, :-1]
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1.0e-8)


class MoeResBlock(nn.Module):
    def __init__(self, arch: ModelArch, out_gain: float):
        super().__init__()
        self.arch = arch
        hd = arch.hidden_dim
        n_exp = arch.moe_experts
        exp_d = arch.moe_expert_dim
        moe_tot = arch.moe_total_dim
        self.n_shared_chunks = hd // exp_d
        self.n_total_chunks = moe_tot // exp_d

        self.ln = nn.LayerNorm(hd)
        self.router = _ortho_linear(hd, n_exp, 0.2)

        self.fc1 = nn.Linear(hd, moe_tot)
        with torch.no_grad():
            blocks = [nn.init.orthogonal_(torch.empty(hd, hd), gain=math.sqrt(2.0))]
            for _ in range(n_exp):
                blocks.append(nn.init.orthogonal_(torch.empty(exp_d, hd), gain=math.sqrt(2.0)))
            self.fc1.weight.copy_(torch.cat(blocks, dim=0))
            self.fc1.bias.zero_()

        self.fc2 = nn.Linear(moe_tot, hd)
        spec_gain = 0.25 * out_gain * math.sqrt(hd / exp_d)
        with torch.no_grad():
            blocks2 = [nn.init.orthogonal_(torch.empty(hd, hd), gain=out_gain)]
            for _ in range(n_exp):
                blocks2.append(nn.init.orthogonal_(torch.empty(hd, exp_d), gain=spec_gain))
            self.fc2.weight.copy_(torch.cat(blocks2, dim=1))
            self.fc2.bias.zero_()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b = h.shape[0]
        exp_d = self.arch.moe_expert_dim
        moe_tot = self.arch.moe_total_dim
        xn = self.ln(h)
        probs = F.softmax(self.router(xn).float(), dim=-1)
        l2 = (probs * probs).sum(dim=-1, keepdim=True).clamp_min(1.0e-12).sqrt()
        gates = probs / l2

        act = F.silu(self.fc1(xn))
        gates_k = gates.to(act.dtype)
        shared_ones = torch.ones((b, self.n_shared_chunks), dtype=act.dtype, device=act.device)
        full_gates = torch.cat([shared_ones, gates_k], dim=1).unsqueeze(-1)
        combined = (act.view(b, self.n_total_chunks, exp_d) * full_gates).view(b, moe_tot)
        return h + self.fc2(combined)


class EquivariantTrunk(nn.Module):
    def __init__(self, arch: ModelArch):
        super().__init__()
        self.arch = arch
        ed = arch.entity_dim
        hd = arch.hidden_dim
        ffn_d = arch.token_ffn_dim
        res_tok = 1.0 / math.sqrt(2.0)
        res_trunk = 0.5

        self.global_enc = _ortho_linear(GLOBAL_DIM, ed, 1.0)
        self.slot_enc = _ortho_linear(SLOT_DIM, ed, 1.0)
        self.offer_enc = _ortho_linear(OFFER_DIM, ed, 1.0)
        self.attn_ln = nn.LayerNorm(ed)
        self.attn_qkv = _ortho_linear(ed, 3 * ed, 1.0)
        self.attn_out = _ortho_linear(ed, ed, res_tok)
        self.tok_ffn_ln = nn.LayerNorm(ed)
        self.tok_ffn1 = _ortho_linear(ed, ffn_d, math.sqrt(2.0))
        self.tok_ffn2 = _ortho_linear(ffn_d, ed, res_tok)
        self.in_proj = _ortho_linear(arch.trunk_in_dim, hd, 1.0)
        self.moe1 = MoeResBlock(arch, res_trunk)
        self.moe2 = MoeResBlock(arch, res_trunk)
        self.final_ln = nn.LayerNorm(hd)
        self.attn_scale = arch.head_dim ** -0.5

    def forward(
        self, global_x: torch.Tensor, slots: torch.Tensor, offers: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = global_x.shape[0]
        ed = self.arch.entity_dim
        heads = self.arch.attn_heads
        head_d = self.arch.head_dim

        tok_g = self.global_enc(global_x).unsqueeze(1)
        act_dtype = tok_g.dtype

        slot_valid = slots[:, :, SLOT_INTACT_OFFSET] > 0.5
        offer_valid = offers[:, :, OFFER_PRESENT_OFFSET] > 0.5
        g_valid = torch.ones((b, 1), dtype=torch.bool, device=global_x.device)
        tok_valid = torch.cat([g_valid, slot_valid, offer_valid], dim=1)
        tok_valid_f = tok_valid.to(act_dtype).unsqueeze(-1)

        tok_s = self.slot_enc(slots) * tok_valid_f[:, 1:4]
        tok_o = self.offer_enc(offers) * tok_valid_f[:, 4:7]
        tokens = torch.cat([tok_g, tok_s, tok_o], dim=1)

        # Manual tiny-L=7 pre-norm MHA (avoids SDPA kernel launch overhead)
        xn = self.attn_ln(tokens)
        qkv = self.attn_qkv(xn).view(b, 7, 3, heads, head_d)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.attn_scale
        key_mask = tok_valid[:, None, None, :]
        attn = F.softmax(scores.float().masked_fill(~key_mask, NEG_MASK_VAL), dim=-1).to(q.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, 7, ed)
        tokens = (tokens + self.attn_out(ctx)) * tok_valid_f

        ffn_h = F.silu(self.tok_ffn1(self.tok_ffn_ln(tokens)))
        tokens = (tokens + self.tok_ffn2(ffn_h)) * tok_valid_f

        global_tok = tokens[:, 0]
        slot_toks = tokens[:, 1:4]
        offer_toks = tokens[:, 4:7]

        slot_cnt = tok_valid_f[:, 1:4].sum(dim=1).clamp_min(1.0)
        slot_mean = slot_toks.sum(dim=1) / slot_cnt
        slot_any = slot_valid.any(dim=1, keepdim=True).to(slot_toks.dtype)
        slot_max = slot_toks.masked_fill(~slot_valid.unsqueeze(-1), NEG_MASK_VAL).amax(dim=1) * slot_any

        offer_cnt = tok_valid_f[:, 4:7].sum(dim=1).clamp_min(1.0)
        offer_mean = offer_toks.sum(dim=1) / offer_cnt
        offer_any = offer_valid.any(dim=1, keepdim=True).to(offer_toks.dtype)
        offer_max = offer_toks.masked_fill(~offer_valid.unsqueeze(-1), NEG_MASK_VAL).amax(dim=1) * offer_any

        cat = torch.cat(
            [global_x.to(global_tok.dtype), global_tok, slot_mean, slot_max, offer_mean, offer_max],
            dim=1,
        )
        h = self.final_ln(self.moe2(self.moe1(self.in_proj(cat))))
        return h, slot_toks, offer_toks


def _project_entity_head(
    fc1: nn.Linear, h: torch.Tensor, toks: torch.Tensor, hd: int, ed: int
) -> torch.Tensor:
    wh = fc1.weight[:, :hd]
    wt = fc1.weight[:, hd : hd + ed]
    return F.silu(F.linear(h, wh, fc1.bias).unsqueeze(1) + F.linear(toks, wt, None))


V4_COLUMNS = (182, 183, 184, 185, 210, 211, 236, 237, 262, 263)


def input_obs(obs, zero):
    if zero:
        obs = obs.clone()
        obs[:, V4_COLUMNS] = 0.
    return obs


def remaining(obs):
    round_no = (99 * obs[:, 6].float()).round()
    is_win_shop = (obs[:, 5] > 0.5) & (obs[:, 54] < 0.5)
    return (100 - round_no - is_win_shop.float()).clamp_min(1)


class ActorNet(nn.Module):
    def __init__(self, arch: ModelArch):
        super().__init__()
        self.arch = arch
        hd, ed, eh = arch.hidden_dim, arch.entity_dim, arch.entity_head_hidden
        ent_in = hd + ed

        self.zero_obs = False
        self.trunk = EquivariantTrunk(arch)
        self.board = _ortho_linear(hd, 2, 0.01)
        self.trick_family = _ortho_linear(hd, 12, 0.01)
        self.slot_fc1 = _ortho_linear(ent_in, eh, math.sqrt(2.0))
        self.slot_fc2 = _ortho_linear(eh, 6, 0.01)
        self.discard = _ortho_linear(hd, 15, 0.01)
        self.fam_rule = _ortho_linear(hd, 2, 0.01)
        self.shop_decision = _ortho_linear(hd, 2, 0.01)
        self.offer_fc1 = _ortho_linear(ent_in, eh, math.sqrt(2.0))
        self.offer_fc2 = _ortho_linear(eh, 1, 0.01)

    def forward(self, obs: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        hd, ed = self.arch.hidden_dim, self.arch.entity_dim
        obs = input_obs(obs, self.zero_obs)
        global_x = obs[:, :GLOBAL_DIM]
        slots = obs[:, GLOBAL_DIM : GLOBAL_DIM + 3 * SLOT_DIM].view(b, 3, SLOT_DIM)
        offers = obs[:, GLOBAL_DIM + 3 * SLOT_DIM :].view(b, 3, OFFER_DIM)

        h_a, slot_toks, offer_toks = self.trunk(global_x, slots, offers)

        lp_board = _masked_log_softmax(self.board(h_a), mask_bool[:, 0:2])

        slot_h = _project_entity_head(self.slot_fc1, h_a, slot_toks, hd, ed)
        slot_all = self.slot_fc2(slot_h).transpose(1, 2)  # [B, 6, 3]

        trick_slot_logits = slot_all[:, 0:5, :]
        mask_trick_global = mask_bool[:, 2:9]
        mask_trick_slots = mask_bool[:, 9:24].view(b, 5, 3)
        mask_slot_fam = mask_trick_slots.any(dim=2)
        fam_mask = torch.cat([mask_trick_global, mask_slot_fam], dim=1)
        fam_lp = _masked_log_softmax(self.trick_family(h_a), fam_mask)
        within_slot_lp = _masked_log_softmax(trick_slot_logits, mask_trick_slots)
        slot_joint_lp = (fam_lp[:, 7:12].unsqueeze(-1) + within_slot_lp).reshape(b, 15)

        lp_sg = _masked_log_softmax(slot_all[:, 5, :], mask_bool[:, 24:27])
        lp_disc = _masked_log_softmax(self.discard(h_a), mask_bool[:, 27:42])
        lp_fam = _masked_log_softmax(self.fam_rule(h_a), mask_bool[:, 42:44])

        offer_h = _project_entity_head(self.offer_fc1, h_a, offer_toks, hd, ed)
        offer_logits = self.offer_fc2(offer_h).squeeze(-1)
        mask_offers = mask_bool[:, 44:47]
        any_buy = mask_offers.any(dim=1, keepdim=True)
        leave_ok = mask_bool[:, 47:48]
        shop_dec_mask = torch.cat([any_buy, leave_ok], dim=1)
        shop_dec_lp = _masked_log_softmax(self.shop_decision(h_a), shop_dec_mask)
        within_offer_lp = _masked_log_softmax(offer_logits, mask_offers)
        buy_joint_lp = shop_dec_lp[:, 0:1] + within_offer_lp

        out = torch.cat(
            [
                lp_board,
                fam_lp[:, 0:7],
                slot_joint_lp,
                lp_sg,
                lp_disc,
                lp_fam,
                buy_joint_lp,
                shop_dec_lp[:, 1:2],
            ],
            dim=1,
        )
        return out.masked_fill(~mask_bool, NEG_MASK_VAL)


class CriticNet(nn.Module):
    def __init__(self, arch: ModelArch):
        super().__init__()
        self.arch = arch
        hd, ch = arch.hidden_dim, arch.critic_head_hidden

        self.zero_obs = False
        self.trunk = EquivariantTrunk(arch)
        self.value_fc1 = _ortho_linear(hd, ch, math.sqrt(2.0))
        self.value_fc2 = _ortho_linear(ch, NUM_VALUE_BINS, 0.01)
        self.survival_fc1 = _ortho_linear(hd, ch, math.sqrt(2.0))
        self.survival_fc2 = _ortho_linear(ch, 3, 0.01)

        centers = torch.tensor(
            [VALUE_MIN + k * BIN_WIDTH for k in range(NUM_VALUE_BINS)], dtype=torch.float32
        )
        edges = torch.tensor(
            [(VALUE_MIN - 0.5 * BIN_WIDTH) + k * BIN_WIDTH for k in range(NUM_VALUE_BINS + 1)],
            dtype=torch.float32,
        )
        self.register_buffer("bin_centers", centers, persistent=False)
        self.register_buffer("bin_edges", edges, persistent=False)

    def forward_logits(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = obs.shape[0]
        obs = input_obs(obs, self.zero_obs)
        global_x = obs[:, :GLOBAL_DIM]
        slots = obs[:, GLOBAL_DIM : GLOBAL_DIM + 3 * SLOT_DIM].view(b, 3, SLOT_DIM)
        offers = obs[:, GLOBAL_DIM + 3 * SLOT_DIM :].view(b, 3, OFFER_DIM)
        h_c, _, _ = self.trunk(global_x, slots, offers)
        value_logits = self.value_fc2(F.silu(self.value_fc1(h_c))).float()
        surv_logits = self.survival_fc2(F.silu(self.survival_fc1(h_c))).float()
        return value_logits, surv_logits[:, 0], surv_logits[:, 1], surv_logits[:, 2]

    def forward(
        self, obs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vl, rl, cl, nl = self.forward_logits(obs)
        with torch.amp.autocast(vl.device.type, enabled=False):
            v_rounds = torch.matmul(F.softmax(vl.float(), dim=-1), self.bin_centers.float())
        return vl, v_rounds, rl, cl, nl


class CriticNetV4(CriticNet):
    """Hybrid V4 Critic: Stock 65-bin direct HL-Gauss v_rounds + twin-head (r, c, cond_nd, end05, sigma) with inference polytope clamp."""
    def __init__(self, arch):
        super().__init__(arch)
        del self.survival_fc1, self.survival_fc2
        def head():
            ch = arch.critic_head_hidden
            return nn.Sequential(_ortho_linear(arch.hidden_dim, ch, math.sqrt(2)), nn.SiLU(),
                                 _ortho_linear(ch, 4, 0.01))
        self.head_a, self.head_b = head(), head()
        # V4.2 Twin-Head Epistemic Diversity (zero PUKEYWT2 format/inference impact):
        # independent train-only dropout views + Osband randomized prior anchor buffers.
        self.head_drop = nn.Dropout(p=0.10)
        self.register_buffer("prior_a0", self.head_a[0].weight.detach().clone(), persistent=False)
        self.register_buffer("prior_a2", self.head_a[2].weight.detach().clone(), persistent=False)
        self.register_buffer("prior_b0", self.head_b[0].weight.detach().clone(), persistent=False)
        self.register_buffer("prior_b2", self.head_b[2].weight.detach().clone(), persistent=False)
        # Inherits Stock direct [0..99] bin_centers & bin_edges from CriticNet for fast HL-Gauss PPO convergence.

    def raw(self, obs):
        x = input_obs(obs, self.zero_obs)
        b = len(x)
        h, _, _ = self.trunk(x[:, :186], x[:, 186:264].view(b, 3, 26), x[:, 264:].view(b, 3, 48))
        with torch.amp.autocast(obs.device.type, enabled=False):
            h = h.float()
            v_logits = self.value_fc2(F.silu(self.value_fc1(h)))
            if self.training:
                z = torch.stack([self.head_a(self.head_drop(h)), self.head_b(self.head_drop(h))])
            else:
                z = torch.stack([self.head_a(h), self.head_b(h)])
            c, conditional, r, end = z.sigmoid().unbind(-1)
            rem = remaining(obs)
            v_raw = F.softmax(v_logits, dim=-1) @ self.bin_centers
            v = torch.clamp(v_raw.unsqueeze(0), min=rem * c, max=rem - 1.0 + c)
            return v_logits, z, torch.stack((v, r, c, c*conditional, end), dim=-1)

    def rows(self, obs):
        _, _, heads = self.raw(obs)
        v, r, c, nd, end = heads.unbind(-1)
        low = obs[:, 22] == 0
        util = 40*c + torch.where(low, 2., 8.)*nd + torch.where(low, 1.5, 3.)*r + .20*v - 2*end
        sigma = (util[0] - util[1]).abs() / math.sqrt(2)
        mean_h = heads.mean(0)
        rem = remaining(obs)
        vm = torch.clamp(mean_h[:, 0], min=rem * mean_h[:, 2], max=rem - 1.0 + mean_h[:, 2])
        return torch.cat((vm[:, None], mean_h[:, 1:], sigma[:, None]), dim=1)

    def forward(self, obs):
        return self.rows(obs)

    def forward_logits(self, obs):
        return self.raw(obs)[:2]

    def prior_reg(self):
        return 1e-4 * (
            (self.head_a[0].weight - self.prior_a0).square().mean()
            + (self.head_a[2].weight - self.prior_a2).square().mean()
            + (self.head_b[0].weight - self.prior_b0).square().mean()
            + (self.head_b[2].weight - self.prior_b2).square().mean()
        )

    def loss_from_raw(self, v_logits, z, heads, obs, ret=None, yr=None, yc=None, ynd=None, y05=None,
                      td_weight=0.5, mc_v_weight=1.0, add_prior=True):
        with torch.amp.autocast(obs.device.type, enabled=False):
            # Independent Bernoulli draws conditioned on at least one success.
            draw = torch.rand(len(obs), device=obs.device)
            m = torch.stack((draw < 5/6, draw >= 1/6)).float()
            def avg(loss, mask):
                return ((loss*mask).sum(-1) / mask.sum(-1).clamp_min(1)).mean()
            def bce(i, target, mask):
                logit = z[:, :, i]
                return avg(F.binary_cross_entropy_with_logits(
                    logit, target.expand_as(logit), reduction='none'), mask)
            zero = z.sum()*0.
            vr = rb = cb = nb = end = zero
            if ret is not None:
                # Direct 65-bin Stock HL-Gauss supervision on [0..99] for both on-policy TD and MC.
                tgt = hl_gauss_targets(ret, self.bin_edges)
                ce = -(tgt * F.log_softmax(v_logits, dim=-1)).sum(-1).mean()
                vr = (td_weight if yc is None else mc_v_weight) * ce
            if yr is not None:
                rb = bce(2, yr, m)
            if yc is not None:
                cb, nb, end = bce(0, yc, m), bce(1, ynd, m*yc), .25*bce(3, y05, m)
            reg = self.prior_reg() if add_prior else zero
            return vr+rb+cb+nb+end+reg, (vr,rb,cb,nb)

    def loss(self, obs, ret=None, yr=None, yc=None, ynd=None, y05=None,
             td_weight=0.5, mc_v_weight=1.0, add_prior=True):
        v_logits, z, heads = self.raw(obs)
        return self.loss_from_raw(v_logits, z, heads, obs, ret=ret, yr=yr, yc=yc, ynd=ynd, y05=y05,
                                  td_weight=td_weight, mc_v_weight=mc_v_weight, add_prior=add_prior)


def _fnv(buf, n):
    # Avoid a Python loop over millions of bytes on each MKL policy refresh.
    if (Path(__file__).parent / "target/release/v4_bridge.dll").exists():
        import ctypes as C
        from v4_cpu import load_cpu
        return load_cpu().v4_checksum(C.addressof(C.c_char.from_buffer(buf)), n)
    h = 0xCBF29CE484222325
    for byte in memoryview(buf)[:n]:
        h = ((h ^ byte) * 0x0100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


class PolicyValueNet(nn.Module):
    def __init__(self, arch: ModelArch = STUDENT_256, critic_mode="stock", zero_obs=False):
        super().__init__()
        self.arch = arch
        self.actor = ActorNet(arch)
        self.critic = {"stock": CriticNet, "v4": CriticNetV4}[critic_mode](arch)
        self.critic_mode = critic_mode
        self.actor.zero_obs = self.critic.zero_obs = zero_obs

    def param_count(self) -> Tuple[int, int, int]:
        na = sum(p.numel() for p in self.actor.parameters())
        nc = sum(p.numel() for p in self.critic.parameters())
        return na, nc, na + nc

    def export_pukey(self, path: Path) -> int:
        buf = self.pack_pukey()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf)
        return struct.unpack_from("<Q", buf, len(buf)-8)[0]

    @classmethod
    def load_pukey(cls, path):
        data = bytearray(Path(path).read_bytes())
        if len(data) < 76 or data[:8] != b"PUKEYWT2":
            raise ValueError("expected PUKEYWT2 (PUKEYWT1 requires legacy engine)")
        version, *hdr = struct.unpack_from("<15I", data, 8)
        if version not in (2,258) or hdr[:5] != [408,186,26,48,48] or hdr[-1] != 65:
            raise ValueError("incompatible PUKEYWT2 layout")
        arch = ModelArch(*hdr[5:13])
        if arch not in (STUDENT_256, TEACHER_512):
            raise ValueError("unknown V4 architecture")
        if _fnv(data,len(data)-8) != struct.unpack_from("<Q",data,len(data)-8)[0]:
            raise ValueError("checksum mismatch")
        model = cls(arch, "stock" if version == 2 else "v4")
        pos = 68
        with torch.no_grad():
            for layer in model.modules():
                if not isinstance(layer, (nn.Linear, nn.LayerNorm)):
                    continue
                shape = tuple(reversed(layer.weight.shape))
                if struct.unpack_from("<"+"I"*len(shape), data, pos) != shape:
                    raise ValueError(f"layer shape mismatch at {pos}")
                pos += len(shape)*4
                for par in (layer.weight, layer.bias):
                    par.copy_(torch.frombuffer(data,dtype=torch.float32,count=par.numel(),offset=pos).view_as(par))
                    pos += 4*par.numel()
            bins = torch.frombuffer(data,dtype=torch.float32,count=65,offset=pos)
            if not torch.equal(model.critic.bin_centers,bins) or pos+260+8 != len(data):
                raise ValueError("invalid bin centers or trailing bytes")
        return model

    def pack_pukey(self) -> bytearray:
        """Export exact `PUKEYWT2` binary weights readable by Rust `pukey_engine::CpuNet::load_pukey`."""
        buf = bytearray()
        buf.extend(b"PUKEYWT2")
        buf.extend(struct.pack("<I", 2 | (256 if self.critic_mode == "v4" else 0)))
        header = [
            OBS_DIM,
            GLOBAL_DIM,
            SLOT_DIM,
            OFFER_DIM,
            NUM_ACTIONS,
            self.arch.hidden_dim,
            self.arch.entity_dim,
            self.arch.attn_heads,
            self.arch.token_ffn_dim,
            self.arch.entity_head_hidden,
            self.arch.critic_head_hidden,
            self.arch.moe_experts,
            self.arch.moe_expert_dim,
            NUM_VALUE_BINS,
        ]
        buf.extend(struct.pack("<14I", *header))

        def write_f32s(t: torch.Tensor) -> None:
            arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
            buf.extend(arr.astype("<f4", copy=False).tobytes())

        def write_linear(layer: nn.Linear) -> None:
            out_d, in_d = layer.weight.shape
            buf.extend(struct.pack("<2I", in_d, out_d))
            weight = layer.weight
            # Fold observation ablation into exported input columns (also direct trunk skip).
            for net in (self.actor, self.critic):
                if not net.zero_obs:
                    continue
                if layer in (net.trunk.global_enc, net.trunk.in_proj, net.trunk.slot_enc):
                    weight = weight.detach().clone()
                    if layer is net.trunk.slot_enc:
                        weight[:, 24:26] = 0
                    else:
                        weight[:, 182:186] = 0
            write_f32s(weight)
            write_f32s(layer.bias)

        def write_ln(ln: nn.LayerNorm) -> None:
            dim = ln.normalized_shape[0]
            buf.extend(struct.pack("<I", dim))
            write_f32s(ln.weight)
            write_f32s(ln.bias)

        def write_moe(m: MoeResBlock) -> None:
            write_ln(m.ln)
            write_linear(m.router)
            write_linear(m.fc1)
            write_linear(m.fc2)

        def write_trunk(tr: EquivariantTrunk) -> None:
            write_linear(tr.global_enc)
            write_linear(tr.slot_enc)
            write_linear(tr.offer_enc)
            write_ln(tr.attn_ln)
            write_linear(tr.attn_qkv)
            write_linear(tr.attn_out)
            write_ln(tr.tok_ffn_ln)
            write_linear(tr.tok_ffn1)
            write_linear(tr.tok_ffn2)
            write_linear(tr.in_proj)
            write_moe(tr.moe1)
            write_moe(tr.moe2)
            write_ln(tr.final_ln)

        write_trunk(self.actor.trunk)
        for lyr in (
            self.actor.board,
            self.actor.trick_family,
            self.actor.slot_fc1,
            self.actor.slot_fc2,
            self.actor.discard,
            self.actor.fam_rule,
            self.actor.shop_decision,
            self.actor.offer_fc1,
            self.actor.offer_fc2,
        ):
            write_linear(lyr)

        write_trunk(self.critic.trunk)
        write_linear(self.critic.value_fc1)
        write_linear(self.critic.value_fc2)
        if self.critic_mode == "v4":
            for head in (self.critic.head_a, self.critic.head_b):
                write_linear(head[0])
                write_linear(head[2])
        else:
            write_linear(self.critic.survival_fc1)
            write_linear(self.critic.survival_fc2)
        write_f32s(self.critic.bin_centers)

        buf.extend(struct.pack("<Q", _fnv(buf, len(buf))))
        return buf
