"""Native runtime, also embedded verbatim in Torch-only exports."""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F


FIELDS = {'swiglu': ('input',), 'temporal_conv': ('input',), 'self_attention': ('input',), 'cross_attention': ('query', 'context'), 'joint_attention': ('r', 'h'), 'sum': ('inputs',), 'concat_project': ('inputs',)}

def parents(node):
    f = FIELDS[node["op"]]
    return node["inputs"] if f == ("inputs",) else [node[k] for k in f]


def outputs(node):
    i = node["id"]
    return [i+".R", i+".H"] if node["op"] == "joint_attention" else [i]


def axes_of(nodes):
    axes = {"R0": "R", "H0": "H"}
    for n in nodes:
        op = n["op"]
        pp = parents(n)
        if not isinstance(pp, list) or not all(isinstance(p, str) and p in axes for p in pp):
            raise ValueError("only declared, topologically previous ports may be referenced")
        axes_in = [axes[p] for p in pp]
        if op == "joint_attention" and axes_in != ["R", "H"]:
            raise ValueError("joint attention needs ordered R and H ports")
        if op == "cross_attention" and axes_in[0] == axes_in[1]:
            raise ValueError("cross attention requires opposite signed time axes")
        if op in ("sum", "concat_project"):
            if (len(pp) not in ((2, 3) if op == "sum" else (2,)) or len(set(pp)) != len(pp)
                    or len(set(axes_in)) != 1):
                raise ValueError("fusion requires distinct sources of the same time axis")
        axes.update(zip(outputs(n), ["R", "H"] if op == "joint_attention" else axes_in[:1]))
    return axes


class FixedNorm(nn.Module):
    """Checkpoint-compatible SuperMimic normalization; training stats remain caller-owned."""
    def __init__(self, size):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.zeros(()))

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + .01**2)


class SwiGLU(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(d, eps=1e-5)
        self.gate, self.value, self.down = nn.Linear(d, hidden), nn.Linear(d, hidden), nn.Linear(hidden, d)

    def forward(self, x):
        z = self.norm(x)
        return x + self.down(F.silu(self.gate(z)) * self.value(z))


class TemporalConv(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d, eps=1e-5)
        self.conv = nn.Conv1d(d, d, 3, padding=1, groups=d, bias=True)

    def forward(self, x):
        return x + F.silu(self.conv(self.norm(x).transpose(1,2)).transpose(1,2))


def position(axis, d):
    u = torch.arange(1, 11) if axis == "R" else torch.arange(-9, 1)
    phase = u.float()[:, None] / (10000**(torch.arange(0, d, 2).float()/d))
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)[None]


class Attention(nn.Module):
    def __init__(self, d, heads, q_axis, c_axis=None, joint=False):
        super().__init__()
        self.d, self.heads, self.joint = d, heads, joint
        self.nq = nn.LayerNorm(d, eps=1e-5)
        self.nc = nn.LayerNorm(d, eps=1e-5) if c_axis is not None else None
        self.q, self.k, self.v, self.o = (nn.Linear(d,d,bias=False) for _ in range(4))
        self.register_buffer("pq", position(q_axis, d), persistent=False)
        self.register_buffer("pc", position(c_axis or q_axis, d), persistent=False)
        if joint:
            self.qc, self.kc, self.vc, self.oc = (nn.Linear(d,d,bias=False) for _ in range(4))

    def split(self, x):
        return x.reshape(x.shape[0], x.shape[1], self.heads, self.d//self.heads).transpose(1,2)

    def attend(self, q, k, v):
        y = F.scaled_dot_product_attention(self.split(q), self.split(k), self.split(v), dropout_p=0.)
        return y.transpose(1,2).reshape(q.shape[0], q.shape[1], self.d)

    def forward(self, x, c=None):
        a = self.nq(x)
        b = a if c is None else self.nc(c)
        q, k, v = self.q(a+self.pq), self.k(b+self.pc), self.v(b)
        if self.joint:
            q = torch.cat((q, self.qc(b+self.pc)), 1)
            k = torch.cat((self.k(a+self.pq), self.kc(b+self.pc)), 1)
            v = torch.cat((self.v(a), self.vc(b)), 1)
            y = self.attend(q,k,v)
            return x+self.o(y[:,:10]), c+self.oc(y[:,10:])
        return x+self.o(self.attend(q,k,v))


def _read(group, values):
    sources = [values[r] for r in group["sources"]]
    if group["pool"] == "flatten":
        return torch.cat([x.flatten(1) for x in sources], -1)
    if group["pool"] == "mean":
        return torch.cat([x.mean(1) for x in sources], -1)
    return torch.cat([x[:, -1] for x in sources], -1)


class TokenPolicy(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        d, h = m["width"], m["heads"]
        self.obs_norm, self.goal_norm = FixedNorm(99), FixedNorm(730)
        self.stem_r, self.stem_h = nn.Linear(73,d), nn.Linear(99,d)
        self.blocks = nn.ModuleDict()
        axes = axes_of(m["nodes"])
        for n in m["nodes"]:
            op, key = n["op"], n["id"]
            if op == "swiglu": unit = SwiGLU(d, m["hidden"])
            elif op == "temporal_conv": unit = TemporalConv(d)
            elif op == "self_attention": unit = Attention(d,h,axes[n["input"]])
            elif op == "cross_attention": unit = Attention(d,h,axes[n["query"]],axes[n["context"]])
            elif op == "joint_attention": unit = Attention(d,h,"R","H",joint=True)
            elif op == "concat_project": unit = nn.Linear(2*d,d)
            else: continue
            self.blocks[key] = unit
        if len(m["readout"]) == 1:
            self.read, self.action = self._group(m["readout"][0], d)
        else:
            self.groups = nn.ModuleList(nn.ModuleList(self._group(g, d)) for g in m["readout"])

    @staticmethod
    def _group(g, d):
        hidden = nn.Linear(len(g["sources"])*(10 if g["pool"] == "flatten" else 1)*d,d)
        action = nn.Linear(d,g["count"])
        with torch.no_grad():
            action.weight.mul_(.01)
            action.bias.zero_()
        return hidden, action

    def forward(self, obs_hist, goal):
        b = obs_hist.shape[0]
        if tuple(obs_hist.shape) != (b,10,99) or tuple(goal.shape) not in ((b,730), (b,10,73)):
            raise ValueError("policy expects history [B,10,99] and goal [B,10,73] or [B,730]")
        values = {"R0": self.stem_r(self.goal_norm(goal.reshape(b,730)).reshape(b,10,73)),
                  "H0": self.stem_h(self.obs_norm(obs_hist))}
        for n in self.m["nodes"]:
            op, key = n["op"], n["id"]
            x = [values[r] for r in parents(n)]
            if op == "sum":
                values[key] = sum(x) / math.sqrt(len(x))
            elif op == "concat_project":
                values[key] = self.blocks[key](torch.cat(x,-1))
            elif op == "joint_attention":
                values[key+".R"], values[key+".H"] = self.blocks[key](*x)
            else:
                values[key] = self.blocks[key](*x)
        gs = self.m["readout"]
        if len(gs) == 1:
            return self.action(F.silu(self.read(_read(gs[0],values)))).float()
        return torch.cat([head(F.silu(read(_read(g,values))))
                          for g,(read,head) in zip(gs,self.groups)], -1).float()


class WorldBlock(nn.Module):
    def __init__(self, width, block, inject):
        super().__init__()
        self.inject = inject
        self.norm = nn.GroupNorm(8,width)
        kernel = 1 if block == "pointwise" else 3
        dilation = 2 if block == "dilated_residual" else 1
        self.conv1 = nn.Conv2d(width,width,kernel,padding=(kernel//2)*dilation,dilation=dilation)
        self.conv2 = nn.Conv2d(width,width,kernel,padding=kernel//2)
        self.mod = nn.Linear(width, width*(2 if inject == "film" else 1))

    def forward(self,x,c):
        h = self.norm(x)
        z = self.mod(c)[:, :, None, None]
        if self.inject == "film":
            scale, bias = z.chunk(2,1)
            h = h*(1+scale)+bias
        else:
            h = h+z
        return x+self.conv2(F.silu(self.conv1(F.silu(h))))


class WorldDenoiser(nn.Module):
    """DIAMOND inner denoiser ports, not its EDM sampler or bundled game environment."""
    def __init__(self,m):
        super().__init__()
        d = m["width"]
        self.stem = nn.Conv2d(15,d,3,padding=1)
        self.action = nn.Embedding(18,d//4)
        self.cond = nn.Sequential(nn.Linear(d,d), nn.SiLU(), nn.Linear(d,d))
        self.blocks = nn.ModuleList(WorldBlock(d,k,m["inject"]) for k in m["blocks"])
        self.norm_out = nn.GroupNorm(8,d)
        self.out = nn.Conv2d(d,3,3,padding=1)

    def forward(self,noisy_next_obs,c_noise,obs,act):
        b = noisy_next_obs.shape[0]
        if (tuple(noisy_next_obs.shape) != (b,3,64,64) or tuple(c_noise.shape) != (b,)
                or tuple(obs.shape) != (b,12,64,64) or tuple(act.shape) != (b,4) or act.dtype != torch.long):
            raise ValueError("world ports: noisy [B,3,64,64], noise [B], obs [B,12,64,64], int64 actions [B,4]")
        if not all(x.is_floating_point() for x in (noisy_next_obs,c_noise,obs)):
            raise ValueError("world frame and noise ports must be floating point")
        label = self.action(act).flatten(1)
        u = torch.arange(label.shape[1]//2, device=c_noise.device)
        phase = c_noise[:,None].float()*torch.exp(-math.log(10000)*u/max(1,label.shape[1]//2))
        y = self.cond(torch.cat((phase.sin(),phase.cos()),1).to(label.dtype)+label)
        x = self.stem(torch.cat((noisy_next_obs,obs),1))
        for block in self.blocks:
            x = block(x,y)
        return self.out(F.silu(self.norm_out(x)))


def build_spec(setting):
    return (TokenPolicy if setting["kind"] == "token_policy" else WorldDenoiser)(setting["model"])


def denoiser_step_loss(prediction, target):
    """One-step supervised target (caller sets EDM preconditioning/target), not a horizon score."""
    if prediction.ndim != 4 or target.shape != prediction.shape or tuple(target.shape[1:]) != (3,64,64):
        raise ValueError("step loss expects a pair of [B,3,64,64] denoiser tensors")
    return F.mse_loss(prediction,target)


@torch.no_grad()
def rollout_errors(predicted_frames, target_frames, horizons):
    """Index errors in a free-running rollout produced by caller-owned sampler; raw MSE only."""
    if (predicted_frames.ndim != 5 or target_frames.shape != predicted_frames.shape
            or tuple(target_frames.shape[2:]) != (3,64,64)):
        raise ValueError("rollout metric requires paired [B,steps,3,64,64] frame tensors")
    if (not isinstance(horizons,(tuple,list)) or not horizons
            or any(type(h) is not int or not 1 <= h <= target_frames.shape[1] for h in horizons)
            or len(set(horizons)) != len(horizons)):
        raise ValueError("horizons must be unique one-based indices within the realized rollout")
    error = (predicted_frames.float()-target_frames.float()).square().mean(dim=(0,2,3,4))
    return {h:error[h-1] for h in horizons}

SETTING = {'kind': 'token_policy', 'model': {'nodes': [{'h': 'H0', 'id': 'n0', 'op': 'joint_attention', 'r': 'R0'}, {'id': 'n1', 'input': 'n0.H', 'op': 'swiglu'}, {'id': 'n2', 'input': 'n0.R', 'op': 'swiglu'}], 'readout': [{'sources': ['n1', 'n2'], 'count': 14, 'pool': 'flatten'}, {'sources': ['n1', 'n2'], 'count': 15, 'pool': 'flatten'}], 'width': 192, 'heads': 4, 'hidden': 512}}

def build_model():
    return build_spec(SETTING)

def build():
    return build_model()
