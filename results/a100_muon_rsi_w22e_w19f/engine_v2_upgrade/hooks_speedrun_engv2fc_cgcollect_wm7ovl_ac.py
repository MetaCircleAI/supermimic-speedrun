"""Explicit runtime integration for training, evaluation and resumable snapshots."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import atexit, fcntl, hashlib, json, os, random, time
import numpy as np
import torch
from policy_dag import make_policy

ARCH=None
CURRENT=None
WRITER=ThreadPoolExecutor(max_workers=1,thread_name_prefix="snapshot")
FUTURES=[]

def atomic_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj,indent=2,default=str)+"\n")
    os.replace(tmp,path)

def flush():
    for f in FUTURES: f.result()
    FUTURES.clear()
atexit.register(flush)

def cpu_tree(value):
    if torch.is_tensor(value): return value.detach().to("cpu",copy=True)
    if isinstance(value,dict): return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list): return [cpu_tree(v) for v in value]
    if isinstance(value,tuple): return tuple(cpu_tree(v) for v in value)
    return value

def rng_state():
    n=np.random.get_state()
    return {"python":random.getstate(),"numpy":[n[0],n[1].tolist(),n[2],n[3],n[4]],
            "torch_cpu":torch.get_rng_state(),"torch_cuda":torch.cuda.get_rng_state_all()}

def restore_rng(r):
    random.setstate(r["python"])
    n=r["numpy"]; np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),n[2],n[3],n[4]))
    torch.set_rng_state(r["torch_cpu"].cpu())
    if torch.cuda.is_available(): torch.cuda.set_rng_state_all([x.cpu() for x in r["torch_cuda"]])

def identity():
    return {"candidate":ARCH["candidate_id"],"data":os.environ.get("SM_DATA_ID","unset"),
            "profile":os.environ.get("SM_PROFILE","adam_ema_bones_8k_v1"),
            "code":os.environ.get("SM_CODE_ID","unset")}

def write_snapshot(path, state):
    # Shared NFS provides the persistence boundary; bound the aggregate writes.
    lockroot=Path(os.environ["SM_ROOT"])/"runtime_locks"
    lockroot.mkdir(exist_ok=True)
    handle=None
    while handle is None:
        for index in range(2):
            f=(lockroot/f"writer{index}.lock").open("a")
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); handle=f; break
            except BlockingIOError: f.close()
        if handle is None: time.sleep(.2)
    try:
        path=Path(path); path.parent.mkdir(exist_ok=True,parents=True)
        temp=path.with_name(path.name+f".tmp.{os.getpid()}")
        torch.save(state,temp)
        os.replace(temp,path)
        atomic_json(path.with_suffix(path.suffix+".receipt.json"),
                    {"iteration":state["iteration"],"bytes":path.stat().st_size,
                     "saved_at":time.time(),"identity":state["experiment_identity"],
                     "resume_level":state.get("resume_level","evaluation_weights")})
    finally:
        fcntl.flock(handle,fcntl.LOCK_UN); handle.close()

def install(architecture_file=None):
    global ARCH,CURRENT
    if architecture_file is not None:
        ARCH=json.loads(Path(architecture_file).read_text())
    from unisupermimic.rl.algos.supermimic.learner import SuperMimicLearner
    from unisupermimic.tasks.motion_tracking.g1.supermimic import evaluate
    from unisupermimic.rl.logging import SuperMimicLogger
    cls=SuperMimicLearner
    from frozen_cfg import build

    def factory(self):
        return build(ARCH, muon=self.cfg.pi_opt == "muon")
    cls._make_policy=factory

    old_wm_factory = cls._make_world_model
    def wm_factory(self):
        wm = old_wm_factory(self)
        wm_cfg = (ARCH or {}).get("setting", {}).get("world_model")
        if wm_cfg and wm_cfg.get("kind") == "swiglu_res":
            import torch.nn as nn
            import torch.nn.functional as F

            class SwiGLUResBlockWM(nn.Module):
                def __init__(self, d: int, ff: int) -> None:
                    super().__init__()
                    self.norm = nn.LayerNorm(d)
                    self.gate = nn.Linear(d, ff)
                    self.value = nn.Linear(d, ff)
                    self.down = nn.Linear(ff, d)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    z = self.norm(x)
                    return x + self.down(F.silu(self.gate(z)) * self.value(z))

            d = int(wm_cfg["d"])
            ff = int(wm_cfg["ff"])
            n_blocks = int(wm_cfg["blocks"])
            layers = [nn.Linear(wm.in_dim, d)]
            for _ in range(n_blocks):
                layers.append(SwiGLUResBlockWM(d, ff))
            layers.append(nn.LayerNorm(d))
            out_head = nn.Linear(d, wm.out_dim)
            nn.init.zeros_(out_head.weight)
            nn.init.zeros_(out_head.bias)
            layers.append(out_head)
            wm.net = nn.Sequential(*layers)
        return wm
    cls._make_world_model = wm_factory


    def eval_factory(env,checkpoint,device=None):
        from unisupermimic.rl.algos.supermimic import networks
        networks.AMP_DTYPE=torch.bfloat16 if checkpoint["args"].get("amp")=="bf16" else None
        policy=build(checkpoint["policy_architecture"],muon=False,checkpoint=checkpoint)
        policy.to(device or env.device)
        policy.load_state_dict(checkpoint["pi"],strict=True)
        return policy.eval()
    evaluate.load_policy=eval_factory

    old_init=cls.__init__
    def init(self,*args,**kwargs):
        global CURRENT
        old_init(self,*args,**kwargs); CURRENT=self
        self.resume_history=[]
        atomic_json(self.log_dir/"architecture.json",ARCH or {"kind":"native","candidate_id":"native"})
        atomic_json(self.log_dir/"identity.json",identity())
    cls.__init__=init

    # Wave 24: SwiGLURes Critic (+ optional HL-Gauss) + optional K-step Aux Action-Chunk Loss
    from unisupermimic.rl.algos.supermimic.optim import MuonAdam as _CriticMuonAdam
    old_init_w24 = cls.__init__
    def init_w24(self, *args, **kwargs):
        old_init_w24(self, *args, **kwargs)
        c_cfg = (ARCH or {}).get("setting", {}).get("critic")
        if c_cfg and c_cfg.get("kind") == "swiglu_res":
            import math
            import torch.nn as nn
            import torch.nn.functional as F
            from unisupermimic.rl.algos.supermimic.networks import run_mlp

            class SwiGLUResBlockCritic(nn.Module):
                def __init__(self, d: int, ff: int) -> None:
                    super().__init__()
                    self.norm = nn.LayerNorm(d)
                    self.gate = nn.Linear(d, ff)
                    self.value = nn.Linear(d, ff)
                    self.down = nn.Linear(ff, d)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    z = self.norm(x)
                    return x + self.down(F.silu(self.gate(z)) * self.value(z))

            in_dim = int(self.critic.norm.mean.numel())
            d = int(c_cfg["d"])
            ff = int(c_cfg["ff"])
            n_blocks = int(c_cfg["blocks"])
            hl_cfg = c_cfg.get("hl_gauss")
            out_dim = int(hl_cfg["num_bins"]) if hl_cfg else 1

            layers = [nn.Linear(in_dim, d)]
            for _ in range(n_blocks):
                layers.append(SwiGLUResBlockCritic(d, ff))
            layers.append(nn.LayerNorm(d))
            out_head = nn.Linear(d, out_dim)
            nn.init.zeros_(out_head.weight)
            nn.init.zeros_(out_head.bias)
            layers.append(out_head)
            self.critic.net = nn.Sequential(*layers).to(self.device)

            if hl_cfg:
                v_min = float(hl_cfg["v_min"])
                v_max = float(hl_cfg["v_max"])
                num_bins = int(hl_cfg["num_bins"])
                sigma_ratio = float(hl_cfg.get("sigma_ratio", 0.75))
                support = torch.linspace(v_min, v_max, num_bins + 1, device=self.device, dtype=torch.float32)
                centers = 0.5 * (support[:-1] + support[1:])
                dv = (v_max - v_min) / num_bins
                sigma = sigma_ratio * dv
                self.critic.register_buffer("hl_support", support)
                self.critic.register_buffer("hl_centers", centers)
                self.critic._hl_vmin = v_min
                self.critic._hl_vmax = v_max
                self.critic._hl_inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * sigma)

                def forward_logits(x, _self=self.critic):
                    return run_mlp(_self.net, _self.norm(x))

                def forward_hl(x, _self=self.critic):
                    logits = _self.forward_logits(x)
                    probs = F.softmax(logits.float(), dim=-1)
                    return (probs * _self.hl_centers).sum(dim=-1)

                self.critic.forward_logits = forward_logits
                self.critic.forward = forward_hl

            self.opt_v = _CriticMuonAdam(
                self.critic,
                [self.critic.net],
                lr=self.cfg.lr,
                betas=(0.9, 0.999),
                fused=(self.device.type == "cuda"),
                capturable=False,
            )
        elif c_cfg and c_cfg.get("kind") == "mlp" and c_cfg.get("hl_gauss"):
            import math
            import torch.nn as nn
            import torch.nn.functional as F
            from unisupermimic.rl.algos.supermimic.networks import mlp as _net_mlp, run_mlp

            hl_cfg = c_cfg["hl_gauss"]
            in_dim = int(self.critic.norm.mean.numel())
            hidden = [int(h) for h in c_cfg["hidden"]]
            num_bins = int(hl_cfg["num_bins"])
            self.critic.net = _net_mlp(in_dim, hidden, num_bins).to(self.device)
            nn.init.zeros_(self.critic.net[-1].weight)
            nn.init.zeros_(self.critic.net[-1].bias)

            v_min = float(hl_cfg["v_min"])
            v_max = float(hl_cfg["v_max"])
            sigma_ratio = float(hl_cfg.get("sigma_ratio", 0.75))
            support = torch.linspace(v_min, v_max, num_bins + 1, device=self.device, dtype=torch.float32)
            centers = 0.5 * (support[:-1] + support[1:])
            dv = (v_max - v_min) / num_bins
            sigma = sigma_ratio * dv
            self.critic.register_buffer("hl_support", support)
            self.critic.register_buffer("hl_centers", centers)
            self.critic._hl_vmin = v_min
            self.critic._hl_vmax = v_max
            self.critic._hl_inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * sigma)

            def forward_logits(x, _self=self.critic):
                return run_mlp(_self.net, _self.norm(x))

            def forward_hl(x, _self=self.critic):
                logits = _self.forward_logits(x)
                probs = F.softmax(logits.float(), dim=-1)
                return (probs * _self.hl_centers).sum(dim=-1)

            self.critic.forward_logits = forward_logits
            self.critic.forward = forward_hl
            self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.lr, fused=(self.device.type == "cuda"))
    cls.__init__ = init_w24

    _sett = (ARCH or {}).get("setting", {})
    _hl_cfg = (_sett.get("critic") or {}).get("hl_gauss")
    _aux_k = int((_sett.get("model") or {}).get("aux_chunk_k", 1))
    _aux_w = float((_sett.get("model") or {}).get("aux_chunk_weight", 0.08))
    if _hl_cfg or _aux_k > 1:
        import torch.nn as nn
        import torch.nn.functional as F
        from unisupermimic.rl.algos.supermimic.geometry import unflatten_state
        from unisupermimic.rl.algos.supermimic.learner import _set_requires_grad

        def policy_update_w24(self):
            start, history = self._sample_valid_starts(self.cfg.pi_batch)
            state = unflatten_state(start["s"])
            context, frames, previous_action = start["xi"], start["f"], start["a_prev"]
            normalized_context = self.mdp.normalize_context(context)
            with torch.no_grad():
                obs_hist = self.mdp.obs(
                    unflatten_state(history["s"]),
                    history["a_prev"],
                    history["xi"],
                    history["f"],
                )
            obs_hist = self.mdp.add_noise(obs_hist)
            obs_hist_0 = obs_hist
            _set_requires_grad(self.wm, False)
            _set_requires_grad(self.critic, False)

            batch_size = self.cfg.pi_batch
            initial_goal = self.mdp.goal(frames, self.cfg.goal_frames)
            goal = initial_goal
            initial_state = state
            states, actions, previous_actions, all_frames, goals = [], [], [], [], []
            try:
                for _ in range(self.cfg.horizon):
                    previous_actions.append(previous_action)
                    state, previous_action, obs_hist, frames, goal = self._imag_step_fn(
                        state,
                        obs_hist,
                        previous_action,
                        frames,
                        context,
                        normalized_context,
                        goal,
                    )
                    states.append(state)
                    actions.append(previous_action)
                    all_frames.append(frames)
                    goals.append(goal)

                def flatten(parts):
                    return torch.stack(parts).flatten(0, 1)

                all_states = tuple(flatten([item[index] for item in states]) for index in range(6))
                flat_frames = flatten(all_frames)
                rewards, dones = self._batched_reward_term(
                    all_states, flat_frames, flatten(actions), flatten(previous_actions)
                )
                rewards = rewards.view(self.cfg.horizon, batch_size)
                dones = dones.view(self.cfg.horizon, batch_size)
                alive = torch.cumprod(1 - dones, 0)
                continuation = torch.cat((torch.ones(1, batch_size, device=self.device), alive[:-1]), 0)
                discount = self.cfg.gamma ** torch.arange(
                    self.cfg.horizon, device=self.device, dtype=torch.float32
                ).unsqueeze(-1)
                objective = (discount * continuation * rewards).sum(0)
                survival = alive[-1]
                reward_sum = (continuation * rewards).detach().sum(0)
                detached_rewards, detached_dones = rewards.detach(), dones.detach()
                if not self.cfg.no_critic:
                    bootstrap = self.critic(
                        self._critic_input_fn(state, frames, normalized_context, goal)
                    )
                    objective = objective + (self.cfg.gamma**self.cfg.horizon) * survival * (
                        bootstrap * self._v_std + self._v_mean
                    )
                loss = -objective.mean()
                if _aux_k > 1:
                    pred_chunk = self.pi.forward_aux_chunk(obs_hist_0, initial_goal)
                    target_chunk = torch.stack(actions[1:_aux_k], dim=1).detach()
                    mask_chunk = continuation[1:_aux_k].transpose(0, 1).unsqueeze(-1)
                    aux_loss = (
                        F.smooth_l1_loss(pred_chunk, target_chunk, beta=0.2, reduction="none") * mask_chunk
                    ).sum() / (mask_chunk.sum().clamp(min=1.0) * 29.0)
                    loss = loss + _aux_w * aux_loss

                self.opt_pi.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
                nn.utils.clip_grad_value_(self.pi.parameters(), 0.1)
                if self.cfg.no_sync:
                    finite = torch.isfinite(grad_norm)
                    for parameter in self.pi.parameters():
                        if parameter.grad is not None:
                            parameter.grad.copy_(torch.where(finite, parameter.grad, 0.0))
                    self.opt_pi.step()
                elif torch.isfinite(grad_norm):
                    self.opt_pi.step()
                if self.pi_avg is not None:
                    self.pi_avg.update_parameters(self.pi)
            finally:
                _set_requires_grad(self.wm, True)
                _set_requires_grad(self.critic, True)

            value_loss = torch.zeros((), device=self.device)
            if not self.cfg.no_critic:
                with torch.no_grad():
                    critic_states = tuple(
                        torch.cat(
                            (
                                initial_state[index].unsqueeze(0),
                                torch.stack([item[index].detach() for item in states]),
                            ),
                            0,
                        ).flatten(0, 1)
                        for index in range(6)
                    )
                    critic_frames = torch.cat(
                        (start["f"].unsqueeze(0), torch.stack(all_frames)), 0
                    ).flatten()
                    critic_goals = torch.cat(
                        (initial_goal.unsqueeze(0), torch.stack(goals)), 0
                    ).flatten(0, 1)
                    critic_context = (
                        normalized_context.unsqueeze(0)
                        .expand(self.cfg.horizon + 1, -1, -1)
                        .flatten(0, 1)
                    )
                    critic_input = self._batched_critic_input(
                        critic_states, critic_frames, critic_context, critic_goals
                    ).view(self.cfg.horizon + 1, batch_size, -1)
                self.critic.norm.update(critic_input)
                with torch.no_grad():
                    values = self.critic(critic_input) * self._v_std + self._v_mean
                    target = values[-1]
                    targets = []
                    for index in range(self.cfg.horizon - 1, -1, -1):
                        target = detached_rewards[index] + self.cfg.gamma * (
                            1 - detached_dones[index]
                        ) * ((1 - self.cfg.lam) * values[index + 1] + self.cfg.lam * target)
                        targets.append(target)
                    targets = torch.stack(targets[::-1])
                    target_mean = targets.mean()
                    target_std = targets.std().clamp(min=1e-2)
                    if not self._v_init:
                        self._v_mean = target_mean.detach()
                        self._v_std = target_std.detach()
                        self._v_init = True
                    else:
                        self._v_mean = (1 - self._v_ema) * self._v_mean + self._v_ema * target_mean
                        self._v_std = (
                            ((1 - self._v_ema) * self._v_std**2 + self._v_ema * target_std**2)
                            .sqrt()
                            .clamp(min=1e-2)
                        )
                    targets = ((targets - self._v_mean) / self._v_std).clamp(-20.0, 20.0)
                flat_input = critic_input[:-1].reshape(-1, critic_input.shape[-1])
                flat_targets = targets.reshape(-1)
                num_samples = flat_input.shape[0]
                minibatch_size = num_samples // self.cfg.critic_minibatches
                if minibatch_size == 0:
                    raise ValueError("critic_minibatches exceeds the number of imagined transitions")
                for _ in range(self.cfg.critic_epochs):
                    permutation = torch.randperm(num_samples, device=self.device)
                    for index in range(self.cfg.critic_minibatches):
                        indices = permutation[index * minibatch_size : (index + 1) * minibatch_size]
                        if _hl_cfg:
                            if not hasattr(self, "_hl_ce_fn"):
                                _supp = self.critic.hl_support
                                _inv = self.critic._hl_inv_sqrt2_sigma
                                _vmin = self.critic._hl_vmin
                                _vmax = self.critic._hl_vmax
                                def _hl_ce(logits, y):
                                    with torch.no_grad():
                                        yc = y.float().clamp(_vmin, _vmax)
                                        cdf = torch.erf((_supp - yc.unsqueeze(-1)) * _inv)
                                        z = (cdf[..., -1:] - cdf[..., :1]).clamp(min=1e-6)
                                        tp = ((cdf[..., 1:] - cdf[..., :-1]) / z).clamp(min=0.0)
                                        tp = tp / tp.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                                    return -(tp * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1).mean()
                                self._hl_ce_fn = self._compile(_hl_ce)
                            value_loss = self._hl_ce_fn(self.critic.forward_logits(flat_input[indices]), flat_targets[indices])
                        else:
                            value_loss = (
                                (self.critic(flat_input[indices]) - flat_targets[indices]) ** 2
                            ).mean()
                        self.opt_v.zero_grad(set_to_none=True)
                        value_loss.backward()
                        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                        self.opt_v.step()

            imagined_reward = (reward_sum / self.cfg.horizon / self.mdp.max_step_reward).mean()
            return (
                loss.detach(),
                value_loss.detach(),
                imagined_reward,
                grad_norm.detach(),
                survival.mean().detach(),
            )

        # === Engine v2: Dual actor_g + critic_g CUDA graphs + sync-free EMA (zero math change) ===
        import itertools as _it
        from torch.utils._foreach_utils import _group_tensors_by_device_and_dtype as _grp_td
        from unisupermimic.rl.algos.supermimic.optim import MuonAdam as _MA

        def _actor_stage_v2(self, start, oh_static, disc, do_ema=True):
            st = unflatten_state(start["s"])
            ctx, fr, ap = start["xi"], start["f"], start["a_prev"]
            nctx = self.mdp.normalize_context(ctx)
            oh = oh_static
            _set_requires_grad(self.wm, False)
            _set_requires_grad(self.critic, False)
            bs = self.cfg.pi_batch
            init_g = self.mdp.goal(fr, self.cfg.goal_frames)
            g = init_g
            init_s = st
            states, actions, prev_as, all_f, goals = [], [], [], [], []
            try:
                for _ in range(self.cfg.horizon):
                    prev_as.append(ap)
                    st, ap, oh, fr, g = self._imag_step_fn(st, oh, ap, fr, ctx, nctx, g)
                    states.append(st); actions.append(ap); all_f.append(fr); goals.append(g)
                def _fl(p): return torch.stack(p).flatten(0, 1)
                all_s = tuple(_fl([x[i] for x in states]) for i in range(6))
                rw, dn = self._batched_reward_term(all_s, _fl(all_f), _fl(actions), _fl(prev_as))
                rw = rw.view(self.cfg.horizon, bs); dn = dn.view(self.cfg.horizon, bs)
                one_m = 1.0 - dn
                alive_step = one_m[0]
                cont_list = [torch.ones(bs, device=self.device)]
                for _t in range(1, self.cfg.horizon):
                    cont_list.append(alive_step)
                    alive_step = alive_step * one_m[_t]
                cont = torch.stack(cont_list, 0)
                surv = alive_step
                obj = (disc * cont * rw).sum(0)
                rsum = (cont * rw).detach().sum(0)
                dr, dd = rw.detach(), dn.detach()
                if not self.cfg.no_critic:
                    if not hasattr(self, "_v2_boot_fn"):
                        self._v2_boot_fn = self._compile(lambda x: self.critic.forward(x))
                    boot = self._v2_boot_fn(self._critic_input_fn(st, fr, nctx, g))
                    obj = obj + (self.cfg.gamma ** self.cfg.horizon) * surv * (boot * self._v_std + self._v_mean)
                loss = -obj.mean()
                self.opt_pi.zero_grad(set_to_none=True)
                loss.backward()
                gn = nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
                nn.utils.clip_grad_value_(self.pi.parameters(), 0.1)
                fin = torch.isfinite(gn)
                for _p in self.pi.parameters():
                    if _p.grad is not None:
                        _p.grad.copy_(torch.where(fin, _p.grad, 0.0))
                self.opt_pi.step()
                if self.pi_avg is not None and do_ema:
                    with torch.no_grad():
                        _om = 1.0 - self.cfg.pi_ema
                        for _al, _ll in self._ema_groups:
                            torch._foreach_lerp_(_al, _ll, _om)
            finally:
                _set_requires_grad(self.wm, True)
                _set_requires_grad(self.critic, True)
            with torch.no_grad():
                cs = tuple(
                    torch.cat((init_s[i].unsqueeze(0), torch.stack([x[i].detach() for x in states])), 0).flatten(0, 1)
                    for i in range(6)
                )
                cf = torch.cat((start["f"].unsqueeze(0), torch.stack(all_f)), 0).flatten()
                cg = torch.cat((init_g.unsqueeze(0), torch.stack(goals)), 0).flatten(0, 1)
                cc = nctx.unsqueeze(0).expand(self.cfg.horizon + 1, -1, -1).flatten(0, 1)
                ci = self._batched_critic_input(cs, cf, cc, cg).view(self.cfg.horizon + 1, bs, -1)
            imag_rew = (rsum / self.cfg.horizon / self.mdp.max_step_reward).mean()
            return loss.detach(), gn.detach(), surv.mean().detach(), imag_rew, dr, dd, ci

        def _critic_stage_v2(self, dr, dd, ci, perms):
            vl = torch.zeros((), device=self.device)
            if self.cfg.no_critic:
                return vl
            self.critic.norm.update(ci)
            with torch.no_grad():
                if not hasattr(self, "_v2_val_fn"):
                    self._v2_val_fn = self._compile(lambda x: self.critic.forward(x))
                vals = self._v2_val_fn(ci) * self._v_std + self._v_mean
                t = vals[-1]; ts = []
                for idx in range(self.cfg.horizon - 1, -1, -1):
                    t = dr[idx] + self.cfg.gamma * (1 - dd[idx]) * ((1 - self.cfg.lam) * vals[idx + 1] + self.cfg.lam * t)
                    ts.append(t)
                ts = torch.stack(ts[::-1])
                tm = ts.mean(); tsd = ts.std().clamp(min=1e-2)
                if not self._v_init:
                    self._v_mean = tm.detach(); self._v_std = tsd.detach(); self._v_init = True
                else:
                    self._v_mean.copy_((1 - self._v_ema) * self._v_mean + self._v_ema * tm)
                    self._v_std.copy_(((1 - self._v_ema) * self._v_std**2 + self._v_ema * tsd**2).sqrt().clamp(min=1e-2))
                ts = ((ts - self._v_mean) / self._v_std).clamp(-20.0, 20.0)
            fi = ci[:-1].reshape(-1, ci.shape[-1])
            ft = ts.reshape(-1)
            ns = fi.shape[0]
            mbs = ns // self.cfg.critic_minibatches
            if mbs == 0:
                raise ValueError("critic_minibatches exceeds the number of imagined transitions")
            if _hl_cfg:
                with torch.no_grad():
                    _s = self.critic.hl_support; _iv = self.critic._hl_inv_sqrt2_sigma
                    yc = ft.float().clamp(self.critic._hl_vmin, self.critic._hl_vmax)
                    cdf = torch.erf((_s - yc.unsqueeze(-1)) * _iv)
                    z = (cdf[..., -1:] - cdf[..., :1]).clamp(min=1e-6)
                    tp = ((cdf[..., 1:] - cdf[..., :-1]) / z).clamp(min=0.0)
                    flat_tp = tp / tp.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            for _e in range(self.cfg.critic_epochs):
                perm = perms[_e]
                for idx in range(self.cfg.critic_minibatches):
                    ii = perm[idx * mbs : (idx + 1) * mbs]
                    if _hl_cfg:
                        if not hasattr(self, "_v2_ce_fn"):
                            self._v2_ce_fn = self._compile(lambda x, tp: -(tp * F.log_softmax(self.critic.forward_logits(x).float(), dim=-1)).sum(dim=-1).mean())
                        vl = self._v2_ce_fn(fi[ii], flat_tp[ii])
                    else:
                        vl = ((self.critic(fi[ii]) - ft[ii]) ** 2).mean()
                    self.opt_v.zero_grad(set_to_none=True)
                    vl.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                    self.opt_v.step()
            return vl.detach()

        def policy_update_v2(self):
            if hasattr(self, "_critic_stream"):
                torch.cuda.current_stream().wait_stream(self._critic_stream)
            start, history = self._sample_valid_starts(self.cfg.pi_batch)
            ns = self.cfg.horizon * self.cfg.pi_batch
            perms = torch.stack([torch.randperm(ns, device=self.device) for _ in range(self.cfg.critic_epochs)])
            if not hasattr(self, "_pi_graph_lr"):
                self._pi_graph_lr = torch.tensor(self.opt_pi.param_groups[0]["lr"], device=self.device)
                self._pi_disc = (self.cfg.gamma ** torch.arange(self.cfg.horizon, device=self.device, dtype=torch.float32)).unsqueeze(-1)
                self._pi_stream = torch.cuda.Stream(device=self.device)
                self._pi_warmups = 0
                if self.pi_avg is not None:
                    avg_items = list(_it.chain(self.pi_avg.module.parameters(), self.pi_avg.module.buffers()))
                    live_items = list(_it.chain(self.pi.parameters(), self.pi.buffers()))
                    a_f = [pa.detach() for pa in avg_items if pa.is_floating_point()]
                    l_f = [pl.detach() for pa, pl in zip(avg_items, live_items) if pa.is_floating_point()]
                    self._ema_groups = [(ls[0], ls[1]) for _, (ls, _) in _grp_td([a_f, l_f]).items()]
            lr = self.opt_pi.param_groups[0]["lr"]
            if not torch.is_tensor(lr):
                self._pi_graph_lr.fill_(lr)
            if isinstance(self.opt_pi, _MA):
                self.opt_pi.capturable = True
            for _g in list(self.opt_pi.param_groups) + list(self.opt_v.param_groups):
                _g["lr"] = self._pi_graph_lr
                _g["capturable"] = True

            s = self._pi_stream
            cur = torch.cuda.current_stream()
            if self._pi_warmups < 3:
                with torch.no_grad():
                    oh = self.mdp.add_noise(self.mdp.obs(unflatten_state(history["s"]), history["a_prev"], history["xi"], history["f"]))
                first_ema = (self._pi_warmups == 0 and self.pi_avg is not None)
                s.wait_stream(cur)
                with torch.cuda.stream(s):
                    a_out = _actor_stage_v2(self, start, oh, self._pi_disc, do_ema=(not first_ema))
                    if first_ema:
                        for pa, pl in zip(_it.chain(self.pi_avg.module.parameters(), self.pi_avg.module.buffers()),
                                          _it.chain(self.pi.parameters(), self.pi.buffers())):
                            pa.detach().copy_(pl.detach())
                    v_out = _critic_stage_v2(self, a_out[4], a_out[5], a_out[6], perms)
                cur.wait_stream(s)
                self._pi_warmups += 1
                if self.pi_avg is not None:
                    self.pi_avg.n_averaged += 1
                return a_out[0], v_out, a_out[3], a_out[1], a_out[2]

            if not hasattr(self, "_actor_g"):
                self._st_hs = history["s"].clone()
                self._st_hap = history["a_prev"].clone()
                self._st_hxi = history["xi"].clone()
                self._st_hf = history["f"].clone()
                torch.cuda.synchronize()
                g0 = torch.cuda.CUDAGraph()
                s.wait_stream(cur)
                with torch.cuda.graph(g0, stream=s):
                    self._st_hobs_raw = self.mdp.obs(unflatten_state(self._st_hs), self._st_hap, self._st_hxi, self._st_hf)
                self._hist_obs_g = g0
                cur.wait_stream(s)
                g0.replay()
                with torch.no_grad():
                    oh = self.mdp.add_noise(self._st_hobs_raw)
                self._st_start = {k: v.clone() for k, v in start.items()}
                self._st_oh = oh.clone()
                self._st_perms = perms.clone()
                torch.cuda.synchronize()
                g1 = torch.cuda.CUDAGraph()
                s.wait_stream(cur)
                with torch.cuda.graph(g1, pool=g0.pool(), stream=s):
                    self._a_out = _actor_stage_v2(self, self._st_start, self._st_oh, self._pi_disc, do_ema=True)
                self._actor_g = g1
                g2 = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g2, pool=g0.pool(), stream=s):
                    self._v_out = _critic_stage_v2(self, self._a_out[4], self._a_out[5], self._a_out[6], self._st_perms)
                self._critic_g = g2
                cur.wait_stream(s)
                g1.replay()
                g2.replay()
                torch.cuda.synchronize()
                self._v_out_async = self._v_out.clone()
            else:
                self._st_hs.copy_(history["s"])
                self._st_hap.copy_(history["a_prev"])
                self._st_hxi.copy_(history["xi"])
                self._st_hf.copy_(history["f"])
                self._hist_obs_g.replay()
                with torch.no_grad():
                    oh = self.mdp.add_noise(self._st_hobs_raw)
                for k, v in start.items():
                    self._st_start[k].copy_(v)
                self._st_oh.copy_(oh)
                self._st_perms.copy_(perms)
                self._actor_g.replay()
                if getattr(self, "_ovl_critic_async", False):
                    if not hasattr(self, "_critic_stream"):
                        self._critic_stream = torch.cuda.Stream(device=self.device)
                    self._critic_stream.wait_stream(cur)
                    with torch.cuda.stream(self._critic_stream):
                        self._critic_g.replay()
                        self._v_out_async = self._v_out.clone()
                    if self.pi_avg is not None:
                        self.pi_avg.n_averaged += 1
                    return self._a_out[0].clone(), self._v_out_async, self._a_out[3].clone(), self._a_out[1].clone(), self._a_out[2].clone()
                self._critic_g.replay()
            if self.pi_avg is not None:
                self.pi_avg.n_averaged += 1
            return self._a_out[0].clone(), self._v_out.clone(), self._a_out[3].clone(), self._a_out[1].clone(), self._a_out[2].clone()

        cls.policy_update = policy_update_v2

    def collect_cg(self, n_steps):
        if n_steps <= 0:
            return
        from unisupermimic.rl.algos.supermimic.geometry import unflatten_state as _uf
        from unisupermimic.rl.contracts.supermimic import SUPERMIMIC_TRANSITION_KEY as _TK
        import torch.nn as _nn

        def _run_pre1(s, ap, xi, f):
            return self.mdp.obs(_uf(s), ap, xi, f)

        def _run_pre2(obs, fresh, f):
            shifted = torch.cat((self.obs_hist[:, 1:], obs.unsqueeze(1)), 1)
            self.obs_hist.copy_(torch.where(fresh[:, None, None], obs.unsqueeze(1).expand_as(self.obs_hist), shifted))
            goal = self.mdp.goal(f, self.cfg.goal_frames)
            self.pi.obs_norm.update(obs)
            self.pi.goal_norm.update(goal)
            return self.pi(self.obs_hist, goal)

        def _run_post(s, s1, a, xi, r):
            ini = _uf(s)
            nxt = _uf(s1)
            self.wm.in_norm.update(self.wm.inputs(ini, a, self.mdp.normalize_context(xi)))
            tgt = self.wm.targets(ini, nxt)
            self.wm.out_norm.update(tgt)
            if self.cfg.wm_structured:
                self.wm.inc_norm.update(self.wm.increments(ini, nxt))
            else:
                self.wm.inc_norm.update(tgt)
            return r.mean() / self.mdp.max_step_reward

        if not hasattr(self, "_cg_collect_warmups"):
            self._cg_collect_warmups = 0
            self._cg_stream = torch.cuda.Stream(device=self.device)

        ovl_active = bool(getattr(self, "_ovl_active", False))
        cur = torch.cuda.current_stream()
        with torch.no_grad():
            for step_idx in range(n_steps):
                info = self._state_info()
                s_in, ap_in, xi_in, f_in, fresh_in = info["s"], info["a_prev"], info["xi"], info["f"], (info["ep_step"] == 0)
                if self._cg_collect_warmups < 3:
                    obs_raw = _run_pre1(s_in, ap_in, xi_in, f_in)
                    obs = self.mdp.add_noise(obs_raw)
                    act_det = _run_pre2(obs, fresh_in, f_in)
                elif not hasattr(self, "_cg_pre1"):
                    self._cg_pre1_in = (s_in.clone(), ap_in.clone(), xi_in.clone(), f_in.clone())
                    obs_probe = _run_pre1(*self._cg_pre1_in)
                    self._cg_pre2_in = (torch.empty_like(obs_probe), fresh_in.clone(), f_in.clone())
                    torch.cuda.synchronize()
                    g1 = torch.cuda.CUDAGraph()
                    self._cg_stream.wait_stream(cur)
                    with torch.cuda.graph(g1, stream=self._cg_stream):
                        self._cg_pre1_out = _run_pre1(*self._cg_pre1_in)
                    self._cg_pre1 = g1
                    cur.wait_stream(self._cg_stream)
                    self._cg_pre1_in[0].copy_(s_in); self._cg_pre1_in[1].copy_(ap_in); self._cg_pre1_in[2].copy_(xi_in); self._cg_pre1_in[3].copy_(f_in)
                    g1.replay()
                    obs = self.mdp.add_noise(self._cg_pre1_out)
                    g2 = torch.cuda.CUDAGraph()
                    self._cg_stream.wait_stream(cur)
                    with torch.cuda.graph(g2, pool=g1.pool(), stream=self._cg_stream):
                        self._cg_pre2_out = _run_pre2(*self._cg_pre2_in)
                    self._cg_pre2 = g2
                    cur.wait_stream(self._cg_stream)
                    self._cg_pre2_in[0].copy_(obs); self._cg_pre2_in[1].copy_(fresh_in); self._cg_pre2_in[2].copy_(f_in)
                    g2.replay()
                    act_det = self._cg_pre2_out
                else:
                    self._cg_pre1_in[0].copy_(s_in); self._cg_pre1_in[1].copy_(ap_in); self._cg_pre1_in[2].copy_(xi_in); self._cg_pre1_in[3].copy_(f_in)
                    self._cg_pre1.replay()
                    obs = self.mdp.add_noise(self._cg_pre1_out)
                    self._cg_pre2_in[0].copy_(obs); self._cg_pre2_in[1].copy_(fresh_in); self._cg_pre2_in[2].copy_(f_in)
                    self._cg_pre2.replay()
                    act_det = self._cg_pre2_out

                action = torch.clamp(act_det + self.cfg.action_noise * torch.randn_like(act_det), -20, 20)

                ovl_this = ovl_active and step_idx == 0
                first_ovl_capture = False
                if ovl_this:
                    wmb = self.cfg.wm_batches
                    lr_val = self.opt_wm.param_groups[0]["lr"]
                    if not torch.is_tensor(lr_val):
                        self._wm_graph_lr.fill_(lr_val)
                    for grp in self.opt_wm.param_groups:
                        grp["lr"] = self._wm_graph_lr
                        grp["capturable"] = True
                    big_win = self.buffer.sample_windows(wmb * self.cfg.wm_batch, self.cfg.wm_window)
                    if not hasattr(self, "_wm_all_inputs"):
                        chunks = [{k: v.chunk(wmb)[b] for k, v in big_win.items()} for b in range(wmb)]
                        self._wm_all_inputs = [{k: v.clone() for k, v in chunks[b].items()} for b in range(wmb)]
                        def _all_wm_steps():
                            loss_b = err_b = None
                            for b in range(wmb):
                                batch = self._wm_all_inputs[b]
                                pred = self._wm_rollout_fn(batch["s"], batch["a"], batch["xi"])
                                loss, last_err = self._wm_err_fn(pred, batch["s1"], batch["mask"])
                                self.opt_wm.zero_grad(set_to_none=True)
                                loss.backward()
                                _nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
                                self.opt_wm.step()
                                m = batch["mask"][:, -1]
                                loss_b = loss.detach() / self.cfg.wm_window
                                err_b = (last_err.detach() * m).sum() / m.sum().clamp(min=1)
                            return loss_b, err_b
                        torch.cuda.synchronize()
                        self._ovl_first_p = next(iter(self.wm.parameters()))
                        self._ovl_before_step = float(self.opt_wm.state[self._ovl_first_p]["step"])
                        g_all = torch.cuda.CUDAGraph()
                        self._wm_graph_stream.wait_stream(cur)
                        with torch.enable_grad():
                            with torch.cuda.graph(g_all, pool=self._wm_graph.pool(), stream=self._wm_graph_stream):
                                self._wm_all_out = _all_wm_steps()
                        self._wm_all_graph = g_all
                        first_ovl_capture = True
                    else:
                        for k, v in big_win.items():
                            for b, ch in enumerate(v.chunk(wmb)):
                                self._wm_all_inputs[b][k].copy_(ch)
                    self._wm_graph_stream.wait_stream(cur)
                    with torch.cuda.stream(self._wm_graph_stream):
                        self._wm_all_graph.replay()

                step_state = self.env.step(action.to(self.env_device) if self._bridged else action)
                tr = step_state.info[_TK]
                if self._bridged:
                    tr = {k: v.to(self.device) for k, v in tr.items()}

                if ovl_this:
                    cur.wait_stream(self._wm_graph_stream)
                    if first_ovl_capture:
                        after_step = float(self.opt_wm.state[self._ovl_first_p]["step"])
                        assert after_step == self._ovl_before_step + wmb, (
                            self._ovl_before_step, after_step, f"wm_all_graph expected +{wmb} opt_wm steps"
                        )
                    self._ovl_wm_res = (self._wm_all_out[0].clone(), self._wm_all_out[1].clone())

                self.buffer.add(tr)

                if self._cg_collect_warmups < 3:
                    rew = _run_post(tr["s"], tr["s1"], tr["a"], tr["xi"], tr["r"])
                    self._cg_collect_warmups += 1
                elif not hasattr(self, "_cg_post"):
                    self._cg_post_in = (tr["s"].clone(), tr["s1"].clone(), tr["a"].clone(), tr["xi"].clone(), tr["r"].clone())
                    torch.cuda.synchronize()
                    g3 = torch.cuda.CUDAGraph()
                    self._cg_stream.wait_stream(cur)
                    with torch.cuda.graph(g3, pool=self._cg_pre1.pool(), stream=self._cg_stream):
                        self._cg_post_out = _run_post(*self._cg_post_in)
                    self._cg_post = g3
                    cur.wait_stream(self._cg_stream)
                    g3.replay()
                    rew = self._cg_post_out.clone()
                else:
                    self._cg_post_in[0].copy_(tr["s"]); self._cg_post_in[1].copy_(tr["s1"]); self._cg_post_in[2].copy_(tr["a"]); self._cg_post_in[3].copy_(tr["xi"]); self._cg_post_in[4].copy_(tr["r"])
                    self._cg_post.replay()
                    rew = self._cg_post_out.clone()

                self.sim_steps += self.env.num_envs
                self.stats["r"].append(rew)
                if "ep_len" in tr:
                    self.stats["ep_len"].append(tr["ep_len"].mean())
                    self.stats["ep_ret"].append(tr["ep_ret_norm"].mean())
                    self.stats["term"].append(tr["term"].float().sum())
                    self.stats["done"].append(tr["done"].float().sum())
    cls.collect = collect_cg

    from unisupermimic.rl.algos.supermimic.optim import MuonAdam
    if not hasattr(MuonAdam,"state"):
        # wm_graph.py checks optimizer.state[param]["step"]; the first WM weight is on Adam.
        MuonAdam.state=property(lambda self:{**self.muon.state,**self.adam.state})
    old_init2=cls.__init__
    def init2(self,*args,**kwargs):
        old_init2(self,*args,**kwargs)
        if isinstance(self.opt_wm,MuonAdam):
            # WM update runs inside a CUDA graph with a device-tensor LR: use the tensor-LR Muon path.
            self.opt_wm.capturable=True
        audit={"pi_opt":self.cfg.pi_opt,"wm_opt":self.cfg.wm_opt}
        for name in ("opt_pi","opt_wm","opt_v"):
            o=getattr(self,name)
            if isinstance(o,MuonAdam):
                audit[name]={"muon_params":sum(p.numel() for g in o.muon.param_groups for p in g["params"]),
                             "muon_tensors":sum(len(g["params"]) for g in o.muon.param_groups),
                             "adam_params":sum(p.numel() for g in o.adam.param_groups for p in g["params"]),
                             "capturable":o.capturable}
        atomic_json(self.log_dir/"optimizer_audit.json",audit)
    cls.__init__=init2

    old_checkpoint=cls._checkpoint
    def checkpoint(self,include_optimizers):
        result=old_checkpoint(self,include_optimizers)
        result["policy_architecture"]=ARCH
        result["experiment_identity"]=identity()
        if include_optimizers:
            result["rng_state"]=rng_state()
            result["value_state"]={"mean":self._v_mean,"std":self._v_std,"init":self._v_init}
            size=self.buffer.size
            result["replay"]={"ptr":self.buffer.ptr,"size":size,"T":self.buffer.T,"N":self.buffer.N,
                              "data":{k:v[:size] for k,v in self.buffer.data.items()}}
            result["collector_diagnostic"]={"obs_hist":self.obs_hist,"info":self._state_info()}
            result["metric_history"]=self.stats
            result["best_metrics"]={}
            result["amp_scaler_state"]=None
            result["resume_history"]=self.resume_history
            result["resume_level"]="model_optimizer_rng_replay_value_stats; collector_reset_nonexact"
        return result
    cls._checkpoint=checkpoint

    def save(self,path=None,include_optimizers=True):
        for future in list(FUTURES):
            if future.done(): future.result(); FUTURES.remove(future)
        # Prevent accumulating unbounded full-replay snapshots in RAM.
        if len(FUTURES)>3: flush()
        destination=Path(path) if path else self.log_dir/"last.pt"
        snapshot=cpu_tree(self._checkpoint(include_optimizers))
        FUTURES.append(WRITER.submit(write_snapshot,destination,snapshot))
        return destination
    cls.save=save
    def save_sparse(self,path=None,include_optimizers=True):
        if path is None and (self.iteration%1000!=0 or self.iteration==self.cfg.iterations):
            return self.log_dir/"last.pt"
        return save(self,path,include_optimizers)
    cls.save=save_sparse

    old_load=cls.load
    def load(self,path):
        ckpt=torch.load(path,map_location="cpu",weights_only=True)
        if ckpt.get("experiment_identity")!=identity():
            raise ValueError("Resume identity mismatch")
        cfg_old=ckpt["args"]; cfg_new=asdict(self.cfg)
        allowed={"iterations","log_every","ckpt_every"}
        if any(cfg_old.get(k)!=v for k,v in cfg_new.items() if k not in allowed):
            raise ValueError("Resume recipe mismatch")
        caps=[(o,o.capturable) for o in (self.opt_wm,self.opt_pi) if isinstance(o,MuonAdam)]
        for o,_ in caps: o.capturable=False
        try: old_load(self,path)
        finally:
            for o,c in caps: o.capturable=c
        state=ckpt.get("value_state")
        if state:
            self._v_mean.copy_(state["mean"].to(self.device)); self._v_std.copy_(state["std"].to(self.device))
            self._v_init=state["init"]
        replay=ckpt.get("replay")
        if replay:
            if (replay["T"],replay["N"])!=(self.buffer.T,self.buffer.N):
                raise ValueError("Replay shape identity mismatch")
            for key,v in replay["data"].items(): self.buffer.data[key][:replay["size"]].copy_(v.to(self.device))
            self.buffer.ptr=replay["ptr"]; self.buffer.size=replay["size"]
        self.resume_history=ckpt.get("resume_history",[])+[{"iteration":self.iteration,"level":"collector_reset_nonexact"}]
        restore_rng(ckpt["rng_state"])
        # Simulator/collector internals are freshly initialized; do not restore an
        # observation history that belongs to a different physical state.
        self.obs_hist.zero_()
        self.collect(self.cfg.hist)
        atomic_json(self.log_dir/"resume_receipt.json",{"iteration":self.iteration,
                    "restored":["model_live","model_ema","world_model","critic","optimizers","rng","replay","value_stats"],
                    "not_restored":["simulator_internal_state","collector_trajectory"],
                    "exact":False})
    cls.load=load

    old_log=SuperMimicLogger.log_step
    def log_step(self,iteration,*args,**kwargs):
        result=old_log(self,iteration,*args,**kwargs)
        if CURRENT is not None:
            if iteration%50==0 or iteration==1:
                atomic_json(CURRENT.log_dir/"progress.json",{"status":"training","iteration":iteration,
                       "target":CURRENT.cfg.iterations,"sim_steps":CURRENT.sim_steps,"wall_time":CURRENT.wall_time,
                       "metrics":kwargs,"identity":identity(),"updated_at":time.time()})
            if iteration%1000==0 and iteration%CURRENT.cfg.ckpt_every!=0: CURRENT.save()
        return result
    SuperMimicLogger.log_step=log_step
