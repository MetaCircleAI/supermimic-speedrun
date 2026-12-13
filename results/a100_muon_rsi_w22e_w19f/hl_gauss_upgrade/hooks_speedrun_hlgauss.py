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
        cls.policy_update = policy_update_w24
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
        if path is None and self.iteration%1000!=0 and self.iteration!=self.cfg.iterations:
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
