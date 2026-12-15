"""Load trusted PyTorch model sources, run decisions and accumulate per-seat returns."""

from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import sys
from threading import RLock
from types import ModuleType

import numpy as np
import torch


_rng_lock = RLock()


@contextmanager
def seeded(seed, device="cpu"):
    """Scope global RNGs for model construction, a worker batch, or a live decision."""
    device = torch.device(device)
    devices = [device] if device.type == "cuda" else []
    with _rng_lock, torch.random.fork_rng(devices=devices):
        py_state = random.getstate()
        np_state = np.random.get_state()
        try:
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            yield
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


@lru_cache(maxsize=128)
def _model_class(path, source):
    # Source is a trusted group member's single model.py. Import without leaving a
    # __pycache__ in the portable checkpoint tree. Distinct versions can coexist.
    name = "_arena_plugin_" + sha256(str(path).encode() + source).hexdigest()
    module = ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
        model = getattr(module, "Model", None)
        if not isinstance(model, type) or not issubclass(model, torch.nn.Module):
            raise TypeError("请在 model.py 中定义继承 torch.nn.Module 的 Model 类。")
        if model.forward is torch.nn.Module.forward:
            raise TypeError("Model 缺少 forward(self, obs, memory)。")
        return model
    except Exception:
        sys.modules.pop(name, None)
        raise


class Policy:
    def __init__(self, folder, seed, device="cpu", weights=None, *, clone=False, noise=0.0):
        self.device = torch.device(device)
        path = Path(folder) / "model.py"
        config = path.with_name("config.json")
        self.config = json.loads(config.read_text(encoding="utf-8-sig")) if config.exists() else {}
        if not isinstance(self.config, dict):
            raise ValueError("config.json 应为 JSON 对象。")
        self.optimizer = None
        self.optimizer_state = None
        self.optimizer_type = None
        with seeded(seed):
            model_class = _model_class(path, path.read_bytes())
            self.model = model_class(self.config)
            self.supervised = hasattr(self.model, "accumulate_settled")
            self.custom_loss = hasattr(self.model, "accumulate") or hasattr(self.model, "loss")
            if weights is not None:
                data = torch.load(weights, map_location="cpu", weights_only=True)
                self.model.load_state_dict(data["model"], strict=True)
                if not clone:
                    self.optimizer_state = data.get("optimizer")
                    self.optimizer_type = data.get("optimizer_type")
            if noise:
                with torch.no_grad():
                    for param in self.model.parameters():
                        if param.requires_grad:
                            param.add_(torch.randn_like(param), alpha=noise)
            self.model.to(self.device).eval()

    def dump(self):
        output = BytesIO()
        state = self.optimizer.state_dict() if self.optimizer is not None else self.optimizer_state
        torch.save({"model": self.model.state_dict(), "optimizer": state,
                    "optimizer_type": self.optimizer_type}, output)
        return output.getvalue()

    def begin(self, train):
        self.model.train(train)
        if train:
            if self.optimizer is None:
                if hasattr(self.model, "make_optimizer"):
                    self.optimizer = self.model.make_optimizer()
                else:
                    self.optimizer = torch.optim.Adam(
                        self.model.parameters(), lr=float(self.config.get("learning_rate", 3e-4)))
                expected = type(self.optimizer).__name__
                if self.optimizer_type and self.optimizer_type != expected:
                    raise ValueError(f"检查点使用 {self.optimizer_type}，模型创建了 {expected}。请核对 make_optimizer。")
                self.optimizer_type = expected
                if self.optimizer_state is not None:
                    self.optimizer.load_state_dict(self.optimizer_state)
                    self.optimizer_state = None
            self.optimizer.zero_grad(set_to_none=True)

    def decide(self, obs, memory=None, keep=None):
        """Rows of a recurrent batch only disappear (auction ended or player withdrew)."""
        batch = {key: torch.as_tensor(value, device=self.device) for key, value in obs.items()}
        size = len(batch["dense"])
        if memory is None and hasattr(self.model, "initial_memory"):
            memory = self.model.initial_memory(size, self.device)
        elif keep is not None and memory is not None:
            index = torch.as_tensor(keep, device=self.device)
            if isinstance(memory, tuple):
                memory = tuple(component.index_select(0, index) for component in memory)
            else:
                memory = memory.index_select(0, index)
        out = self.model(batch, memory)
        action = out["action"]
        if action.shape != (size,) or action.dtype != torch.int64:
            raise ValueError("模型 action 应为形状 [B] 的 torch.int64 张量。")
        return batch, out

    def accumulate(self, steps, net, total):
        """Scale by games, not by how many times the bot happened to act."""
        returns = torch.as_tensor(net, device=self.device, dtype=torch.float32) / 1_000_000
        fraction = len(net) / total
        if hasattr(self.model, "accumulate"):
            self.model.accumulate(steps, returns, fraction, self.optimizer)
            return
        if hasattr(self.model, "loss"):
            loss = self.model.loss(steps, returns)
        else:
            loss = self.actor_critic(steps, returns)
        if loss.ndim or not loss.requires_grad:
            raise ValueError("训练损失须为可反向传播的标量。")
        (loss * fraction).backward()

    def actor_critic(self, steps, returns):
        entropy_coef = float(self.config.get("entropy_coef", 0.01))
        loss = 0
        for step in steps:
            out = step["out"]
            reward = returns.index_select(0, step["rows"])
            for field in ("log_prob", "value", "entropy"):
                if field not in out or out[field].shape != reward.shape:
                    raise ValueError(f"通用训练器需要模型输出形状为 [B] 的 {field}。")
            advantage = reward - out["value"]
            actor = -out["log_prob"] * advantage.detach() - entropy_coef * out["entropy"]
            loss = loss + (actor + 0.5 * advantage.square()).sum()
        return loss / len(returns)

    def update(self):
        updated = True
        if hasattr(self.model, "update"):
            updated = self.model.update(self.optimizer) is not False
        else:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.config.get("clip_norm", 1.0)),
                                           error_if_nonfinite=True)
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.model.eval()
        return updated


def import_checkpoint(folder, seed, source, *, resume):
    """Normalize one external checkpoint. Never fall back to random parameters."""
    try:
        data = torch.load(source, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError("无法读取 PyTorch 参数。请用 torch.save 保存 state_dict 或训练状态字典。") from error
    if not isinstance(data, dict):
        raise ValueError("参数文件应为 PyTorch state_dict 或训练状态字典。")
    model_state = next((data[key] for key in ("model", "model_state_dict", "state_dict")
                        if isinstance(data.get(key), dict)), data)
    policy = Policy(folder, seed)
    try:
        policy.model.load_state_dict(model_state, strict=True)
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"权重与 model.py 或 config.json 不匹配。{error}") from error
    if resume:
        state = data.get("optimizer", data.get("optimizer_state_dict"))
        if not isinstance(state, dict) or not isinstance(state.get("state"), dict) or not state.get("param_groups"):
            raise ValueError("缺少优化器状态。若只想加载模型参数，请选「导入预训练权重」。")
        policy.optimizer_type = data.get("optimizer_type")
        policy.optimizer_state = state
        try:
            # PyTorch matches optimizer groups by position. Some incompatibilities
            # (e.g. an SGD group loaded into Adam) otherwise surface only on step().
            policy.begin(True)
            optimizer = policy.optimizer
            for group in optimizer.param_groups:
                for key in ("lr", "betas", "eps", "momentum"):
                    if key in optimizer.defaults and key not in group:
                        raise ValueError(f"参数组缺少 {key}。")
                for param in group["params"]:
                    values = optimizer.state.get(param, {})
                    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"):
                        if key in values and values[key].shape != param.shape:
                            raise ValueError(f"{key} 与模型参数形状不符。")
        except (RuntimeError, KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
            raise ValueError(f"优化器状态不匹配，请核对 make_optimizer 和参数组顺序。{error}") from error
    return policy.dump()
