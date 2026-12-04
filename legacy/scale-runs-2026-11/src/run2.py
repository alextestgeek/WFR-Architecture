#!/usr/bin/env python3
"""Run 2: hardware-emulation kill-test first, then leftover MQAR. ~3.5h budget."""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data_utils import (  # noqa: E402
    load_corpus,
    make_mqar_batch,
    masked_acc,
    masked_ce,
    next_token_ce,
    random_windows,
)
from models import make_model, nparams  # noqa: E402
from run_scale import (  # noqa: E402
    cosine_lr,
    eval_ce,
    get_device,
    is_finite_tensor,
    train_lm,
    train_mqar,
)

RESULTS = ROOT / "results"
CKPT = ROOT / "ckpts"
LOGS = ROOT / "logs"
RESULTS.mkdir(exist_ok=True)
CKPT.mkdir(exist_ok=True)
LOGS.mkdir(exist_ok=True)
OUT = RESULTS / "run2.json"

BITS = (8, 6, 4)
NOISE_LEVELS = (0.01, 0.03, 0.10)
NOISE_DRAWS = 5
VAL_BATCHES = 24


def save(report):
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.replace(OUT)


def fake_quant(x: torch.Tensor, bits: int) -> torch.Tensor:
    if bits is None or bits >= 16:
        return x
    qmax = float(2 ** (bits - 1) - 1)
    amax = x.detach().abs().amax().clamp(min=1e-8)
    scale = amax / qmax
    return (x / scale).round().clamp(-qmax, qmax) * scale


def quantize_state_dict(sd, bits):
    out = {}
    for k, v in sd.items():
        if v.dtype.is_floating_point:
            out[k] = fake_quant(v, bits)
        else:
            out[k] = v
    return out


def add_relative_noise(sd, keys_sub, rel_std, generator):
    out = {k: v.clone() if v.dtype.is_floating_point else v for k, v in sd.items()}
    for k, v in list(out.items()):
        if not v.dtype.is_floating_point:
            continue
        if keys_sub is None or any(s in k for s in keys_sub):
            noise = torch.randn(v.shape, device=v.device, dtype=v.dtype, generator=generator)
            out[k] = v * (1.0 + rel_std * noise)
    return out


class ActQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bits):
        return fake_quant(x, bits)

    @staticmethod
    def backward(ctx, g):
        return g, None


def install_act_quant(model, bits):
    hooks = []
    if bits is None:
        return hooks

    def hook(_m, _inp, out):
        if torch.is_tensor(out):
            return ActQuant.apply(out, bits)
        if isinstance(out, (tuple, list)):
            return type(out)(ActQuant.apply(t, bits) if torch.is_tensor(t) else t for t in out)
        return out

    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.LayerNorm, nn.Embedding)):
            hooks.append(m.register_forward_hook(hook))
    return hooks


def remove_hooks(hooks):
    for h in hooks:
        h.remove()


def patch_phase_angle_noise(model, std_turns, generator):
    """Add N(0, std_turns * 2π) to λ angle inside each PhaseSSMBlock.ssm_mix."""
    orig = {}
    std = float(std_turns) * 2 * math.pi

    def make_wrapped(block, fn):
        def wrapped(x):
            # replicate ssm_mix then perturb angle
            xn = block.norm(x)
            n = block.d_state
            parts = block.in_proj(xn)
            u = F.silu(parts[..., : block.d_model])
            b_in, dlt, ph = parts[..., block.d_model :].split([n, n, n], dim=-1)
            delta = F.softplus(dlt + block.delta_bias)
            mag = torch.exp(-delta).clamp(min=1e-4, max=1.0)
            delta_phase = torch.tanh(ph) + 1.0
            angle = block.omega * delta_phase + block.phase_bias
            if std > 0:
                angle = angle + std * torch.randn(
                    angle.shape, device=angle.device, dtype=angle.dtype, generator=generator
                )
            from models import complex_diag_scan

            base = torch.einsum("btd,nd->btn", u, block.B_lti)
            bu = delta * torch.tanh(b_in) * base
            hr, hi = complex_diag_scan(mag, torch.cos(angle), torch.sin(angle), bu, torch.zeros_like(bu))
            y = block.out_proj(torch.cat([hr, hi], dim=-1)) + block.skip(xn)
            return y, xn

        return wrapped

    for i, layer in enumerate(getattr(model, "layers", [])):
        if hasattr(layer, "ssm_mix"):
            orig[i] = layer.ssm_mix
            layer.ssm_mix = make_wrapped(layer, orig[i])
    return orig


def unpatch_phase(model, orig):
    for i, fn in orig.items():
        model.layers[i].ssm_mix = fn


@torch.no_grad()
def eval_condition(model, val, seq_len, batch, device, bits=None, angle_noise=0.0,
                   state_rel_noise=0.0, noise_seed=0, which="phase"):
    # work on a copy of weights so the fp32 model stays clean
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sd = {k: v.clone() for k, v in backup.items()}
    if bits is not None:
        sd = quantize_state_dict(sd, bits)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(noise_seed)
    if state_rel_noise > 0 and which == "mamba":
        # state params: A_log, D, dt_proj, x_proj (B/C)
        sd = add_relative_noise(sd, ("A_log", ".D", "dt_proj", "x_proj"), state_rel_noise, gen)
    model.load_state_dict(sd)
    hooks = install_act_quant(model, bits) if bits is not None else []
    orig = {}
    if angle_noise > 0 and which == "phase":
        # generator on CPU; noise is created on device in the patch via a seeded CPU gen
        # re-seed a device-side generator by using torch.manual_seed around the eval
        torch.manual_seed(noise_seed + 17)
        orig = patch_phase_angle_noise(model, angle_noise, None)
    try:
        ce = eval_ce(model, val, seq_len, batch, VAL_BATCHES, device)
    finally:
        remove_hooks(hooks)
        if orig:
            unpatch_phase(model, orig)
        model.load_state_dict(backup)
    return ce


def main():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    device = get_device()
    started = time.strftime("%Y-%m-%d %H:%M:%S %z")
    budget_sec = 3.4 * 3600
    deadline = time.time() + budget_sec
    print(f"device={device} started={started} budget=3.4h", flush=True)
    print(f"torch={torch.__version__}", flush=True)

    train, val, vocab, corpus = load_corpus()
    print(f"corpus={corpus} vocab={vocab} train={train.numel()} val={val.numel()}", flush=True)
    seq_len, batch = 256, 12
    report = {
        "started": started,
        "device": str(device),
        "torch": torch.__version__,
        "corpus": corpus,
        "vocab": vocab,
        "seq_len": seq_len,
        "batch": batch,
        "note": (
            "Emulation first (phase_nodelta + mamba, 3000 steps, 1 seed), then leftover MQAR. "
            "Phase LM in run 1 used fast weights (delta) because phase_delta_ok stayed True; "
            "this run trains the torus SSM itself (phase_nodelta) for the hardware test."
        ),
    }
    save(report)

    # ---------- 1. Hardware emulation ----------
    report["emulation"] = {"steps": 3000, "seed": 0}
    emu_specs = [("phase", "phase_nodelta"), ("mamba", "mamba")]
    for name, ctor_name in emu_specs:
        if time.time() > deadline - 90 * 60:
            report["emulation"][name] = {"skipped": "time"}
            save(report)
            continue
        print(f"=== EMU TRAIN {ctor_name} ===", flush=True)
        torch.manual_seed(0)
        model = make_model(ctor_name, vocab, "5m").to(device)
        try:
            r = train_lm(
                model, train, val, 3000, batch, seq_len, device,
                seed=0, log_every=200, eval_batches=8, deadline=deadline - 80 * 60,
            )
            r["ctor"] = ctor_name
            ckpt_path = CKPT / f"{ctor_name}_s0.pt"
            torch.save({"state": model.state_dict(), "meta": {k: r[k] for k in r if k != "curve"}}, ckpt_path)
            r["ckpt"] = str(ckpt_path)
            print(f"  trained val_ce={r['val_ce']:.4f} bpc={r['val_bpc']:.4f} tok/s={r['tokens_per_sec']:.0f}", flush=True)

            # fp32 baseline (more val batches)
            model.eval()
            fp32 = eval_ce(model, val, seq_len, batch, VAL_BATCHES, device)
            print(f"  fp32 ce={fp32:.4f}", flush=True)
            conditions = {"fp32": fp32, "quant": {}, "noise": {}, "quant8_noise3": {}}

            # weight+activation quantization
            for bits in BITS:
                ce = eval_condition(model, val, seq_len, batch, device, bits=bits, which=name)
                conditions["quant"][str(bits)] = {
                    "ce": ce,
                    "dce": ce - fp32,
                    "dbpc": (ce - fp32) / math.log(2),
                }
                print(f"  quant {bits}-bit ce={ce:.4f} dce={ce-fp32:+.4f}", flush=True)

            # noise (fp32 weights)
            for lvl in NOISE_LEVELS:
                ces = []
                for draw in range(NOISE_DRAWS):
                    if name == "phase":
                        ce = eval_condition(
                            model, val, seq_len, batch, device,
                            angle_noise=lvl, noise_seed=1000 + int(lvl * 1000) + draw, which="phase",
                        )
                    else:
                        ce = eval_condition(
                            model, val, seq_len, batch, device,
                            state_rel_noise=lvl, noise_seed=2000 + int(lvl * 1000) + draw, which="mamba",
                        )
                    ces.append(ce)
                mean = sum(ces) / len(ces)
                var = sum((c - mean) ** 2 for c in ces) / max(1, len(ces) - 1)
                std = math.sqrt(var)
                conditions["noise"][f"{int(lvl*100)}pct"] = {
                    "mean_ce": mean,
                    "std_ce": std,
                    "dce": mean - fp32,
                    "draws": ces,
                }
                print(f"  noise {lvl:.0%} ce={mean:.4f}±{std:.4f} dce={mean-fp32:+.4f}", flush=True)

            # combined: 8-bit + 3% noise, 5 draws
            ces = []
            for draw in range(NOISE_DRAWS):
                if name == "phase":
                    ce = eval_condition(
                        model, val, seq_len, batch, device,
                        bits=8, angle_noise=0.03, noise_seed=3000 + draw, which="phase",
                    )
                else:
                    ce = eval_condition(
                        model, val, seq_len, batch, device,
                        bits=8, state_rel_noise=0.03, noise_seed=4000 + draw, which="mamba",
                    )
                ces.append(ce)
            mean = sum(ces) / len(ces)
            var = sum((c - mean) ** 2 for c in ces) / max(1, len(ces) - 1)
            conditions["quant8_noise3"] = {
                "mean_ce": mean,
                "std_ce": math.sqrt(var),
                "dce": mean - fp32,
                "draws": ces,
            }
            print(f"  8bit+3% ce={mean:.4f} dce={mean-fp32:+.4f}", flush=True)

            report["emulation"][name] = {"train": r, "eval": conditions}
            save(report)
        except Exception as e:
            print(f"  FAILED {name}: {e}", flush=True)
            traceback.print_exc()
            report["emulation"][name] = {"error": repr(e)}
            save(report)
        del model
        if device.type == "mps":
            torch.mps.empty_cache()

    # ---------- 2. Leftover MQAR ----------
    # Same constructors as the unfinished plan, but phase T=256 uses phase_nodelta
    # if time is tight (delta was ~1s/step on T=128). Default: phase_nodelta for speed.
    report["mqar"] = {}
    n_pairs = {128: 12, 256: 16}
    mqar_batch = {128: 32, 256: 16}
    mqar_steps = {128: 800, 256: 500}
    # T=128: mamba, tf, hyb_phase, hyb_mamba (phase seed0 already done in run 1)
    # T=256: phase, mamba, tf, hyb_phase, hyb_mamba
    jobs = []
    for seed in (0, 1):
        for name in ("mamba", "tf", "hyb_phase", "hyb_mamba"):
            jobs.append((128, seed, name, name))
    for seed in (0, 1):
        jobs.append((256, seed, "phase", "phase_nodelta"))
        for name in ("mamba", "tf", "hyb_phase", "hyb_mamba"):
            jobs.append((256, seed, name, name))

    for length, seed, name, ctor_name in jobs:
        report["mqar"].setdefault(str(length), {}).setdefault(f"seed{seed}", {})
        # leave 2 minutes at the end
        if time.time() > deadline - 120:
            report["mqar"][str(length)][f"seed{seed}"][name] = {"skipped": "time"}
            save(report)
            continue
        print(f"=== MQAR T={length} {ctor_name} seed={seed} ===", flush=True)
        torch.manual_seed(2000 + seed)
        model = make_model(ctor_name, vocab, "5m").to(device)
        try:
            r = train_mqar(
                model, length, mqar_steps[length], mqar_batch[length], vocab, device,
                n_pairs=n_pairs[length], seed=seed, deadline=deadline - 60,
            )
            r["ctor"] = ctor_name
            report["mqar"][str(length)][f"seed{seed}"][name] = r
            print(f"  acc={r['final_acc']:.3f} steps={r['steps_ran']}", flush=True)
        except Exception as e:
            print(f"  FAILED: {e}", flush=True)
            traceback.print_exc()
            report["mqar"][str(length)][f"seed{seed}"][name] = {"error": repr(e)}
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        save(report)

    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    save(report)
    print("DONE", report["finished"], flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        (LOGS / "run2_fatal.txt").write_text(traceback.format_exc())
        raise
