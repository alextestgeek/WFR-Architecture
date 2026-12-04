#!/usr/bin/env python3
"""Run 3: final hardware-emulation test.

1) Re-run Mamba noise eval on ckpts/mamba_s0.pt (retrain only if missing).
2) Train phase + fixed fast weights (1-token key shift), then LM/MQAR under
   8/6/4-bit quant (weights, activations, and the runtime W) and 1/3/10% noise
   on params, W, and phase angles, plus 8-bit+3%.
3) Write ΔCE / Δacc vs fp32, side by side with run2 phase_nodelta and mamba.

Budget ≤ 2.5 h. Incremental results/run3.json.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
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
)
from models import make_model, nparams  # noqa: E402
from run_scale import (  # noqa: E402
    eval_ce,
    get_device,
    train_lm,
    train_mqar,
)

RESULTS = ROOT / "results"
CKPT = ROOT / "ckpts"
LOGS = ROOT / "logs"
RESULTS.mkdir(exist_ok=True)
CKPT.mkdir(exist_ok=True)
LOGS.mkdir(exist_ok=True)
OUT = RESULTS / "run3.json"
RUN2 = RESULTS / "run2.json"

BITS = (8, 6, 4)
NOISE_LEVELS = (0.01, 0.03, 0.10)
NOISE_DRAWS = 5
VAL_BATCHES = 24
MQAR_EVAL_BATCHES = 8
MQAR_EVAL_BS = 64
MSK = timezone(timedelta(hours=3), name="Europe/Moscow")


def now_msk() -> str:
    return datetime.now(MSK).strftime("%Y-%m-%d %H:%M:%S %Z")


def eta_msk(seconds_from_now: float) -> str:
    return (datetime.now(MSK) + timedelta(seconds=max(0.0, seconds_from_now))).strftime(
        "%H:%M %Z"
    )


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
    """Relative Gaussian noise. Generate on CPU (MPS rejects a CPU generator)."""
    out = {k: v.clone() if v.dtype.is_floating_point else v for k, v in sd.items()}
    for k, v in list(out.items()):
        if not v.dtype.is_floating_point:
            continue
        if keys_sub is None or any(s in k for s in keys_sub):
            noise = torch.randn(v.shape, dtype=torch.float32, generator=generator)
            noise = noise.to(device=v.device, dtype=v.dtype)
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


def set_w_hw(model, bits=None, noise=0.0):
    for m in model.modules():
        if getattr(m, "use_delta", False) and hasattr(m, "_delta_read"):
            m._hw_w_bits = bits
            m._hw_w_noise = float(noise or 0.0)


def clear_w_hw(model):
    set_w_hw(model, None, 0.0)


def patch_phase_angle_noise(model, std_turns):
    """Add N(0, std_turns * 2π) to λ angle inside each PhaseSSMBlock.ssm_mix."""
    orig = {}
    std = float(std_turns) * 2 * math.pi

    def make_wrapped(block):
        def wrapped(x):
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
                # Device-native randn; caller seeds with torch.manual_seed.
                angle = angle + std * torch.randn(angle.shape, device=angle.device, dtype=angle.dtype)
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
            layer.ssm_mix = make_wrapped(layer)
    return orig


def unpatch_phase(model, orig):
    for i, fn in orig.items():
        model.layers[i].ssm_mix = fn


def apply_condition(model, bits, angle_noise, state_rel_noise, w_noise, noise_seed, which):
    """Mutate model weights/hooks for one eval. Returns a restore callable."""
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sd = {k: v.clone() for k, v in backup.items()}
    if bits is not None:
        sd = quantize_state_dict(sd, bits)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(noise_seed)
    if state_rel_noise > 0:
        if which == "mamba":
            keys = ("A_log", ".D", "dt_proj", "x_proj")
        else:
            keys = None  # all floating params
        sd = add_relative_noise(sd, keys, state_rel_noise, gen)
    model.load_state_dict(sd)
    hooks = install_act_quant(model, bits) if bits is not None else []
    orig = {}
    if angle_noise > 0 and which != "mamba":
        torch.manual_seed(noise_seed + 17)
        orig = patch_phase_angle_noise(model, angle_noise)
    if which != "mamba":
        set_w_hw(model, bits=bits, noise=w_noise)
        if w_noise > 0:
            torch.manual_seed(noise_seed + 31)

    def restore():
        remove_hooks(hooks)
        if orig:
            unpatch_phase(model, orig)
        clear_w_hw(model)
        model.load_state_dict(backup)

    return restore


@torch.no_grad()
def eval_lm_condition(model, val, seq_len, batch, device, bits=None, angle_noise=0.0,
                      state_rel_noise=0.0, w_noise=0.0, noise_seed=0, which="phase"):
    restore = apply_condition(model, bits, angle_noise, state_rel_noise, w_noise, noise_seed, which)
    try:
        return eval_ce(model, val, seq_len, batch, VAL_BATCHES, device)
    finally:
        restore()


@torch.no_grad()
def eval_mqar_acc(model, length, n_pairs, device, n_batches=MQAR_EVAL_BATCHES):
    model.eval()
    accs = []
    for _ in range(n_batches):
        inp, tgt, mask = make_mqar_batch(MQAR_EVAL_BS, length, n_pairs, 32, 32, device)
        accs.append(masked_acc(model(inp), tgt, mask))
    return sum(accs) / len(accs)


@torch.no_grad()
def eval_mqar_condition(model, length, n_pairs, device, bits=None, angle_noise=0.0,
                        state_rel_noise=0.0, w_noise=0.0, noise_seed=0, which="phase"):
    restore = apply_condition(model, bits, angle_noise, state_rel_noise, w_noise, noise_seed, which)
    try:
        return eval_mqar_acc(model, length, n_pairs, device)
    finally:
        restore()


def pack_noise(vals, fp32, higher_is_better=False):
    mean = sum(vals) / len(vals)
    var = sum((c - mean) ** 2 for c in vals) / max(1, len(vals) - 1)
    std = math.sqrt(var)
    delta = mean - fp32
    out = {"mean": mean, "std": std, "delta": delta, "draws": vals}
    if not higher_is_better:
        out["mean_ce"] = mean
        out["std_ce"] = std
        out["dce"] = delta
    else:
        out["mean_acc"] = mean
        out["std_acc"] = std
        out["dacc"] = delta
    return out


def run_lm_suite(model, val, seq_len, batch, device, which, fp32=None, label="LM"):
    model.eval()
    if fp32 is None:
        fp32 = eval_ce(model, val, seq_len, batch, VAL_BATCHES, device)
    print(f"  {label} fp32 ce={fp32:.4f}", flush=True)
    conditions = {"fp32": fp32, "quant": {}, "noise": {}, "quant8_noise3": {}}
    for bits in BITS:
        ce = eval_lm_condition(model, val, seq_len, batch, device, bits=bits, which=which)
        conditions["quant"][str(bits)] = {
            "ce": ce,
            "dce": ce - fp32,
            "dbpc": (ce - fp32) / math.log(2),
        }
        print(f"  {label} quant {bits}-bit ce={ce:.4f} dce={ce - fp32:+.4f}", flush=True)
    for lvl in NOISE_LEVELS:
        ces = []
        for draw in range(NOISE_DRAWS):
            if which == "mamba":
                ce = eval_lm_condition(
                    model, val, seq_len, batch, device,
                    state_rel_noise=lvl, noise_seed=2000 + int(lvl * 1000) + draw, which="mamba",
                )
            else:
                ce = eval_lm_condition(
                    model, val, seq_len, batch, device,
                    angle_noise=lvl, state_rel_noise=lvl, w_noise=lvl,
                    noise_seed=1000 + int(lvl * 1000) + draw, which=which,
                )
            ces.append(ce)
        rec = pack_noise(ces, fp32, higher_is_better=False)
        conditions["noise"][f"{int(lvl * 100)}pct"] = rec
        print(
            f"  {label} noise {lvl:.0%} ce={rec['mean']:.4f}±{rec['std']:.4f} dce={rec['dce']:+.4f}",
            flush=True,
        )
    ces = []
    for draw in range(NOISE_DRAWS):
        if which == "mamba":
            ce = eval_lm_condition(
                model, val, seq_len, batch, device,
                bits=8, state_rel_noise=0.03, noise_seed=4000 + draw, which="mamba",
            )
        else:
            ce = eval_lm_condition(
                model, val, seq_len, batch, device,
                bits=8, angle_noise=0.03, state_rel_noise=0.03, w_noise=0.03,
                noise_seed=3000 + draw, which=which,
            )
        ces.append(ce)
    rec = pack_noise(ces, fp32, higher_is_better=False)
    conditions["quant8_noise3"] = rec
    print(f"  {label} 8bit+3% ce={rec['mean']:.4f} dce={rec['dce']:+.4f}", flush=True)
    return conditions


def run_mqar_suite(model, length, n_pairs, device, which, fp32=None, label="MQAR"):
    model.eval()
    if fp32 is None:
        fp32 = eval_mqar_acc(model, length, n_pairs, device)
    print(f"  {label} T={length} fp32 acc={fp32:.4f}", flush=True)
    conditions = {"fp32": fp32, "quant": {}, "noise": {}, "quant8_noise3": {}}
    for bits in BITS:
        acc = eval_mqar_condition(model, length, n_pairs, device, bits=bits, which=which)
        conditions["quant"][str(bits)] = {"acc": acc, "dacc": acc - fp32}
        print(f"  {label} T={length} quant {bits}-bit acc={acc:.4f} dacc={acc - fp32:+.4f}", flush=True)
    for lvl in NOISE_LEVELS:
        accs = []
        for draw in range(NOISE_DRAWS):
            acc = eval_mqar_condition(
                model, length, n_pairs, device,
                angle_noise=lvl, state_rel_noise=lvl, w_noise=lvl,
                noise_seed=5000 + int(lvl * 1000) + draw, which=which,
            )
            accs.append(acc)
        rec = pack_noise(accs, fp32, higher_is_better=True)
        conditions["noise"][f"{int(lvl * 100)}pct"] = rec
        print(
            f"  {label} T={length} noise {lvl:.0%} acc={rec['mean']:.4f}±{rec['std']:.4f} dacc={rec['dacc']:+.4f}",
            flush=True,
        )
    accs = []
    for draw in range(NOISE_DRAWS):
        acc = eval_mqar_condition(
            model, length, n_pairs, device,
            bits=8, angle_noise=0.03, state_rel_noise=0.03, w_noise=0.03,
            noise_seed=6000 + draw, which=which,
        )
        accs.append(acc)
    rec = pack_noise(accs, fp32, higher_is_better=True)
    conditions["quant8_noise3"] = rec
    print(f"  {label} T={length} 8bit+3% acc={rec['mean']:.4f} dacc={rec['dacc']:+.4f}", flush=True)
    return conditions


def slim_eval(ev, kind="ce"):
    """Compact Δ vs fp32 for the side-by-side table."""
    if not ev:
        return None
    out = {"fp32": ev.get("fp32")}
    if kind == "ce":
        out["quant_dce"] = {k: v.get("dce") for k, v in ev.get("quant", {}).items()}
        out["noise_dce"] = {k: v.get("dce") for k, v in ev.get("noise", {}).items()}
        qn = ev.get("quant8_noise3") or {}
        out["quant8_noise3_dce"] = qn.get("dce")
        out["quant8_noise3_std"] = qn.get("std_ce") or qn.get("std")
    else:
        out["quant_dacc"] = {k: v.get("dacc") for k, v in ev.get("quant", {}).items()}
        out["noise_dacc"] = {k: v.get("dacc") for k, v in ev.get("noise", {}).items()}
        qn = ev.get("quant8_noise3") or {}
        out["quant8_noise3_dacc"] = qn.get("dacc")
        out["quant8_noise3_std"] = qn.get("std_acc") or qn.get("std")
    return out


def build_comparison(report):
    run2 = {}
    if RUN2.exists():
        try:
            run2 = json.loads(RUN2.read_text())
        except Exception as e:
            run2 = {"error": repr(e)}
    emu2 = (run2 or {}).get("emulation") or {}
    mamba_run2 = emu2.get("mamba") or {}
    phase_nd = emu2.get("phase") or {}
    # Prefer this run's completed mamba noise; keep run2 quant.
    mamba_eval = {}
    if isinstance(mamba_run2, dict):
        mamba_eval.update(mamba_run2.get("eval") or {})
    this_mamba = (report.get("mamba_noise") or {}).get("eval")
    if this_mamba:
        # overwrite noise / 8bit+3% / fp32 from the fixed re-run
        for k in ("fp32", "noise", "quant8_noise3"):
            if k in this_mamba:
                mamba_eval[k] = this_mamba[k]
        if "quant" in this_mamba and this_mamba["quant"]:
            mamba_eval["quant"] = this_mamba["quant"]
    phase_d = (report.get("phase_delta") or {})
    return {
        "note": (
            "ΔCE = CE(condition) − CE(fp32), lower/more negative is better or 'free'. "
            "Δacc = acc(condition) − acc(fp32), closer to 0 from below is more robust. "
            "phase_nodelta and mamba quant from run2; mamba noise from this run (run2 crashed). "
            "phase_delta noise = angle + all-parameter relative noise + W noise at the same level; "
            "quant includes the runtime fast-weight matrix W after each write."
        ),
        "lm": {
            "phase_nodelta": slim_eval((phase_nd or {}).get("eval"), "ce"),
            "mamba": slim_eval(mamba_eval, "ce"),
            "phase_delta": slim_eval((phase_d or {}).get("lm_eval"), "ce"),
        },
        "mqar": {
            k: slim_eval(v, "acc")
            for k, v in ((phase_d.get("mqar_eval") or {}) if phase_d else {}).items()
        },
        "run2_mqar_fp32": (run2 or {}).get("mqar"),
    }


@torch.no_grad()
def bench_ms(model, batch, seq, device, steps=8, warmup=2):
    vocab = getattr(model, "tok", None)
    vsz = vocab.num_embeddings if vocab is not None else 256
    x = torch.randint(0, vsz, (batch, seq), device=device)
    model.eval()
    for _ in range(warmup):
        model(x)
        if device.type == "mps":
            torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        model(x)
        if device.type == "mps":
            torch.mps.synchronize()
    dt = (time.perf_counter() - t0) / steps
    return {"ms_per_step": dt * 1000.0, "tokens_per_sec": (batch * seq) / dt, "seconds_per_step": dt}


def maybe_empty(device):
    if device.type == "mps":
        torch.mps.empty_cache()


def main():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    device = get_device()
    started = now_msk()
    budget_sec = 2.5 * 3600
    t_start = time.time()
    deadline = t_start + budget_sec
    print(f"device={device} started={started} budget=2.5h deadline={eta_msk(budget_sec)}", flush=True)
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
        "budget_hours": 2.5,
        "note": (
            "Final hardware test. Mamba noise re-eval on ckpts/mamba_s0.pt with CPU-then-.to(device) "
            "noise (fixes run2 MPS generator bug). Phase + fast weights uses a 1-token key shift "
            "(write key from t-1, value at t, read with current key). Loop kept (chunked DeltaNet "
            "not verified on MPS); steps sized from a real phase+delta timing, not the nodelta bench. "
            "Quant 8/6/4 applies to weights, activations, and W. Noise 1/3/10% is angle + all params + W."
        ),
    }
    report["comparison"] = build_comparison(report)
    save(report)

    # ---------- Speed (measure the delta model this time) ----------
    print("=== BENCH phase (delta, key-shift) vs phase_nodelta vs mamba ===", flush=True)
    bench = {}
    for name in ("phase", "phase_nodelta", "mamba"):
        torch.manual_seed(0)
        m = make_model(name, vocab, "5m").to(device)
        try:
            rec = bench_ms(m, batch, seq_len, device)
            rec["nparams"] = nparams(m)
            rec["use_delta"] = bool(getattr(m, "use_delta", False))
            bench[name] = rec
            print(
                f"  {name} n={rec['nparams']} delta={rec['use_delta']} "
                f"{rec['ms_per_step']:.1f} ms/step  {rec['tokens_per_sec']:.0f} tok/s",
                flush=True,
            )
        except Exception as e:
            print(f"  BENCH FAIL {name}: {e}", flush=True)
            traceback.print_exc()
            bench[name] = {"error": repr(e)}
        del m
        maybe_empty(device)
    report["bench"] = bench
    save(report)
    sec_per_step = float((bench.get("phase") or {}).get("seconds_per_step") or 1.25)
    # Conservative overhead on train_lm (eval every 200 steps).
    train_sec = sec_per_step * 1.12

    # ---------- 1. Mamba noise re-eval ----------
    print("=== MAMBA NOISE RE-EVAL ===", flush=True)
    mamba_ckpt = CKPT / "mamba_s0.pt"
    try:
        torch.manual_seed(0)
        model = make_model("mamba", vocab, "5m").to(device)
        trained = None
        if mamba_ckpt.exists():
            ck = torch.load(str(mamba_ckpt), map_location=device)
            model.load_state_dict(ck["state"] if isinstance(ck, dict) and "state" in ck else ck)
            print(f"  loaded {mamba_ckpt}", flush=True)
            trained = {"ckpt": str(mamba_ckpt), "retrained": False, "meta": (ck.get("meta") if isinstance(ck, dict) else None)}
        else:
            print("  checkpoint missing, retraining mamba 3000 steps", flush=True)
            trained = train_lm(
                model, train, val, 3000, batch, seq_len, device,
                seed=0, log_every=200, eval_batches=8, deadline=deadline - 90 * 60,
            )
            torch.save({"state": model.state_dict(), "meta": {k: trained[k] for k in trained if k != "curve"}}, mamba_ckpt)
            trained["ckpt"] = str(mamba_ckpt)
            trained["retrained"] = True
        ev = run_lm_suite(model, val, seq_len, batch, device, which="mamba", label="mamba")
        report["mamba_noise"] = {"train": trained, "eval": ev}
        report["comparison"] = build_comparison(report)
        save(report)
    except Exception as e:
        print(f"  FAILED mamba noise: {e}", flush=True)
        traceback.print_exc()
        report["mamba_noise"] = {"error": repr(e)}
        save(report)
    try:
        del model
    except Exception:
        pass
    maybe_empty(device)

    # ---------- 2. Phase + fixed fast weights ----------
    # Reserve: LM eval ~25 min, MQAR T=128 train+eval ~25 min, buffer 5 min, optional T=256.
    reserve_after_train = 55 * 60
    remaining = deadline - time.time()
    max_lm_steps = int(max(0, remaining - reserve_after_train) / max(train_sec, 0.05))
    lm_steps = int(min(3000, max_lm_steps))
    if lm_steps < 1500 and remaining - reserve_after_train > 20 * 60:
        # If the bench is pessimistic, still try 1500 and let the train deadline cut.
        lm_steps = 1500
    if lm_steps < 800:
        lm_steps = max(400, lm_steps)
    # ETA: mamba already done; remaining work ≈ train + 25 + 25 + maybe 20
    est_left = lm_steps * train_sec + 25 * 60 + 25 * 60
    print(
        f"=== PHASE+DELTA TRAIN steps={lm_steps} sec/step={sec_per_step:.3f} "
        f"ETA≈{eta_msk(est_left)} hard_limit={eta_msk(deadline - time.time())} ===",
        flush=True,
    )
    report["plan"] = {
        "lm_steps": lm_steps,
        "sec_per_step_bench": sec_per_step,
        "eta": eta_msk(est_left),
        "hard_limit": eta_msk(deadline - time.time()),
    }
    save(report)

    report["phase_delta"] = {}
    try:
        torch.manual_seed(0)
        model = make_model("phase", vocab, "5m").to(device)
        print(f"  nparams={nparams(model)} use_delta={getattr(model, 'use_delta', None)}", flush=True)
        r = train_lm(
            model, train, val, lm_steps, batch, seq_len, device,
            seed=0, log_every=200, eval_batches=8,
            deadline=deadline - reserve_after_train,
        )
        r["ctor"] = "phase"
        r["key_shift"] = True
        ckpt_path = CKPT / "phase_delta_s0.pt"
        torch.save({"state": model.state_dict(), "meta": {k: r[k] for k in r if k != "curve"}}, ckpt_path)
        r["ckpt"] = str(ckpt_path)
        print(
            f"  trained val_ce={r['val_ce']:.4f} bpc={r['val_bpc']:.4f} "
            f"tok/s={r['tokens_per_sec']:.0f} steps={r['steps_ran']}",
            flush=True,
        )
        report["phase_delta"]["train"] = r
        save(report)

        ev = run_lm_suite(model, val, seq_len, batch, device, which="phase_delta", label="phase_delta")
        report["phase_delta"]["lm_eval"] = ev
        report["comparison"] = build_comparison(report)
        save(report)
    except Exception as e:
        print(f"  FAILED phase_delta LM: {e}", flush=True)
        traceback.print_exc()
        report["phase_delta"]["lm_error"] = repr(e)
        save(report)
        model = None

    try:
        del model
    except Exception:
        pass
    maybe_empty(device)

    # ---------- MQAR ----------
    n_pairs = {128: 12, 256: 16}
    mqar_batch = {128: 32, 256: 16}
    mqar_steps = {128: 800, 256: 500}
    report["phase_delta"].setdefault("mqar_train", {})
    report["phase_delta"].setdefault("mqar_eval", {})

    for length in (128, 256):
        # T=256 only if at least 20 min remain after a 15 min reserve for its own eval + buffer
        need = (15 * 60 if length == 128 else 20 * 60) + 12 * 60
        if time.time() > deadline - need:
            msg = "time"
            print(f"  SKIP MQAR T={length} ({msg})", flush=True)
            report["phase_delta"]["mqar_train"][str(length)] = {"skipped": msg}
            save(report)
            continue
        print(f"=== MQAR T={length} phase+delta seed=0 ===", flush=True)
        try:
            torch.manual_seed(2000)
            model = make_model("phase", vocab, "5m").to(device)
            r = train_mqar(
                model, length, mqar_steps[length], mqar_batch[length], vocab, device,
                n_pairs=n_pairs[length], seed=0, deadline=deadline - 12 * 60,
            )
            r["ctor"] = "phase"
            r["key_shift"] = True
            ckpt_path = CKPT / f"phase_delta_mqar_t{length}_s0.pt"
            torch.save({"state": model.state_dict(), "meta": {k: r[k] for k in r if k != "curve"}}, ckpt_path)
            r["ckpt"] = str(ckpt_path)
            print(f"  acc={r['final_acc']:.3f} steps={r['steps_ran']}", flush=True)
            report["phase_delta"]["mqar_train"][str(length)] = r
            save(report)
            ev = run_mqar_suite(model, length, n_pairs[length], device, which="phase_delta", label="phase_delta")
            report["phase_delta"]["mqar_eval"][str(length)] = ev
            report["comparison"] = build_comparison(report)
            save(report)
        except Exception as e:
            print(f"  FAILED MQAR T={length}: {e}", flush=True)
            traceback.print_exc()
            report["phase_delta"]["mqar_train"][str(length)] = {"error": repr(e)}
            save(report)
        try:
            del model
        except Exception:
            pass
        maybe_empty(device)

    report["comparison"] = build_comparison(report)
    report["finished"] = now_msk()
    report["elapsed_sec"] = time.time() - t_start
    save(report)
    print("DONE", report["finished"], flush=True)
    # Print a compact side-by-side for the log
    try:
        print("=== COMPARISON dCE vs fp32 ===", flush=True)
        print(json.dumps(report["comparison"]["lm"], indent=2), flush=True)
        print("=== COMPARISON dACC vs fp32 (phase_delta MQAR) ===", flush=True)
        print(json.dumps(report["comparison"]["mqar"], indent=2), flush=True)
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        (LOGS / "run3_fatal.txt").write_text(traceback.format_exc())
        raise
