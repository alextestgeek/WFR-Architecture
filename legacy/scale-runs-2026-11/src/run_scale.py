#!/usr/bin/env python3
"""Honest scale test on Mac MPS: phase SSM vs Mamba vs Transformer vs hybrids.

Wall-clock budget ~4–6 hours. Benchmarks a step first, then sets step counts.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW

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

RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
RESULTS.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

NAMES_5M = ["phase", "mamba", "tf", "hyb_phase", "hyb_mamba"]
# phase includes fast weights (delta). If the delta loop is too slow, we
# fall back to phase_nodelta for the timed runs and record why.


def get_device() -> torch.device:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def cosine_lr(step: int, total: int, warmup: int, base: float, min_ratio: float = 0.05) -> float:
    if step < warmup:
        return base * float(step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def is_finite_tensor(x) -> bool:
    return bool(torch.isfinite(x).all().item())


@torch.no_grad()
def eval_ce(model, val, seq_len, batch, n_batches, device) -> float:
    model.eval()
    acc = 0.0
    for _ in range(n_batches):
        x = random_windows(val, seq_len, batch, device)
        logits = model(x)
        acc += float(next_token_ce(logits, x).item())
    model.train()
    return acc / n_batches


def bench_one(name, size, vocab, seq_len, batch, device, steps=8, use_delta=True):
    torch.manual_seed(0)
    ctor_name = name
    if name == "phase" and not use_delta:
        ctor_name = "phase_nodelta"
    model = make_model(ctor_name, vocab, size).to(device)
    model.train()
    opt = AdamW(model.parameters(), lr=6e-4, weight_decay=0.1)
    x = torch.randint(0, vocab, (batch, seq_len), device=device)
    # warmup
    logits = model(x)
    loss = next_token_ce(logits, x)
    loss.backward()
    opt.zero_grad(set_to_none=True)
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.time()
    for _ in range(steps):
        x = torch.randint(0, vocab, (batch, seq_len), device=device)
        logits = model(x)
        loss = next_token_ce(logits, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.time() - t0
    ms = 1000 * elapsed / steps
    tok_s = (batch * seq_len * steps) / elapsed
    p = nparams(model)
    del model, opt
    if device.type == "mps":
        torch.mps.empty_cache()
    return {
        "name": name,
        "ctor": ctor_name,
        "size": size,
        "params": p,
        "ms_per_step": ms,
        "tokens_per_sec": tok_s,
        "seq_len": seq_len,
        "batch": batch,
        "ok": True,
    }


def train_lm(
    model,
    train,
    val,
    steps,
    batch,
    seq_len,
    device,
    base_lr=6e-4,
    warmup=None,
    seed=0,
    log_every=200,
    eval_batches=8,
    deadline=None,
):
    torch.manual_seed(seed)
    model.train()
    opt = AdamW(model.parameters(), lr=base_lr, weight_decay=0.1)
    warmup = warmup if warmup is not None else max(100, steps // 20)
    hist = []
    nan_steps = 0
    ran = 0
    t0 = time.time()
    last_tok = 0
    for step in range(steps):
        if deadline is not None and time.time() > deadline:
            break
        lr = cosine_lr(step, steps, warmup, base_lr)
        for g in opt.param_groups:
            g["lr"] = lr
        x = random_windows(train, seq_len, batch, device)
        logits = model(x)
        loss = next_token_ce(logits, x)
        if not is_finite_tensor(loss):
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        bad = any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters())
        if bad:
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        ran += 1
        last_tok = batch * seq_len
        if step % log_every == 0 or step == steps - 1:
            val_ce = eval_ce(model, val, seq_len, batch, eval_batches, device)
            rec = {
                "step": step,
                "train_ce": float(loss.detach().cpu()),
                "val_ce": val_ce,
                "val_bpc": val_ce / math.log(2),
                "lr": lr,
                "seconds": time.time() - t0,
            }
            hist.append(rec)
            print(
                f"    step {step}/{steps} train={rec['train_ce']:.3f} val_ce={val_ce:.3f} "
                f"bpc={rec['val_bpc']:.3f} t={rec['seconds']:.0f}s",
                flush=True,
            )
    val_ce = eval_ce(model, val, seq_len, batch, max(eval_batches, 16), device)
    elapsed = time.time() - t0
    tok = ran * batch * seq_len
    return {
        "val_ce": val_ce,
        "val_bpc": val_ce / math.log(2),
        "steps_ran": ran,
        "steps_planned": steps,
        "nan_steps": nan_steps,
        "seconds": elapsed,
        "tokens": tok,
        "tokens_per_sec": tok / max(1e-6, elapsed),
        "nparams": nparams(model),
        "seed": seed,
        "curve": hist,
    }


def train_mqar(model, length, steps, batch, vocab, device, n_pairs, seed=0, base_lr=6e-4, deadline=None):
    torch.manual_seed(seed)
    model.train()
    opt = AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
    warmup = max(50, steps // 20)
    nan_steps = 0
    ran = 0
    t0 = time.time()
    curve = []
    for step in range(steps):
        if deadline is not None and time.time() > deadline:
            break
        lr = cosine_lr(step, steps, warmup, base_lr)
        for g in opt.param_groups:
            g["lr"] = lr
        inp, tgt, mask = make_mqar_batch(batch, length, n_pairs, 32, 32, device)
        logits = model(inp)
        loss = masked_ce(logits, tgt, mask)
        if not is_finite_tensor(loss):
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        bad = any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters())
        if bad:
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        ran += 1
        if step % 100 == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                accs = []
                for _ in range(4):
                    i2, t2, m2 = make_mqar_batch(64, length, n_pairs, 32, 32, device)
                    accs.append(masked_acc(model(i2), t2, m2))
            model.train()
            curve.append({"step": step, "acc": sum(accs) / len(accs), "loss": float(loss.detach().cpu())})
            print(f"    mqar T={length} step {step} acc={curve[-1]['acc']:.3f}", flush=True)
    model.eval()
    ev = []
    with torch.no_grad():
        for _ in range(6):
            i2, t2, m2 = make_mqar_batch(64, length, n_pairs, 32, 32, device)
            ev.append(masked_acc(model(i2), t2, m2))
    return {
        "final_acc": sum(ev) / len(ev),
        "steps_ran": ran,
        "nan_steps": nan_steps,
        "seconds": time.time() - t0,
        "nparams": nparams(model),
        "seed": seed,
        "curve": curve,
        "n_pairs": n_pairs,
    }


def plan_from_bench(bench, budget_sec, seq_len, batch, train_tokens_len, n_models, seeds_5m, want_15m=True):
    """Allocate wall time: 5M LM first, then MQAR, then 15M if leftover."""
    # use slowest 5M model as conservative estimate
    times = [b["ms_per_step"] for b in bench if b.get("size") == "5m" and b.get("ok")]
    if not times:
        raise RuntimeError("bench produced no 5M timings")
    worst_ms = max(times)
    typical_ms = sorted(times)[len(times) // 2]
    # target ~2 epochs of enwik8 (or whole shakespeare many times)
    tokens_per_step = batch * seq_len
    epoch_steps = max(1, train_tokens_len // tokens_per_step)
    # 2 epochs preferred, 1 epoch minimum
    desired = 2 * epoch_steps
    # time for 5M LM: n_models * seeds * steps * ms
    def cost(steps, seeds, ms=None):
        ms = worst_ms if ms is None else ms
        return n_models * seeds * steps * (ms / 1000.0) * 1.15  # 15% eval/overhead

    seeds = seeds_5m
    steps = desired
    # leave 20% of budget for MQAR, 15% for 15M
    lm_budget = budget_sec * 0.62
    while seeds > 1 and cost(steps, seeds) > lm_budget:
        if steps > epoch_steps:
            steps = epoch_steps  # drop to 1 epoch first
        else:
            seeds -= 1
    if cost(steps, seeds) > lm_budget:
        # shrink steps further, keep at least ~0.5 epoch
        min_steps = max(800, epoch_steps // 2)
        steps = int(lm_budget / (n_models * seeds * (worst_ms / 1000.0) * 1.15))
        steps = max(min_steps, steps)

    mqar_budget = budget_sec * 0.22
    # two lengths, same models, maybe fewer seeds
    mqar_seeds = min(seeds, 3)
    # rough: mqar step similar cost (same model size, maybe smaller batch already accounted)
    mqar_steps_128 = 2000
    mqar_steps_256 = 1500
    mqar_cost = n_models * mqar_seeds * (mqar_steps_128 + mqar_steps_256) * (typical_ms / 1000.0) * 1.1
    while mqar_seeds > 1 and mqar_cost > mqar_budget:
        mqar_seeds -= 1
        mqar_cost = n_models * mqar_seeds * (mqar_steps_128 + mqar_steps_256) * (typical_ms / 1000.0) * 1.1
    if mqar_cost > mqar_budget:
        scale = mqar_budget / max(mqar_cost, 1)
        mqar_steps_128 = max(400, int(mqar_steps_128 * scale))
        mqar_steps_256 = max(300, int(mqar_steps_256 * scale))

    leftover = budget_sec - cost(steps, seeds) - (
        n_models * mqar_seeds * (mqar_steps_128 + mqar_steps_256) * (typical_ms / 1000.0) * 1.1
    )
    do_15m = bool(want_15m and leftover > 45 * 60)
    steps_15m = 0
    seeds_15m = 0
    if do_15m:
        times15 = [b["ms_per_step"] for b in bench if b.get("size") == "15m" and b.get("ok")]
        ms15 = max(times15) if times15 else worst_ms * 2.5
        seeds_15m = 1
        steps_15m = min(epoch_steps, int((leftover * 0.85) / (n_models * seeds_15m * (ms15 / 1000.0) * 1.15)))
        steps_15m = max(0, steps_15m)
        if steps_15m < 600:
            do_15m, steps_15m, seeds_15m = False, 0, 0

    return {
        "worst_ms_5m": worst_ms,
        "typical_ms_5m": typical_ms,
        "epoch_steps": epoch_steps,
        "lm_5m_steps": steps,
        "lm_5m_seeds": seeds,
        "mqar_seeds": mqar_seeds,
        "mqar_steps_128": mqar_steps_128,
        "mqar_steps_256": mqar_steps_256,
        "do_15m": do_15m,
        "lm_15m_steps": steps_15m,
        "lm_15m_seeds": seeds_15m,
        "est_lm_5m_sec": cost(steps, seeds),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-hours", type=float, default=4.0)
    ap.add_argument("--bench-only", action="store_true")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--batch-15m", type=int, default=4)
    ap.add_argument("--lm-steps", type=int, default=0, help="0 = auto from budget")
    ap.add_argument("--seeds", type=int, default=0, help="0 = auto")
    ap.add_argument("--no-15m", action="store_true")
    ap.add_argument("--no-delta-ablation", action="store_true")
    ap.add_argument("--mqar-seeds", type=int, default=0)
    ap.add_argument("--mqar-steps-128", type=int, default=0)
    ap.add_argument("--mqar-steps-256", type=int, default=0)
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    device = get_device()
    started = time.strftime("%Y-%m-%d %H:%M:%S %z")
    print(f"device={device} started={started}", flush=True)
    print(f"torch={torch.__version__}", flush=True)

    train, val, vocab, corpus = load_corpus()
    print(f"corpus={corpus} vocab={vocab} train={train.numel()} val={val.numel()}", flush=True)
    seq_len, batch = args.seq, args.batch

    report = {
        "started": started,
        "device": str(device),
        "torch": torch.__version__,
        "corpus": corpus,
        "vocab": vocab,
        "train_tokens": int(train.numel()),
        "val_tokens": int(val.numel()),
        "seq_len": seq_len,
        "batch": batch,
    }

    # ---- bench ----
    print("=== BENCH ===", flush=True)
    bench = []
    phase_delta_ok = True
    for size, b in (("5m", batch), ("15m", args.batch_15m)):
        for name in NAMES_5M:
            use_delta = True
            try:
                print(f"  bench {name} {size} ...", flush=True)
                # Do not bench full-batch phase+delta: it is ~40× slower and OOMs on MPS.
                rec = bench_one(name, size, vocab, seq_len, b, device, steps=6, use_delta=False)
                print(
                    f"    params={rec['params']:,}  {rec['ms_per_step']:.1f} ms/step  "
                    f"{rec['tokens_per_sec']:.0f} tok/s",
                    flush=True,
                )
                # if phase+delta is much slower, also bench nodelta
                if name == "phase":
                    rec_nd = bench_one("phase", size, vocab, seq_len, b, device, steps=6, use_delta=False)
                    rec["nodelta_ms_per_step"] = rec_nd["ms_per_step"]
                    rec["nodelta_params"] = rec_nd["params"]
                    rec["nodelta_ctor"] = rec_nd["ctor"]
                    ratio = rec["ms_per_step"] / max(1e-6, rec_nd["ms_per_step"])
                    rec["delta_slowdown"] = ratio
                    print(
                        f"    phase nodelta {rec_nd['ms_per_step']:.1f} ms/step  delta_slowdown={ratio:.2f}x",
                        flush=True,
                    )
                    if ratio > 3.0 and size == "5m":
                        phase_delta_ok = False
                        print("    NOTE: delta loop >3x slower; main LM will use phase_nodelta and 1 seed of phase+delta", flush=True)
                bench.append(rec)
            except Exception as e:
                print(f"    FAILED {name} {size}: {e}", flush=True)
                traceback.print_exc()
                bench.append({"name": name, "size": size, "ok": False, "error": repr(e)})
    report["bench"] = bench
    report["phase_delta_ok"] = phase_delta_ok
    (RESULTS / "bench.json").write_text(json.dumps({"bench": bench, "phase_delta_ok": phase_delta_ok}, indent=2))
    if args.bench_only:
        print("bench-only done", flush=True)
        return

    budget_sec = args.budget_hours * 3600
    deadline = time.time() + budget_sec
    plan = plan_from_bench(
        bench, budget_sec, seq_len, batch, int(train.numel()), len(NAMES_5M),
        seeds_5m=(args.seeds or 3), want_15m=not args.no_15m,
    )
    if args.lm_steps:
        plan["lm_5m_steps"] = args.lm_steps
    if args.seeds:
        plan["lm_5m_seeds"] = args.seeds
    if args.no_15m:
        plan["do_15m"] = False
        plan["lm_15m_steps"] = 0
        plan["lm_15m_seeds"] = 0
    if args.mqar_seeds:
        plan["mqar_seeds"] = args.mqar_seeds
    if args.mqar_steps_128:
        plan["mqar_steps_128"] = args.mqar_steps_128
    if args.mqar_steps_256:
        plan["mqar_steps_256"] = args.mqar_steps_256
    report["plan"] = plan
    print("PLAN", json.dumps(plan, indent=2), flush=True)
    (RESULTS / "plan.json").write_text(json.dumps(plan, indent=2))

    def ctor(name, size):
        if name == "phase" and not phase_delta_ok:
            return make_model("phase_nodelta", vocab, size)
        return make_model(name, vocab, size)

    # ---- 5M LM ----
    report["lm_5m"] = {}
    for seed in range(plan["lm_5m_seeds"]):
        report["lm_5m"].setdefault(f"seed{seed}", {})
        for name in NAMES_5M:
            if time.time() > deadline - 20 * 60:
                report["lm_5m"][f"seed{seed}"][name] = {"skipped": "time"}
                continue
            print(f"=== LM 5M {name} seed={seed} ===", flush=True)
            torch.manual_seed(1000 + seed)
            model = ctor(name, "5m").to(device)
            try:
                r = train_lm(
                    model, train, val, plan["lm_5m_steps"], batch, seq_len, device,
                    seed=seed, deadline=deadline - 15 * 60,
                )
                r["ctor"] = "phase_nodelta" if (name == "phase" and not phase_delta_ok) else name
                report["lm_5m"][f"seed{seed}"][name] = r
                print(f"  done val_ce={r['val_ce']:.4f} bpc={r['val_bpc']:.4f} tok/s={r['tokens_per_sec']:.0f}", flush=True)
            except Exception as e:
                print(f"  FAILED: {e}", flush=True)
                traceback.print_exc()
                report["lm_5m"][f"seed{seed}"][name] = {"error": repr(e)}
            del model
            if device.type == "mps":
                torch.mps.empty_cache()
            (RESULTS / "scale_all.json").write_text(json.dumps(report, indent=2))

    # optional 1-seed phase+delta if we skipped it in the main loop
    if (not args.no_delta_ablation) and (not phase_delta_ok) and time.time() < deadline - 25 * 60:
        print("=== LM 5M phase+delta single seed (slow path) ===", flush=True)
        torch.manual_seed(0)
        model = make_model("phase", vocab, "5m").to(device)
        # fewer steps so it fits
        steps = max(400, plan["lm_5m_steps"] // 3)
        try:
            r = train_lm(model, train, val, steps, batch, seq_len, device, seed=0, deadline=deadline - 15 * 60)
            r["ctor"] = "phase"
            report["lm_5m_phase_delta_ablation"] = r
            print(f"  delta val_ce={r['val_ce']:.4f}", flush=True)
        except Exception as e:
            report["lm_5m_phase_delta_ablation"] = {"error": repr(e)}
        del model
        if device.type == "mps":
            torch.mps.empty_cache()
        (RESULTS / "scale_all.json").write_text(json.dumps(report, indent=2))

    # ---- MQAR ----
    report["mqar"] = {}
    n_pairs = {128: 12, 256: 16}
    mqar_batch = {128: 32, 256: 16}
    mqar_steps = {128: plan["mqar_steps_128"], 256: plan["mqar_steps_256"]}
    for length in (128, 256):
        report["mqar"][str(length)] = {}
        for seed in range(plan["mqar_seeds"]):
            report["mqar"][str(length)][f"seed{seed}"] = {}
            for name in NAMES_5M:
                if time.time() > deadline - 10 * 60:
                    report["mqar"][str(length)][f"seed{seed}"][name] = {"skipped": "time"}
                    continue
                print(f"=== MQAR T={length} {name} seed={seed} ===", flush=True)
                torch.manual_seed(2000 + seed)
                model = ctor(name, "5m").to(device)
                try:
                    r = train_mqar(
                        model, length, mqar_steps[length], mqar_batch[length], vocab, device,
                        n_pairs=n_pairs[length], seed=seed, deadline=deadline - 8 * 60,
                    )
                    r["ctor"] = "phase_nodelta" if (name == "phase" and not phase_delta_ok) else name
                    report["mqar"][str(length)][f"seed{seed}"][name] = r
                    print(f"  acc={r['final_acc']:.3f}", flush=True)
                except Exception as e:
                    print(f"  FAILED: {e}", flush=True)
                    traceback.print_exc()
                    report["mqar"][str(length)][f"seed{seed}"][name] = {"error": repr(e)}
                del model
                if device.type == "mps":
                    torch.mps.empty_cache()
                (RESULTS / "scale_all.json").write_text(json.dumps(report, indent=2))

    # ---- 15M LM if time ----
    report["lm_15m"] = {}
    if plan["do_15m"] and plan["lm_15m_steps"] > 0:
        for seed in range(plan["lm_15m_seeds"]):
            report["lm_15m"][f"seed{seed}"] = {}
            for name in NAMES_5M:
                if time.time() > deadline - 8 * 60:
                    report["lm_15m"][f"seed{seed}"][name] = {"skipped": "time"}
                    continue
                print(f"=== LM 15M {name} seed={seed} ===", flush=True)
                torch.manual_seed(3000 + seed)
                model = ctor(name, "15m").to(device)
                try:
                    r = train_lm(
                        model, train, val, plan["lm_15m_steps"], args.batch_15m, seq_len, device,
                        seed=seed, deadline=deadline - 5 * 60,
                    )
                    r["ctor"] = "phase_nodelta" if (name == "phase" and not phase_delta_ok) else name
                    report["lm_15m"][f"seed{seed}"][name] = r
                    print(f"  done val_ce={r['val_ce']:.4f} bpc={r['val_bpc']:.4f}", flush=True)
                except Exception as e:
                    print(f"  FAILED: {e}", flush=True)
                    traceback.print_exc()
                    report["lm_15m"][f"seed{seed}"][name] = {"error": repr(e)}
                del model
                if device.type == "mps":
                    torch.mps.empty_cache()
                (RESULTS / "scale_all.json").write_text(json.dumps(report, indent=2))
    else:
        report["lm_15m"]["skipped"] = "budget"

    report["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    report["elapsed_sec"] = time.time() - time.mktime(time.strptime(started[:19], "%Y-%m-%d %H:%M:%S"))
    (RESULTS / "scale_all.json").write_text(json.dumps(report, indent=2))
    print("DONE", report["finished"], "elapsed", report.get("elapsed_sec"), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        Path("~/wfr-scale/logs/fatal.txt").write_text(traceback.format_exc())
        raise
