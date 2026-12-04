# Running Experiment 06 on a remote GPU (local workflow)

SSH settings, host, password, and host key live in the local `RULES.md` (section 6). They are not committed.

## What to copy to the server

Layout under `~/Desktop/WFR-Memory-Test/` (as in RULES):

- `experiments/00-smoke-test/wfr_core.py`
- `experiments/00-smoke-test/phase0_best_config.py`
- `wfr_lm.py`, `wfr_rfp.py` (repository root on the server)
- `experiments/06-rfp-v0/run_rfp_training.py`
- `experiments/06-rfp-v0/test_rfp_vs_baseline.py`

Create the directories first: `experiments/00-smoke-test`, `experiments/06-rfp-v0`, `outputs`.

## PowerShell example (fill `$H` and the password from RULES)

```powershell
$H = "<host key from RULES.md>"
$ROOT = "c:\WFR-Architecture"
$R = "user@<HOST>:~/WFR-Memory-Test"

& "C:\Program Files\PuTTY\plink.exe" -ssh -batch -pw "<PASSWORD>" -hostkey $H user@<HOST> `
  "mkdir -p ~/Desktop/WFR-Memory-Test/experiments/00-smoke-test ~/Desktop/WFR-Memory-Test/experiments/06-rfp-v0 ~/Desktop/WFR-Memory-Test/outputs"

& "C:\Program Files\PuTTY\pscp.exe" -pw "<PASSWORD>" -hostkey $H "$ROOT\experiments\00-smoke-test\wfr_core.py" "$R/experiments/00-smoke-test/wfr_core.py"
& "C:\Program Files\PuTTY\pscp.exe" -pw "<PASSWORD>" -hostkey $H "$ROOT\experiments\00-smoke-test\phase0_best_config.py" "$R/experiments/00-smoke-test/phase0_best_config.py"
& "C:\Program Files\PuTTY\pscp.exe" -pw "<PASSWORD>" -hostkey $H "$ROOT\wfr_lm.py" "$R/wfr_lm.py"
& "C:\Program Files\PuTTY\pscp.exe" -pw "<PASSWORD>" -hostkey $H "$ROOT\wfr_rfp.py" "$R/wfr_rfp.py"
& "C:\Program Files\PuTTY\pscp.exe" -pw "<PASSWORD>" -hostkey $H "$ROOT\experiments\06-rfp-v0\run_rfp_training.py" "$R/experiments/06-rfp-v0/run_rfp_training.py"
& "C:\Program Files\PuTTY\pscp.exe" -pw "<PASSWORD>" -hostkey $H "$ROOT\experiments\06-rfp-v0\test_rfp_vs_baseline.py" "$R/experiments/06-rfp-v0/test_rfp_vs_baseline.py"
```

## Run on the server

Use only the venv interpreter (PyTorch with CUDA), from the `WFR-Memory-Test` root:

```powershell
$remote = "cd ~/Desktop/WFR-Memory-Test && mkdir -p outputs && .venv/bin/python experiments/06-rfp-v0/test_rfp_vs_baseline.py --rfp-version v02 --epochs 50 2>&1 | tee outputs/exp06_rfp_v02_remote.log"
& "C:\Program Files\PuTTY\plink.exe" -ssh -batch -pw "<PASSWORD>" -hostkey $H user@<HOST> $remote
```

Other modes: `--rfp-version all`, `grid_rfp_v02.py`. Copy `grid_rfp_v02.py` into `experiments/06-rfp-v0/` when that grid is needed.

## Download results

```powershell
$OUT = "c:\WFR-Architecture\experiments\06-rfp-v0\outputs\remote_gpu"
New-Item -ItemType Directory -Force -Path $OUT | Out-Null
& "C:\Program Files\PuTTY\pscp.exe" -pw "<PASSWORD>" -hostkey $H `
  "user@<HOST>:~/WFR-Memory-Test/experiments/06-rfp-v0/outputs/ab_rfp_v02.json" "$OUT\"
& "C:\Program Files\PuTTY\pscp.exe" -pw "<PASSWORD>" -hostkey $H `
  "user@<HOST>:~/WFR-Memory-Test/experiments/06-rfp-v0/outputs/rfp_v02_log.json" "$OUT\"
& "C:\Program Files\PuTTY\pscp.exe" -pw "<PASSWORD>" -hostkey $H `
  "user@<HOST>:~/WFR-Memory-Test/outputs/exp06_rfp_v02_remote.log" "$OUT\"
```

The local copy of the last run is the `outputs/remote_gpu/` directory.
