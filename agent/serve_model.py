#!/usr/bin/env python3
import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
import argparse
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
HF_CACHE = _os.path.expandvars("${EYEAI_DATA}/scratch/hf_cache")


def build_cmd(name: str, m: dict) -> list[str]:
    s = m.get("serve")
    if not s:
        raise SystemExit(f"{name}: no `serve:` block — Azure models are not served locally")
    cmd = ["vllm", "serve", s["path"],
           "--served-model-name", m["deployment"],
           "--tensor-parallel-size", str(s["tp"]),
           "--gpu-memory-utilization", str(s["util"]),
           "--max-model-len", str(s.get("max_model_len", 24576)),
           "--host", "0.0.0.0", "--port", str(s.get("port", 8000))]
    if s.get("trust_remote_code"):
        cmd.append("--trust-remote-code")
    if s.get("kv_cache_dtype"):
        cmd += ["--kv-cache-dtype", s["kv_cache_dtype"]]
    if s.get("tool_call_parser"):
        cmd += ["--enable-auto-tool-choice", "--tool-call-parser", s["tool_call_parser"]]
    return cmd


def wrap(name: str, m: dict, jobid: str) -> str:
    s = m["serve"]
    inner = " ".join(build_cmd(name, m))
    env = (f"source /etc/profile.d/lmod.sh; module load vllm/0.23.0; "
           f"export HF_HOME={HF_CACHE}; ")
    if s.get("nccl_p2p_disable"):
        env += "export NCCL_P2P_DISABLE=1; "
    run = (f"setsid {inner} & pid=$!; "
           'trap "kill -TERM -- -$pid 2>/dev/null" EXIT INT TERM; wait $pid')
    return (f"srun --jobid={jobid} --overlap -w {s['node']} -n1 "
            f"bash -lc '{env}{run}'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobid", required=True, help="SLURM job id of the GPU allocation (srun --jobid)")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load((HERE / "configs" / "config.yaml").open())
    models = cfg["models"]
    names = [n for n, m in models.items() if m.get("serve")] if args.all else [args.model]
    if not names or names == [None]:
        sys.exit("give a model name or --all; local models: "
                 + ", ".join(n for n, m in models.items() if m.get("serve")))

    for n in names:
        if n not in models:
            sys.exit(f"unknown model {n!r}")
        line = wrap(n, models[n], args.jobid)
        print(f"\n# {n}  ->  {models[n]['base_url']}")
        print(line)
        if args.run:
            log = HERE / "runtime" / f"vllm_{n}.log"
            log.parent.mkdir(exist_ok=True)
            subprocess.Popen(f"nohup {line} > {log} 2>&1 &", shell=True)
            print(f"# launched, log: {log}")


if __name__ == "__main__":
    main()
