#!/usr/bin/env python3
"""Run one engine variant: stop the systemd engine, launch xe-serve with a
composed argument list, warm it up, benchmark, then always restore the service.

Variant spec (bench/variants.json):
  "name": {
    "set":   {"--mtp-k": "2", "--prefill-chunk": "8192"},
    "add":   ["--int8-lm-head"],
    "unset": ["--ngram-table"],
    "env":   {"XE_..." : "..."},
    "unset_env": ["XE_GDN_SSTATE"],          # drop an inherited env var
    "bin":   "/path/to/xe-serve",            # pins --bin for this variant
    "notes": "why"
  }

Usage: variant.py <name> [--classes decode-short,ttft-32k] [--repeat 2] [--bust-cache] [--dry-run]
       variant.py <name> --replay night-replay-k3 [--replay-repeat 2] [--max-out 192]
                      (runs bench/replay.py against the variant instead of xe-bench.py)
       [--bin /path/to/xe-serve]
       [--canary TAG [--canary-tokens 131072,253952]]

--bin selects the binary to bench (default: the live xe-serve/build/xe-serve).
The working directory is derived from the binary (two levels up = its source
root), because xe-serve resolves its kernel pack from $PWD/kernels first: an
rc2 binary must not pick up the v0.14.0 pack in the live tree.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = "/srv/xe"
BIN = f"{ROOT}/xe-serve-v150/build/xe-serve"
BASE_ARGS = f"{ROOT}/bench/base-args.json"
VARIANTS = f"{ROOT}/bench/variants.json"
RESULT_LOG = f"{ROOT}/bench/results-xe.jsonl"
VARIANT_LOG_DIR = f"{ROOT}/logs/variants"
UNIT = "b70-qwen4.service"
HEALTH = "http://127.0.0.1:8090/health"


def compose(name):
    with open(BASE_ARGS) as f:
        args = json.load(f)
    with open(VARIANTS) as f:
        spec_all = json.load(f)
    if name not in spec_all:
        sys.exit(f"unknown variant {name!r}; have {sorted(spec_all)}")
    spec = spec_all[name]
    args = list(args)
    # remove flags requested unset (flag + its value if next token is not a flag)
    for flag in spec.get("unset", []):
        if flag not in args:
            continue
        i = args.index(flag)
        del args[i]
        if i < len(args) and not args[i].startswith("--"):
            del args[i]
    pairs = spec.get("set", {})
    i = 0
    while i < len(args):
        tok = args[i]
        if tok in pairs:
            val = str(pairs[tok])
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                args[i + 1] = val
            else:
                args.insert(i + 1, val)
            i += 2
            continue
        i += 1
    # A set() key that base-args.json does not carry is a *new* engine flag, not
    # a typo: append it. (This used to be a silent no-op -- e.g. the dsp4 and
    # slice arms never reached the engine.)
    for flag, val in pairs.items():
        if flag.startswith("--") and flag not in args:
            args.extend([flag, str(val)])
    for flag in spec.get("add", []):
        if flag in args:
            continue
        if flag in pairs:
            args.extend([flag, str(pairs[flag])])
        else:
            args.append(flag)
    env = dict(os.environ)
    for key in spec.get("unset_env", []):
        env.pop(key, None)
    env.update({k: str(v) for k, v in spec.get("env", {}).items()})
    return args, env, spec


def wait_health(timeout, proc=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            return None, f"process exited rc={proc.returncode}"
        try:
            with urllib.request.urlopen(HEALTH, timeout=2) as r:
                if r.status == 200:
                    return json.loads(r.read()), time.time() - t0
        except Exception:
            pass
        time.sleep(0.5)
    return None, f"timeout after {timeout}s"


def wait_port_free(timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(HEALTH, timeout=1)
            time.sleep(0.5)
        except Exception:
            return time.time() - t0
    return None


def stop_unit():
    subprocess.run(["sudo", "-n", "systemctl", "stop", UNIT], check=True)
    free = wait_port_free()
    if free is None:
        print("WARN: port 8090 still answering after stop", file=sys.stderr)


def start_unit():
    subprocess.run(["sudo", "-n", "systemctl", "start", UNIT], check=True)
    health, dt = wait_health(300)
    if health is None:
        sys.exit(f"FATAL: unit failed to come back: {dt}")
    return dt


def warmup(tag):
    body = json.dumps({
        "model": "qwen4-35b-a3b-xebit4.9",
        "messages": [{"role": "user", "content": f"warmup {tag} reply OK"}],
        "max_tokens": 8, "temperature": 0, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    for _ in range(2):
        req = urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",
                                     data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                r.read()
        except Exception as e:
            print(f"warmup failed: {e}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--classes", default="all")
    ap.add_argument("--classes-file", default=f"{ROOT}/bench/bench-classes-screen.json")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--bust-cache", action="store_true")
    ap.add_argument("--replay", default="", help="tag: run bench/replay.py instead of xe-bench.py")
    ap.add_argument("--replay-cases", default=f"{ROOT}/bench/replay-cases.json")
    ap.add_argument("--replay-repeat", type=int, default=1)
    ap.add_argument("--replay-buckets", default="")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-out", type=int, default=192)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--bin", default=None,
                    help=f"xe-serve binary to bench (default: variant's \"bin\", else {BIN})")
    ap.add_argument("--canary", default="",
                    help="tag prefix: run bench/canary.py while the variant engine is up")
    ap.add_argument("--canary-tokens", default="131072,253952")
    args = ap.parse_args()

    engine_args, env, spec = compose(args.name)
    bin_path = os.path.abspath(args.bin or spec.get("bin") or BIN)
    if not os.access(bin_path, os.X_OK):
        if not args.dry_run:
            sys.exit(f"--bin is not an executable: {bin_path}")
        print(f"WARN: --bin is not an executable yet: {bin_path}", file=sys.stderr)
    # Kernel pack is resolved as $PWD/kernels first; keep the binary's own tree as cwd.
    bin_cwd = os.path.dirname(os.path.dirname(bin_path)) or f"{ROOT}/xe-serve"
    os.makedirs(VARIANT_LOG_DIR, exist_ok=True)
    print("VARIANT:", args.name)
    print("BIN:", bin_path)
    print("CWD:", bin_cwd)
    print("ARGS:", " ".join(engine_args))
    if spec.get("notes"):
        print("NOTES:", spec["notes"])
    print("ENV:", {k: v for k, v in spec.get("env", {}).items()})
    print("WARM:", bool(spec.get("warm")))
    if args.dry_run:
        if args.replay:
            print("REPLAY:", args.replay, "cases:", args.replay_cases,
                  "repeat:", args.replay_repeat, "concurrency:", args.concurrency,
                  "max_out:", args.max_out, "buckets:", args.replay_buckets or "all")
        if args.canary:
            print("CANARY:", args.canary, "tokens:", args.canary_tokens)
        return

    log_path = f"{VARIANT_LOG_DIR}/{args.name}.log"
    meta = {"variant": args.name, "bin": bin_path, "cwd": bin_cwd, "args": engine_args,
            "spec": spec, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    rc = 0
    try:
        stop_unit()
        print("unit stopped; launching variant...", flush=True)
        with open(log_path, "w") as logf:
            proc = subprocess.Popen([bin_path] + engine_args, cwd=bin_cwd,
                                    env=env, stdout=logf, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        health, load = wait_health(900, proc)
        if health is None:
            print(f"FATAL: variant failed to load: {load}", file=sys.stderr)
            rc = 2
        else:
            meta["load_s"] = load
            meta["health"] = health
            print(f"healthy in {load:.1f}s: {health}", flush=True)
            warmup(args.name)
            if args.replay:
                bench_cmd = [sys.executable, f"{ROOT}/bench/replay.py",
                             "--tag", args.replay, "--cases-file", args.replay_cases,
                             "--repeat", str(args.replay_repeat),
                             "--max-out", str(args.max_out),
                             "--concurrency", str(args.concurrency),
                             "--out", RESULT_LOG]
                if args.replay_buckets:
                    bench_cmd += ["--buckets", args.replay_buckets]
            else:
                bench_cmd = [sys.executable, f"{ROOT}/bench/xe-bench.py",
                             "--tag", args.name, "--classes", args.classes,
                             "--classes-file", args.classes_file,
                             "--repeat", str(args.repeat), "--out", RESULT_LOG]
                if not spec.get("warm"):
                    bench_cmd.append("--bust-cache")
            print("bench:", " ".join(bench_cmd), flush=True)
            rc = subprocess.call(bench_cmd)
            if args.canary and rc == 0:
                base_url = HEALTH.rsplit("/", 1)[0]
                meta["canary"] = []
                for tok in [t.strip() for t in args.canary_tokens.split(",") if t.strip()]:
                    canary_tag = f"{args.canary}-{int(tok)//1024}k"
                    canary_cmd = [sys.executable, f"{ROOT}/bench/canary.py",
                                  "--tokens", tok, "--tag", canary_tag,
                                  "--base", base_url, "--root", ROOT]
                    print("canary:", " ".join(canary_cmd), flush=True)
                    crc = subprocess.call(canary_cmd)
                    meta["canary"].append({"tag": canary_tag, "rc": crc})
                    if crc != 0:
                        print(f"WARN: canary {canary_tag} failed rc={crc}", file=sys.stderr)
                        rc = crc or 3
    finally:
        if 'proc' in locals() and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(120):
                if proc.poll() is not None:
                    break
                time.sleep(0.5)
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                time.sleep(2)
        meta["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        print("restoring systemd engine...", flush=True)
        restore = start_unit()
        meta["restore_s"] = restore
        print(f"systemd engine healthy again in {restore:.1f}s", flush=True)
        with open(f"{VARIANT_LOG_DIR}/{args.name}.json", "w") as f:
            json.dump(meta, f, indent=1)
    sys.exit(rc)


if __name__ == "__main__":
    main()
