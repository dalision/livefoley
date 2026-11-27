# Copyright (c) 2026 The LiveFoley Authors.
# Licensed under CC BY-NC 4.0 (see LICENSE).
"""Start-up self-check: Triton must be installed and able to compile and launch every kind
of kernel LiveFoley uses, on the target GPU.

The probe runs in a subprocess, so a crash inside the CUDA driver (seen with Triton on old
drivers: a segmentation fault at the first kernel launch) is caught and reported instead of
killing the caller. A PASS is cached per (python, torch, triton, GPU, driver,
LD_LIBRARY_PATH) in ~/.cache/livefoley/selfcheck.json, so it costs time only once.

    python -m livefoley.selfcheck            # run the check, print the result
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

TESTED_TRITON = ("3.6", "3.8")
INSTALL_CMD = "pip install triton==3.6.0"
COMPAT_HINT = "export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:$LD_LIBRARY_PATH"
OPT_OUT = ("To run without Triton anyway (about 5x slower, not real time, outputs still correct): "
           "pass --no_triton (CLI), allow_no_triton=True (Python API) or set LIVEFOLEY_NO_TRITON=1.")
NO_TRITON_BANNER = """\
==========================================================================================
[livefoley] WARNING: running WITHOUT Triton (--no_triton / allow_no_triton / LIVEFOLEY_NO_TRITON=1)
  The custom GPU kernels and torch.compile are disabled. Outputs are still correct, but
  generation is about 5x slower (RTF ~3.4 instead of ~0.66 at hop 0.08 s on an A800) and
  NOT real time. Install Triton (""" + INSTALL_CMD + """) and run scripts/check_env.py.
=========================================================================================="""


class TritonCheckError(RuntimeError):
    pass


def no_triton_requested(allow_no_triton=None) -> bool:
    if allow_no_triton is not None:
        return bool(allow_no_triton)
    return os.environ.get("LIVEFOLEY_NO_TRITON", "").strip().lower() in ("1", "true", "yes")


# ----------------------------------------------------------------------------- probe (child)
def _probe(device_index: int) -> dict:
    """Compile + launch each kernel kind once and compare with the PyTorch reference."""
    res = {}
    import torch
    torch.cuda.set_device(device_index)
    dev = torch.device("cuda", device_index)
    try:
        import triton
    except Exception as e:  # noqa: BLE001
        res["import"] = f"FAIL triton cannot be imported ({type(e).__name__}: {e})"
        return res
    res["triton"] = triton.__version__
    from livefoley import kernels
    if not kernels.TRITON_AVAILABLE:
        res["import"] = f"FAIL {kernels._why}"
        return res
    res["import"] = "PASS"
    kernels._strict = True
    g = torch.Generator(device=dev).manual_seed(0)

    def step(name, fn):
        try:
            fn()
            res[name] = "PASS"
        except Exception as e:  # noqa: BLE001
            res[name] = f"FAIL {type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"

    def snake():
        from livefoley.kernels import snake as S
        kernels.set_level("exact")
        x = torch.randn(1, 8, 300, device=dev, generator=g)
        a = torch.randn(8, device=dev, generator=g) * 0.1
        b = torch.randn(8, device=dev, generator=g) * 0.1
        y = S.snake_beta(x, a, b, 1e-9)
        assert y is not None, "kernel did not run"
        ref = x + (1.0 / (torch.exp(b)[None, :, None] + 1e-9)) * pow(torch.sin(x * torch.exp(a)[None, :, None]), 2)
        assert torch.equal(y, ref), "output differs from PyTorch"

    def divattn(level):
        from livefoley.kernels import divattn as D
        from livefoley.synchformer.model import DividedAttention, _patch_av, qkv_attn
        torch.manual_seed(0)
        m = DividedAttention(128, num_heads=2, qkv_bias=True).to(dev)
        x = torch.randn(1, 1 + 8 * 16, 128, device=dev, generator=g)
        outs = {}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for lv in ("off", level):
                kernels.set_level(lv)
                for pat, dims in ((("b (f n) d", "(b n) f d"), {"n": 16}), (("b (f n) d", "(b f) n d"), {"f": 8})):
                    if lv != "off":     # make sure the fused path really runs
                        qkv = m.qkv(x)
                        assert D._divided_attention(qkv, 2, m.scale, pat[0], pat[1], dims,
                                                    qkv_attn, _patch_av) is not None, "kernel did not run"
                    outs[(lv, pat)] = m(x, pat[0], pat[1], **dims).float()
        for pat in (("b (f n) d", "(b n) f d"), ("b (f n) d", "(b f) n d")):
            a, b = outs[("off", pat)], outs[(level, pat)]
            if level == "exact":
                assert torch.equal(a, b), "exact divided attention differs from PyTorch"
            else:
                assert torch.allclose(a, b, rtol=0.05, atol=0.05), "fast divided attention far from PyTorch"

    def syncnorm():
        from livefoley.kernels import syncnorm as N
        kernels.set_level("fast")
        ln = torch.nn.LayerNorm(128, eps=1e-6).to(dev)
        x = torch.randn(64, 128, device=dev, generator=g)
        d = torch.randn(64, 128, device=dev, generator=g).bfloat16()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            got = N.ln_cast(x, ln, d)
            assert got is not None, "kernel did not run"
            ref = ln(x + d)
        assert torch.allclose(got[1].float(), ref.float(), rtol=0.02, atol=0.02), "fused LayerNorm far from PyTorch"

    def compiled():
        def f(x, w):
            return torch.sin(x @ w) * 2 + 1
        x = torch.randn(16, 32, device=dev, generator=g)
        w = torch.randn(32, 32, device=dev, generator=g)
        cf = torch.compile(f, mode="reduce-overhead", fullgraph=True)
        for _ in range(3):
            y = cf(x, w)
        torch.cuda.synchronize()
        assert torch.allclose(y, f(x, w), rtol=1e-3, atol=1e-3), "compiled result differs"

    step("snake", snake)
    step("divattn_exact", lambda: divattn("exact"))
    step("divattn_fast", lambda: divattn("fast"))
    step("syncnorm_fast", syncnorm)
    step("torch_compile", compiled)
    torch.cuda.synchronize()
    return res


# ----------------------------------------------------------------------------- parent
def _versions():
    import importlib.metadata as md
    import torch
    out = {"python": sys.executable, "torch": torch.__version__}
    try:
        out["triton"] = md.version("triton")
    except md.PackageNotFoundError:
        out["triton"] = None
    return out


def _cache_file() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "livefoley" / "selfcheck.json"


def cuda_driver_version():
    """CUDA driver API version of the libcuda in use (e.g. 12040), or None."""
    try:
        import ctypes
        v = ctypes.c_int()
        if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(v)) == 0:
            return v.value
    except Exception:  # noqa: BLE001
        pass
    return None


def _cache_key(device_index, vers):
    import torch
    drv = cuda_driver_version()
    return json.dumps([vers, torch.cuda.get_device_name(device_index), drv,
                       os.environ.get("LD_LIBRARY_PATH", ""), Path(__file__).stat().st_mtime], sort_keys=True)


def run_check(device_index: int = 0, force: bool = False, timeout: int = 900) -> dict:
    """Returns {"ok": bool, "steps": {...}, "problem": str, "fix": str}."""
    vers = _versions()
    if vers["triton"] is None:
        return {"ok": False, "steps": {"import": "FAIL triton is not installed"}, "versions": vers,
                "problem": "Triton is not installed.", "fix": INSTALL_CMD}
    major_minor = ".".join(vers["triton"].split(".")[:2])
    try:
        if tuple(int(p) for p in major_minor.split(".")) < (3, 0):
            return {"ok": False, "steps": {"import": f"FAIL triton {vers['triton']} < 3.0"}, "versions": vers,
                    "problem": f"Triton {vers['triton']} is too old (need >= 3.0, tested 3.6 / 3.8).",
                    "fix": INSTALL_CMD}
    except ValueError:
        pass
    try:                       # cheap in-process check first (also guards a stale cached PASS)
        import triton
        vers["triton_path"] = getattr(triton, "__file__", None)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "steps": {"import": f"FAIL triton cannot be imported ({type(e).__name__}: {e})"},
                "versions": vers, "problem": f"Triton is installed but cannot be imported ({type(e).__name__}: {e}).",
                "fix": INSTALL_CMD}
    key = _cache_key(device_index, vers)
    cf = _cache_file()
    if not force:
        try:
            if json.loads(cf.read_text()).get(key) == "PASS":
                return {"ok": True, "steps": {"cached": "PASS"}, "versions": vers, "problem": "", "fix": ""}
        except Exception:  # noqa: BLE001
            pass
    src = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", "livefoley.selfcheck", "--probe", str(device_index)]
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return {"ok": False, "steps": {"probe": "FAIL timeout"}, "versions": vers,
                "problem": f"the Triton probe did not finish within {timeout} s", "fix": INSTALL_CMD}
    out = r.stdout.decode(errors="replace")
    steps = {}
    for line in out.splitlines():
        if line.startswith("LIVEFOLEY_PROBE "):
            steps = json.loads(line[len("LIVEFOLEY_PROBE "):])
    if r.returncode < 0 or (r.returncode != 0 and not steps):
        sig = -r.returncode if r.returncode < 0 else None
        tail = " | ".join(r.stderr.decode(errors="replace").strip().splitlines()[-3:])
        crash = f"crashed with signal {sig}" + (" (segmentation fault)" if sig == 11 else "") if sig else \
            f"exited with code {r.returncode}"
        return {"ok": False, "steps": {"probe": f"FAIL {crash}"}, "versions": vers,
                "problem": f"launching a Triton kernel {crash}. {tail}",
                "fix": ("This usually means the CUDA driver's libcuda is too old for this Triton build. "
                        f"Use the CUDA forward-compatibility library if your system has it ({COMPAT_HINT}), "
                        f"update the NVIDIA driver, or reinstall Triton ({INSTALL_CMD}).")}
    bad = {k: v for k, v in steps.items() if isinstance(v, str) and v.startswith("FAIL")}
    if bad:
        return {"ok": False, "steps": steps, "versions": vers,
                "problem": "; ".join(f"{k}: {v[5:]}" for k, v in bad.items()),
                "fix": f"reinstall Triton ({INSTALL_CMD}) and check the CUDA driver ({COMPAT_HINT} may help)"}
    try:
        cf.parent.mkdir(parents=True, exist_ok=True)
        data = {}
        if cf.exists():
            try:
                data = json.loads(cf.read_text())
            except Exception:  # noqa: BLE001
                data = {}
        data[key] = "PASS"
        cf.write_text(json.dumps(data))
    except OSError:
        pass
    return {"ok": True, "steps": steps, "versions": vers, "problem": "", "fix": ""}


def format_failure(res: dict) -> str:
    return ("LiveFoley needs a working Triton (tested 3.6.0 and 3.8.0) for its GPU kernels and torch.compile.\n"
            f"  Self-check failed: {res['problem']}\n"
            f"  Fix: {res['fix']}\n"
            "  Details: python scripts/check_env.py\n"
            f"  {OPT_OUT}")


def require_triton(device_index: int = 0, allow_no_triton=None) -> bool:
    """True if Triton is usable; False if the user opted out (banner printed); raises
    TritonCheckError otherwise."""
    if no_triton_requested(allow_no_triton):
        print(NO_TRITON_BANNER, file=sys.stderr, flush=True)
        from . import kernels
        kernels.opt_out()
        return False
    res = run_check(device_index)
    if not res["ok"]:
        raise TritonCheckError(format_failure(res))
    return True


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--probe":
        print("LIVEFOLEY_PROBE " + json.dumps(_probe(int(sys.argv[2]))), flush=True)
    else:
        r = run_check(force=True)
        print(json.dumps(r, indent=1))
        sys.exit(0 if r["ok"] else 1)
