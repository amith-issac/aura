"""Run every registered tool on one image and print a status table.

Usage: python scripts/diagnose_tools.py IMAGE
Outputs are saved to diag_out/.
"""
import argparse
import os
import sys
import time
import traceback

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aura.agents.expert import ExpertAgent
from aura.agents.llm import OpenAILLM
from aura.config import TOOL_REGISTRY
from aura.tools.registry import ToolRegistry


def load_image(path):
    img = Image.open(path).convert("RGB")
    # downscale huge images for speed (max 768 on long side)
    img.thumbnail((768, 768))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    args = ap.parse_args()

    img = load_image(args.image)
    print(f"[DIAG] Input: {args.image} size={img.size}")

    img_np = np.array(img)
    outdir = "diag_out"
    os.makedirs(outdir, exist_ok=True)
    img.save(os.path.join(outdir, "00_input.png"))

    llm = OpenAILLM()  # will fall back to heuristic (no API key)
    registry = ToolRegistry()

    print(f"[DIAG] LLM available: {llm.available}")
    print(f"[DIAG] Degradation types: {list(registry.tools.keys())}")
    print()
    print(f"{'TOOL':28s} {'STATUS':10s} {'TIME':>7s}  {'MEAN delta':>11s}  NOTE")
    print("-" * 95)

    results = []
    for deg, tools in TOOL_REGISTRY.items():
        for t in tools:
            name = t["name"]
            expert = ExpertAgent(degradation_type=deg, llm=llm, tool_registry=registry)
            t0 = time.time()
            try:
                out = expert._apply_tool(img_np.copy(), t)
                dt = time.time() - t0
                out_arr = out if isinstance(out, np.ndarray) else np.array(img)
                if out_arr.shape == img_np.shape:
                    changed = not np.array_equal(out_arr, img_np)
                    try:
                        delta = float(np.mean(np.abs(out_arr.astype(np.float32) - img_np.astype(np.float32))))
                    except Exception:
                        delta = -1.0
                    status = "OK" if (changed and delta > 0.05) else "NO-OP"
                else:
                    # e.g. super-resolution legitimately changes dimensions
                    h_ratio = out_arr.shape[0] / img_np.shape[0]
                    ok_up = abs(h_ratio - round(h_ratio)) < 0.05 and out_arr.mean() > 1.0
                    delta = float(out_arr.mean())
                    status = f"OK (shape {img_np.shape[:2]}->{out_arr.shape[:2]})" if ok_up else "SUSPECT"
                note = t["description"]
                Image.fromarray(out_arr).save(os.path.join(outdir, f"{name}.png"))
            except Exception as e:
                dt = time.time() - t0
                status = "FAIL"
                delta = -1.0
                note = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            print(f"{name:28s} {status:10s} {dt:6.1f}s  {delta:11.2f}  {note}")
            results.append((deg, name, status, dt, delta, note))

    ok = sum(1 for r in results if r[2].startswith("OK"))
    noop = sum(1 for r in results if r[2] == "NO-OP")
    fail = sum(1 for r in results if r[2] == "FAIL")
    print("-" * 95)
    print(f"[DIAG] OK={ok} NO-OP={noop} FAIL={fail}  (outputs in diag_out/)")

    # Deep-model load probe
    print()
    print("[DIAG] Model-load probe (what load_tool_model returns):")
    for tools in TOOL_REGISTRY.values():
        for t in tools:
            try:
                m = registry.load_tool_model(t)
                print(f"  {t['name']:28s} -> {type(m).__name__ if m is not None else None}: {str(m)[:80]}")
            except Exception as e:
                print(f"  {t['name']:28s} -> LOAD-ERROR: {e}")


if __name__ == "__main__":
    main()
