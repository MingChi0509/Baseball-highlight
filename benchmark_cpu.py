"""CPU benchmark: runs the full model on a real video with the GPU disabled and no embeddings cache.

    python benchmark_cpu.py --video demo/sample_game.mp4 [--seconds 600] [--output benchmark_cpu.json]

Reports: video duration, model load time, inference time, real-time factor, CPU model / cores,
torch threads, peak RSS of this process (resource.getrusage), and a LINEAR extrapolation to a
10-minute video and to a 3.6 h game (clearly marked as estimates). Run it on the target machine
(e.g. Andrew's GCP VM) to get its own numbers.
"""
import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""          # hide any NVIDIA GPU
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent))


def cpu_info():
    info = {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version(),
            "logical_cpus": os.cpu_count()}
    try:
        if platform.system() == "Darwin":
            info["cpu_model"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
            info["ram_gb"] = round(int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30, 1)
        else:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip(); break
            for line in open("/proc/meminfo"):
                if line.startswith("MemTotal"):
                    info["ram_gb"] = round(int(line.split()[1]) / 2**20, 1); break
    except Exception:
        pass
    return info


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if platform.system() == "Darwin" else r / 2**10  # bytes on macOS, KiB on Linux


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--output", default="benchmark_cpu.json")
    args = ap.parse_args()

    import torch
    from hl_infer import get_models, predict_video

    t = time.time(); models = get_models("cpu"); load_s = time.time() - t
    assert models.dev.type == "cpu"
    rss_after_load = peak_rss_mb()
    t = time.time()
    out = predict_video(args.video, seconds=args.seconds, device="cpu", mode="andrew", cache_dir=None)
    inf_s = time.time() - t
    dur = out["analysed_s"]
    rtf = inf_s / dur
    res = {
        "measured": {
            "video": os.path.basename(args.video), "video_duration_s": round(dur, 2), "n_seconds_scored": out["n_seconds"],
            "n_windows": out["n_windows"], "n_events": len(out["events"]),
            "model_load_s": round(load_s, 2), "inference_s": round(inf_s, 2), "total_s": round(load_s + inf_s, 2),
            "real_time_factor": round(rtf, 4), "x_faster_than_real_time": round(1 / rtf, 2),
            "per_window_ms": round(1000 * inf_s / max(1, out["n_windows"]), 1),
            "peak_rss_mb_after_load": round(rss_after_load, 0), "peak_rss_mb_total": round(peak_rss_mb(), 0),
            "device": out["device"], "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(), **cpu_info(),
        },
        "estimated_linear_extrapolation_same_machine": {
            "inference_s_for_10_min_video": round(rtf * 600, 1),
            "inference_s_for_3.6_h_game": round(rtf * 3.6 * 3600, 1),
            "note": "estimate = measured real-time factor x duration; excludes the one-off model load; "
                    "audio of the whole range is held in RAM (16 kHz float32 = 3.8 MB/min), so RAM grows "
                    "with duration (~0.8 GB extra for 3.6 h).",
        },
    }
    json.dump(res, open(args.output, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
