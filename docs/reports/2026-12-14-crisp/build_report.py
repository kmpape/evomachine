"""Read-only experiment analysis; write figures, CSVs and a standalone HTML report.

Run from the repository root with .venv/bin/python docs/reports/2026-12-14-crisp/build_report.py.
Does not import evomachine, connect to hardware, or modify experiment data.
"""
from __future__ import annotations

import base64
import csv
import gc
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

os.environ.setdefault("MPLCONFIGDIR", "/tmp/evomachine-report-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import markdown
import numpy as np
import tifffile

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
FIG = OUT / "figures"
DATA = OUT / "data"
FIG.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

@dataclass(frozen=True)
class Trial:
    number: int
    folder: str
    stem: str

TRIALS = [
    Trial(1, "2026-12-14_Scott_spongeRNA_exp1", "15-04-06-078775"),
    Trial(2, "try2", "15-27-32-404085"),
    Trial(3, "try3", "15-52-04-296710"),
    Trial(4, "try4", "17-03-12-185416"),
    Trial(5, "try5", "17-11-03-362301"),
]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.facecolor": "white"})
frames, navigation, calibrations, evidence, summaries, image_sources = [], [], [], [], [], []
raw_logs = {}

def stamp(line):
    return datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()

def write_csv(name, rows):
    if not rows:
        return
    with (DATA / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

for trial in TRIALS:
    paths = sorted((ROOT / "logs").glob(f"evom_2026-12-14_{trial.stem}+0000.log*"),
                   key=lambda p: int(p.suffix[1:]) if p.suffix[1:].isdigit() else 0, reverse=True)
    entries = []
    for p in paths:
        blob = p.read_bytes()
        evidence.append({"path": str(p.relative_to(ROOT)), "bytes": len(blob),
                         "sha256": hashlib.sha256(blob).hexdigest()})
        entries.extend((line, str(p.relative_to(ROOT)), i + 1)
                       for i, line in enumerate(blob.decode().splitlines()))
    raw_logs[trial.number] = entries
    own_frames = []
    for p in sorted((ROOT / "images/YX" / trial.folder).glob("*.tiff")):
        with tifffile.TiffFile(p) as t:
            m = json.loads(t.pages[0].description)["FrameMetaData"]
            shape = t.pages[0].shape
        row = {"trial": trial.number, "file": str(p.relative_to(ROOT)),
               "frame_id": m["frame_id"], "pass": m["callback_id"] + 1,
               "fov": m["fov_id"], "channel": next(iter(m["leds"])),
               "execution_time": m["execution_time"], "x_um": m["coordinate"]["X"],
               "y_um": m["coordinate"]["Y"], "z_um": m["coordinate"]["Z"],
               "exposure_ms": m["exposure"], "brightness_percent": next(iter(m["leds"].values()))["brightness"],
               "height_px": shape[0], "width_px": shape[1]}
        own_frames.append(row)
    frames.extend(own_frames)
    own_nav = []
    for line, path, number in entries:
        if "Navigator position: " in line:
            r = json.loads(line.split("Navigator position: ", 1)[1])
            own_nav.append({"trial": trial.number, "timestamp": r["timestamp"],
                "utc": datetime.fromtimestamp(r["timestamp"], timezone.utc).isoformat(),
                "fov": r["fov_id"], "reason": r["reason"], "status": r["autofocus_status"],
                "locked": r["is_locked"], "x_um": r["coordinate"]["X"],
                "y_um": r["coordinate"]["Y"], "z_um": r["coordinate"]["Z"],
                "log": path, "line": number})
    own_nav.sort(key=lambda r: r["timestamp"])
    navigation.extend(own_nav)
    lines = [e[0] for e in entries]
    starts = [i for i, line in enumerate(lines) if "run_calibration: calibrating" in line]
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        window = lines[start:end]
        def result_after(token):
            j = next((j for j, line in enumerate(window) if token in line), None)
            if j is None or j + 1 >= len(window):
                return None
            match = re.search(r"Received: b'(?:\:A )?(-?\d+(?:\.\d+)?)", window[j + 1])
            return float(match[1]) if match else None
        gi = next(j for j, line in enumerate(window) if "2LK F=67" in line)
        ui = next(j for j in range(gi + 1, len(window)) if "Sending data: b'2UL\\r'" in window[j])
        ei = next((j for j in range(ui + 1, len(window)) if "2LK Y?" in window[j]), None)
        # A GUI refresh provides final Ready error only if it occurs before Lock.
        li = next((j for j in range(ui + 1, len(window)) if "2LK F=83" in window[j]), len(window))
        ready_error = None
        if ei is not None and ei < li:
            match = re.search(r"Received: b':A (-?\d+)", window[ei + 1])
            ready_error = int(match[1]) if match else None
        calibrations.append({"trial": trial.number, "calibration": k + 1,
            "start_utc": window[0][:19], "snr": result_after("2EXTRA Y?"),
            "dither_error": result_after("2LK Y?"), "set_gain_utc": window[gi][:19],
            "unlock_utc": window[ui][:19], "gain_to_unlock_s": stamp(window[ui]) - stamp(window[gi]),
            "ready_error_before_lock": ready_error})
    start_strategy = next(line[:19] for line in lines if "Strategy started:" in line)
    stop = next(line[:19] for line in lines if "Strategy stop requested by user" in line)
    outcomes = [r for r in own_nav if r["reason"] == "focus_outcome"]
    summaries.append({"trial": trial.number, "images": len(own_frames),
        "fovs_imaged": len({r["fov"] for r in own_frames}),
        "pass_sizes": dict(sorted(Counter(r["pass"] for r in own_frames).items())),
        "first_image": min(r["execution_time"] for r in own_frames),
        "last_image": max(r["execution_time"] for r in own_frames),
        "strategy_start": start_strategy, "stop_request": stop,
        "calibrations": len(starts), "outcomes": len(outcomes),
        "outcome_states": dict(Counter(r["status"] for r in outcomes)),
        "timeouts": sum("focus_wait_timeout" in line for line in lines),
        "errors_before_stop": sum(" - ERROR - " in line and line[:19] < stop for line in lines)})

waits = []
active = None
pass_id = 0
for r in [r for r in navigation if r["trial"] == 5]:
    if r["reason"] == "move_complete":
        if r["fov"] == 0:
            pass_id += 1
        active = {"pass": pass_id, "fov": r["fov"], "arrival_utc": r["utc"],
                  "arrival_status": r["status"], "arrival_timestamp": r["timestamp"], "first_k": None}
    elif r["reason"] == "focus_wait" and active and active["first_k"] is None:
        active["first_k"] = r["timestamp"]
    elif r["reason"] == "focus_outcome" and active:
        waits.append({"pass": active["pass"], "fov": r["fov"], "arrival_utc": active["arrival_utc"],
            "arrival_status": active["arrival_status"], "outcome_status": r["status"],
            "arrival_to_outcome_s": r["timestamp"] - active["arrival_timestamp"],
            "observed_k_to_f_s": 0 if active["first_k"] is None else r["timestamp"] - active["first_k"]})
        active = None

write_csv("frames.csv", frames)
write_csv("navigation.csv", navigation)
write_csv("calibrations.csv", calibrations)
write_csv("try5_settling.csv", waits)
stats = {"trials": summaries, "calibrations": calibrations,
    "try5_waits": {"arrivals": len(waits), "required_k_polling": sum(w["observed_k_to_f_s"] > 0 for w in waits),
                   "max_k_to_f_s": max(w["observed_k_to_f_s"] for w in waits),
                   "rounded_k_to_f_counts": dict(Counter(round(w["observed_k_to_f_s"], 1) for w in waits))}}
(DATA / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
(DATA / "log_manifest.json").write_text(json.dumps(evidence, indent=2) + "\n")
diff = subprocess.check_output(["git", "diff", "--", "evomachine/bindings/asitiger/autofocus.py"], cwd=ROOT, text=True)
(DATA / "autofocus_changes.patch").write_text(diff)
(DATA / "code_version.json").write_text(json.dumps({
    "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in [
        "evomachine/navigation.py", "evomachine/bindings/asitiger/autofocus.py",
        "evomachine/gui/request_map.py", "evomachine/automaton.py"]},
}, indent=2) + "\n")

def save(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=170, bbox_inches="tight")
    fig.savefig(FIG / (name + ".svg"), bbox_inches="tight")
    plt.close(fig)
    gc.collect()

def show_frame(ax, row, title):
    a = tifffile.imread(ROOT / row["file"])
    low, high = np.percentile(a, [1, 99.7])
    # Bounded overview resolution keeps figures lightweight; raw TIFFs remain untouched.
    ax.imshow(a[::4, ::4].copy(), cmap="gray", vmin=low, vmax=high, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    image_sources.append({"figure_title": title, "file": row["file"], "display_p1": float(low), "display_p99_7": float(high)})

fig, axes = plt.subplots(2, 5, figsize=(15, 6.6), layout="constrained")
for trial in range(1, 6):
    for j, channel in enumerate(["LED_450_NM", "LED_565_NM"]):
        r = next(r for r in frames if r["trial"] == trial and r["fov"] == 0 and r["pass"] == 1 and r["channel"] == channel)
        show_frame(axes[j, trial - 1], r, f"Try{trial} | {channel[4:]} | Z={r['z_um']:.2f} µm")
fig.suptitle("First FoV: saved images across all five trials\nIndependent display contrast; whole frames; no intensity or resolution comparison implied", fontsize=13)
save(fig, "01_trial_images")

f5 = [r for r in frames if r["trial"] == 5]
z = np.array([[np.mean([r["z_um"] for r in f5 if r["pass"] == p and r["fov"] == f]) for f in range(22)] for p in range(1, 6)])
fig, axes = plt.subplots(3, 1, figsize=(10, 10), layout="constrained")
colors = plt.cm.viridis(np.linspace(.1, .9, 5))
for p in range(5):
    axes[0].plot(range(22), z[p], "o-", ms=3, label=f"Pass {p+1}", color=colors[p])
    axes[1].plot(range(22), z[p] - z[0], "o-", ms=3, color=colors[p])
axes[0].set(ylabel="Recorded exposure Z (µm)", title="Try5: repeatable height tracking across 22 FoVs")
axes[0].legend(ncol=5, fontsize=9)
axes[1].axhline(0, color="gray", lw=.7)
axes[1].set(ylabel="ΔZ from pass 1 (µm)", xlabel="FoV ID", title="Same FoV, mean of both channels; coordinate changes are not image-focus error")
events = [r for r in navigation if r["trial"] == 5]
t0 = min(r["timestamp"] for r in events)
for state, color, label in [("K", "#e58b25", "K: correcting"), ("F", "#147d64", "F: in tolerance")]:
    es = [r for r in events if r["status"] == state]
    axes[2].scatter([(r["timestamp"]-t0)/60 for r in es], [r["fov"] for r in es], s=12, c=color, label=label, alpha=.8)
axes[2].set(xlabel="Minutes after first strategy navigation record", ylabel="FoV ID", title="Observed states at navigation events (not continuous monitoring)")
axes[2].legend(fontsize=9)
save(fig, "02_try5_tracking")

heat = np.array([[next(w["observed_k_to_f_s"] for w in waits if w["pass"] == p and w["fov"] == f) for f in range(22)] for p in range(1,6)])
fig, ax = plt.subplots(figsize=(14, 3.6), layout="constrained")
im = ax.imshow(heat, cmap="YlOrBr", vmin=0, vmax=max(4.2, heat.max()), aspect="auto")
for p in range(5):
    for f in range(22):
        ax.text(f, p, "0" if heat[p,f] == 0 else f"{heat[p,f]:.1f}", ha="center", va="center", fontsize=8, color="white" if heat[p,f]>3 else "black")
ax.set(xticks=range(22), yticks=range(5), yticklabels=[f"Pass {p}" for p in range(1,6)], xlabel="FoV ID",
       title="Try5: observed wait from first K poll to F (seconds)\n0 = no K wait; 2 s polling means actual convergence can occur between polls")
fig.colorbar(im, ax=ax, label="Observed K → F wait (s)")
save(fig, "03_try5_settling")

fig, axes = plt.subplots(4, 6, figsize=(15, 11), layout="constrained")
for f, ax in enumerate(axes.flat):
    if f >= 22:
        ax.axis("off")
        continue
    r = next(r for r in f5 if r["fov"] == f and r["pass"] == 5 and r["channel"] == "LED_450_NM")
    show_frame(ax, r, f"FoV {f} | Z={r['z_um']:.2f} µm")
fig.suptitle("Try5: every FoV in the final complete pass, 450 nm excitation\nIndependent contrast; overview contact sheet, not a sharpness measurement", fontsize=13)
save(fig, "04_try5_final_pass")

fig, axes = plt.subplots(2, 5, figsize=(15, 6.6), layout="constrained")
for col, f in enumerate([0,5,10,15,21]):
    for row, p in enumerate([1,5]):
        r = next(r for r in f5 if r["fov"] == f and r["pass"] == p and r["channel"] == "LED_450_NM")
        show_frame(axes[row,col], r, f"FoV {f}, pass {p} | Z={r['z_um']:.2f} µm")
fig.suptitle("Try5: first versus final pass at representative FoVs\nWhole frames with independent contrast; scene and focus appear consistent", fontsize=13)
save(fig, "05_try5_first_last")

fig, ax = plt.subplots(figsize=(13, 5))
ax.set(xlim=(0,13), ylim=(0,5));ax.axis("off")
def box(x,y,w,text,color):
    ax.add_patch(FancyBboxPatch((x,y),w,.95,boxstyle="round,pad=0.08",facecolor=color,edgecolor="#8393a5"))
    ax.text(x+w/2,y+.475,text,ha="center",va="center",fontsize=10)
def arrow(x,y,xx,yy):
    ax.annotate("",xy=(xx,yy),xytext=(x,y),arrowprops={"arrowstyle":"->","color":"#40566c","lw":1.5})
box(.1,3.7,3,"Manual Calibrate → Lock\nHardware may be working", "#e9f0f7")
box(4.6,3.7,3.5,"Initialise FoVs\nNavigator cache cleared", "#e9f0f7")
arrow(3.2,4.17,4.5,4.17)
box(.1,1.8,3.8,"Managed Go to FoV\nNo startup-preservation path", "#fff0d9")
box(4.6,1.8,3.5,"Requested config ≠ cached config\nUnlock + FULL calibration", "#ffe3d9")
box(9,1.8,3.6,"Try2: active F replaced\nTry1: I at startup → same arrival logic", "#ffe3d9")
arrow(6.3,3.6,2,2.85);arrow(4,2.27,4.5,2.27);arrow(8.2,2.27,8.9,2.27)
box(.1,.1,3.8,"Start strategy with active lock\nprepare_run() adopts it", "#ddf2e8")
box(4.6,.1,3.5,"Skip first-arrival setup\nRetain settings on ordinary moves", "#ddf2e8")
box(9,.1,3.6,"Tries 3, 4, 5\nWait through K → F; acquire", "#ddf2e8")
arrow(6.3,3.6,2,1.14);arrow(4,.57,4.5,.57);arrow(8.2,.57,8.9,.57)
ax.set_title("Why managed Go to FoV can recalibrate while strategy startup preserves a lock",fontsize=14,pad=18)
save(fig, "06_navigation_paths")
write_csv("figure_image_sources.csv", image_sources)

if (OUT / "report.md").exists():
    body = markdown.markdown((OUT / "report.md").read_text(), extensions=["tables", "fenced_code", "toc"])
    def embed(match):
        rel = match[1]
        p = OUT / rel
        if p.suffix == ".png" and p.exists():
            return 'src="data:image/png;base64,' + base64.b64encode(p.read_bytes()).decode() + '"'
        return match[0]
    body = re.sub(r'src="([^"]+)"', embed, body)
    css = """body{max-width:1100px;margin:40px auto;padding:0 25px;font:16px/1.6 system-ui,sans-serif;color:#203246}h1,h2,h3{line-height:1.25;color:#122e49}h1{font-size:2.3em}h2{margin-top:2em;border-bottom:2px solid #dde6ef;padding-bottom:.3em}table{border-collapse:collapse;width:100%;font-size:.88em;margin:20px 0}td,th{padding:9px 11px;border:1px solid #cfdae5;text-align:left;vertical-align:top}th{background:#eaf1f7}tr:nth-child(even){background:#f7f9fb}img{max-width:100%;height:auto}pre{padding:16px;background:#edf2f7;overflow:auto;font-size:.85em}code{font-size:.9em}a{color:#126ba0}blockquote{border-left:4px solid #238678;padding:8px 18px;background:#eff8f4;margin-left:0}.toc{background:#f3f6fa;padding:15px 25px} @media print{body{max-width:none;margin:0;font-size:10pt}h2,h3{break-after:avoid}img,table{break-inside:avoid}a{color:inherit}pre{white-space:pre-wrap}.toc{display:none}}"""
    (OUT / "report.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>CRISP investigation — 14 December 2026</title><style>{css}</style></head><body>{body}</body></html>')
print(json.dumps(stats, indent=2))
