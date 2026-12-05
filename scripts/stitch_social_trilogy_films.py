#!/usr/bin/env python3
"""
Stitches the 3-Part Social Media Trilogy Master Film (`~151.2 s` = `2m 31s` @ `30 fps`):
  1. Act I   (`16.5 s`): Circular `108`-Layer LoRA Phylogenetic Tree Growth (`W_0 -> N` buds)
  2. Act II  (`78.0 s`): Unified Epistemic Mandala (Spectral Arena + Trait Rings + Docking + Halo)
  3. Act III (`58.0 s`): Clean Publication-Grade Complex-Network Evolution & Epistemic Bridges

Uses exact `0.65 s` smooth `ffmpeg xfade` dissolves on matched `#FFFFFF` (Pure White) and
`#000000` (Completely Black) backgrounds across `1x1` Square, `16x9` Widescreen, and `9x16` Vertical
(`1080p` & `4K UHD`, `Labeled` & Wordless `Clean`, `N = 128` & `N = 256`).
"""
from __future__ import annotations

import argparse
import os
import subprocess

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def probe_duration(mp4_path: str) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            mp4_path,
        ],
        text=True,
    ).strip()
    return float(out)


def stitch_trilogy(
    out_dir: str,
    n_ag: int,
    theme: str,
    clean: bool,
    res: str,
    aspect: str,
    fade_s: float = 0.65,
) -> str | None:
    ag_p4 = "_256" if n_ag == 256 else ""
    tm_tag = "_White" if theme == "white" else ("_Black" if theme == "black" else "")
    cl_tag = "_Clean" if clean else ""
    res_tag = "_4K" if res == "4k" else ""

    p1 = os.path.join(out_dir, f"Part4_Growing_LoRA_Phylogeny{ag_p4}{tm_tag}{cl_tag}{res_tag}_{aspect}.mp4")
    p2 = os.path.join(out_dir, f"Swarm_Unified_Mandala_{n_ag}{tm_tag}{cl_tag}{res_tag}_{aspect}.mp4")
    p3 = os.path.join(out_dir, f"Grand_Master_Swarm_{n_ag}{tm_tag}{cl_tag}{res_tag}_{aspect}.mp4")

    for path_in in (p1, p2, p3):
        if not os.path.exists(path_in):
            print(f"[SKIP] Missing input: {path_in}", flush=True)
            return None

    d1 = probe_duration(p1)
    d2 = probe_duration(p2)
    off1 = max(0.1, d1 - fade_s)
    off2 = max(0.2, d1 + d2 - 2.0 * fade_s)

    out_mp4 = os.path.join(out_dir, f"Swarm_Social_Trilogy_{n_ag}{tm_tag}{cl_tag}{res_tag}_{aspect}.mp4")
    filt = (
        f"[0:v][1:v]xfade=transition=fade:duration={fade_s:.2f}:offset={off1:.3f}[v01];"
        f"[v01][2:v]xfade=transition=fade:duration={fade_s:.2f}:offset={off2:.3f}[vout]"
    )
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", p1, "-i", p2, "-i", p3,
        "-filter_complex", filt,
        "-map", "[vout]",
        "-r", "30",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-movflags", "+faststart",
        out_mp4,
    ]
    subprocess.run(cmd, check=True)
    print(f"=== STITCHED SOCIAL TRILOGY -> {out_mp4} ===", flush=True)
    return out_mp4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(ROOT_DIR, "figures/social_media"))
    ap.add_argument("--n-agents", choices=["128", "256", "both"], default="both")
    ap.add_argument("--theme", choices=["white", "black", "dark", "both_wb"], default="both_wb")
    ap.add_argument("--aspect", choices=["1x1", "16x9", "9x16", "all"], default="1x1")
    ap.add_argument("--res", choices=["1080p", "4k", "both"], default="both")
    ap.add_argument("--mode", choices=["labeled", "clean", "both"], default="both")
    args = ap.parse_args()

    n_list = [128, 256] if args.n_agents == "both" else [int(args.n_agents)]
    themes = ["white", "black"] if args.theme == "both_wb" else [args.theme]
    aspects = ["1x1", "16x9", "9x16"] if args.aspect == "all" else [args.aspect]
    res_list = ["1080p", "4k"] if args.res == "both" else [args.res]
    clean_list = [False, True] if args.mode == "both" else ([True] if args.mode == "clean" else [False])

    for res_v in res_list:
        for asp in aspects:
            for n_ag in n_list:
                for tm in themes:
                    for cl in clean_list:
                        stitch_trilogy(args.out_dir, n_ag, tm, cl, res_v, asp)


if __name__ == "__main__":
    main()
