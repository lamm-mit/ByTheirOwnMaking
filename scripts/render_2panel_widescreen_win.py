"""
Renders the spacious 2-panel (`1x2`) Widescreen HD animations (`1920x1080`, `30 fps`, `20.0s`,
plus `1080x1920` 2-panel vertical companions), keeping `Dominance_6Arm_*` untouched:
  1. `Dominance_2Panel_Widescreen_Dark.mp4`  + `Poster_2Panel_Widescreen_Dark.png`  (1920x1080)
  2. `Dominance_2Panel_Widescreen_Light.mp4` + `Poster_2Panel_Widescreen_Light.png` (1920x1080)
  3. `Dominance_2Panel_Vertical_Dark.mp4`    + `Poster_2Panel_Vertical_Dark.png`    (1080x1920)
  4. `Dominance_2Panel_Vertical_Light.mp4`   + `Poster_2Panel_Vertical_Light.png`   (1080x1920)

Features ONLY the two centerpiece panels side-by-side in spacious 16:9 widescreen:
  - Left Card (~924x1032): `6-Arm Unseen 3D Crystal Error` (horizontal racing bars, sliding
    Best-Generation diamonds, Hooke 7.55 GPa line, and converged +/- SD whiskers)
  - Right Card (~924x1032): `Joint Neural + Symbolic Pareto Frontier` (spacious square-aspect
    2D Pareto plane with glowing trajectory ribbons into the `Pareto Optimum` corner).
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render_dominance_win_animations import (
    SANS_BOLD,
    SANS_REG,
    MONO_REG,
    _draw_marker,
    _extract_arm_curves,
    _interp,
    _load_font,
    get_theme,
)

# Larger, spacious widescreen typography for the 2-panel 1920x1080 layout
F_TITLE_W = _load_font(SANS_BOLD, 20)
F_SUB_W = _load_font(SANS_REG, 14)
F_ARM_B = _load_font(SANS_BOLD, 15)
F_ARM_R = _load_font(SANS_REG, 14)
F_ARM_SUB = _load_font(SANS_REG, 12)
F_LEG = _load_font(SANS_REG, 13)
F_LEG_B = _load_font(SANS_BOLD, 13)
F_TICK = _load_font(SANS_REG, 12)
F_NUM_B = _load_font(SANS_BOLD, 14)
F_NUM_R = _load_font(SANS_REG, 13)
F_PILL_W = _load_font(MONO_REG, 13)


def _draw_card_w(draw: ImageDraw.ImageDraw, th: dict[str, Any], x0: int, y0: int, x1: int, y1: int, title: str, subtitle: str):
    draw.rounded_rectangle([x0, y0, x1, y1], radius=16, fill=th["card_bg"], outline=th["card_border"], width=1)
    draw.text((x0 + 26, y0 + 18), title, font=F_TITLE_W, fill=th["txt_main"])
    draw.text((x0 + 26, y0 + 45), subtitle, font=F_SUB_W, fill=th["txt_dim"])


def draw_wide_error_race(
    draw: ImageDraw.ImageDraw,
    th: dict[str, Any],
    arms: list[dict[str, Any]],
    t_round: float,
    sd_alpha: float,
    x0: int, y0: int, x1: int, y1: int,
):
    _draw_card_w(
        draw, th, x0, y0, x1, y1,
        "6-Arm Unseen 3D Crystal Error",
        "150 held-out 108/128-atom supercells across 5 hidden defect regimes (GPa, lower is better)",
    )

    cur_rnd = int(round(t_round))
    pill_s = f"Gen {cur_rnd:02d}/10   Sims: {cur_rnd * 16:3d}"
    pw = int(draw.textlength(pill_s, font=F_PILL_W)) + 26
    draw.rounded_rectangle([x1 - pw - 22, y0 + 16, x1 - 22, y0 + 44], radius=8, fill=th["subbox_bg"], outline=th["subbox_border"], width=1)
    draw.text((x1 - pw // 2 - 22, y0 + 30), pill_s, font=F_PILL_W, fill=th["teal"], anchor="mm")

    # Legend strip strictly above bar tracks
    ly = y0 + 76
    draw.rounded_rectangle([x0 + 26, ly, x0 + 46, ly + 12], radius=3, fill=th["teal"] + (245,))
    draw.text((x0 + 54, ly - 2), "Converging 3D MAE (Gen 7-10 mean +/- SD at end)", font=F_LEG, fill=th["txt_dim"])
    dx_l = x0 + 392
    _draw_marker(draw, "diamond", dx_l, ly + 6, 6.2, th["diamond_fill"], th["diamond_edge"], width=2)
    draw.text((dx_l + 13, ly - 2), "Best generation", font=F_LEG, fill=th["txt_dim"])

    px0 = x0 + 242
    px1 = x1 - 122
    py0 = y0 + 114
    py1 = y1 - 54
    vmin, vmax = 3.2, 9.2

    def _mx(val: float) -> float:
        return px0 + ((val - vmin) / (vmax - vmin)) * (px1 - px0)

    for xt in (4, 5, 6, 7, 8, 9):
        gx = _mx(float(xt))
        draw.line([(gx, py0), (gx, py1)], fill=th["grid"], width=1)
        draw.text((gx, py1 + 14), f"{xt}", font=F_TICK, fill=th["txt_muted"], anchor="mm")
    draw.text(((px0 + px1) * 0.5, y1 - 16), "Unseen 150-Crystal Combined 3D MAE (GPa)", font=F_LEG, fill=th["txt_dim"], anchor="mm")

    hx = _mx(7.55)
    for sy in range(py0, py1, 10):
        draw.line([(hx, sy), (hx, min(py1, sy + 5))], fill=th["txt_muted"] + (200,), width=1)
    draw.text((hx - 6, py0 - 5), "Linear Hooke (7.55 GPa)", font=F_ARM_SUB, fill=th["txt_dim"], anchor="rb")

    n_rows = len(arms)
    row_h = (py1 - py0) / float(n_rows)

    for idx, arm in enumerate(arms):
        yc = py0 + (idx + 0.5) * row_h
        is_win = (arm["key"] == "full_multiagent_alchemi_rsi_s101")
        if is_win:
            draw.rounded_rectangle([x0 + 16, yc - row_h * 0.44, x1 - 16, yc + row_h * 0.44], radius=10, fill=th["win_band"])

        draw.text((px0 - 14, yc - 9), arm["name"], font=F_ARM_B if is_win else F_ARM_R, fill=th["teal"] if is_win else th["txt_main"], anchor="rm")
        draw.text((px0 - 14, yc + 11), arm["sub"], font=F_ARM_SUB, fill=th["txt_dim"], anchor="rm")

        cur_v = _interp(arm["win_m3d"], t_round)
        best_v = _interp(arm["best_m3d"], t_round)
        bx1 = _mx(cur_v)
        bh = min(34.0, row_h * 0.46)

        draw.rounded_rectangle([px0, yc - bh * 0.5, px1, yc + bh * 0.5], radius=6, fill=th["bar_track"])
        draw.rounded_rectangle(
            [px0, yc - bh * 0.5, max(px0 + 8, bx1), yc + bh * 0.5],
            radius=6,
            fill=arm["color"] + (250 if is_win else 222,),
            outline=(th["txt_main"] + (225,)) if is_win else None,
            width=2 if is_win else 0,
        )

        sd_v = arm["m3d_sd_final"] * sd_alpha
        if sd_alpha > 0.02:
            wx0, wx1 = _mx(cur_v - sd_v), _mx(cur_v + sd_v)
            wcol = th["txt_main"] + (int(240 * sd_alpha),)
            draw.line([(wx0, yc), (wx1, yc)], fill=wcol, width=2)
            draw.line([(wx0, yc - 6), (wx0, yc + 6)], fill=wcol, width=2)
            draw.line([(wx1, yc - 6), (wx1, yc + 6)], fill=wcol, width=2)

        dbx = _mx(best_v)
        _draw_marker(draw, "diamond", dbx, yc, 6.8, th["diamond_fill"], th["diamond_edge"], width=2)

        tx = _mx(cur_v + sd_v) + 10
        lbl_num = f"{cur_v:.2f} +/- {arm['m3d_sd_final']:.2f}" if sd_alpha > 0.65 else f"{cur_v:.2f} GPa"
        draw.text((tx, yc), lbl_num, font=F_NUM_B if is_win else F_NUM_R, fill=th["teal"] if is_win else th["txt_main"], anchor="lm")


def draw_wide_pareto(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    th: dict[str, Any],
    arms: list[dict[str, Any]],
    t_round: float,
    sd_alpha: float,
    x0: int, y0: int, x1: int, y1: int,
):
    _draw_card_w(
        draw, th, x0, y0, x1, y1,
        "Joint Neural + Symbolic Pareto Frontier",
        "Up = more accurate 3D neural intuition; Right = stronger AI-written Python physics law",
    )

    # Spacious 3-column x 2-row legend box strictly above plot area (`y0+68 .. y0+120`)
    lx0, ly0, lx1, ly1 = x0 + 24, y0 + 68, x1 - 24, y0 + 120
    draw.rounded_rectangle([lx0, ly0, lx1, ly1], radius=9, fill=th["subbox_bg"], outline=th["subbox_border"], width=1)
    col_w = (lx1 - lx0 - 20) // 3
    for idx, arm in enumerate(arms):
        cx_l = lx0 + 16 + (idx % 3) * col_w
        cy_l = ly0 + 15 + (idx // 3) * 22
        _draw_marker(draw, arm["shape"], cx_l, cy_l, 5.4, arm["color"] + (255,), th["diamond_edge"], width=1)
        short_nm = arm["name"].replace("Multi-Agent", "MA").replace(" + Orth. LoRA", " (Z_0)").replace(" MA", "")
        draw.text((cx_l + 12, cy_l), short_nm, font=F_LEG_B if idx == 5 else F_LEG, fill=th["teal"] if idx == 5 else th["txt_main"], anchor="lm")

    px0, py0, px1, py1 = x0 + 70, y0 + 148, x1 - 30, y1 - 54
    xmin, xmax = -0.03, 0.72
    ymin, ymax = 4.05, 9.45

    def _mxy(xv: float, yv: float) -> tuple[float, float]:
        xv_c = float(np.clip(xv, xmin, xmax))
        yv_c = float(np.clip(yv, ymin, ymax))
        xx = px0 + ((xv_c - xmin) / (xmax - xmin)) * (px1 - px0)
        yy = py0 + ((yv_c - ymin) / (ymax - ymin)) * (py1 - py0)
        return xx, yy

    for xt in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        gx, _ = _mxy(xt, ymax)
        draw.line([(gx, py0), (gx, py1)], fill=th["grid"], width=1)
        draw.text((gx, py1 + 14), f"{xt:.1f}", font=F_TICK, fill=th["txt_muted"], anchor="mm")
    for yt in (4.5, 5.0, 6.0, 7.0, 8.0, 9.0):
        _, gy = _mxy(xmin, yt)
        draw.line([(px0, gy), (px1, gy)], fill=th["grid"], width=1)
        draw.text((px0 - 10, gy), f"{yt:.1f}" if yt == 4.5 else f"{yt:.0f}", font=F_TICK, fill=th["txt_muted"], anchor="rm")

    draw.text(((px0 + px1) * 0.5, y1 - 16), "Autonomous Un-Hinted Python Constitutive Law R^2", font=F_LEG, fill=th["txt_dim"], anchor="mm")
    draw.text((x0 + 24, py0 - 8), "3D MAE (GPa)", font=F_ARM_SUB, fill=th["txt_muted"], anchor="lb")

    # Shaded Pareto-optimal top-right corner
    bx0, by0 = _mxy(0.51, 4.05)
    bx1_p, by1_p = _mxy(0.72, 4.78)
    draw.rounded_rectangle([bx0, by0, bx1_p, by1_p], radius=10, fill=th["pareto_fill"], outline=th["pareto_edge"], width=2)
    draw.text((bx1_p - 12, by0 + 10), "Pareto Optimum", font=F_LEG_B, fill=th["teal"], anchor="rt")

    glow = Image.new("RGBA", canvas.size, (0, 0, 0, 0)) if th["use_glow"] else None
    gdraw = ImageDraw.Draw(glow) if glow is not None else None

    n_seg = max(2, int(t_round * 9) + 1)
    ts = np.linspace(0.0, t_round, n_seg)
    heads = []
    for idx, arm in enumerate(arms):
        pts = [_mxy(_interp(arm["win_law"], tv), _interp(arm["win_m3d"], tv)) for tv in ts]
        is_win = (arm["key"] == "full_multiagent_alchemi_rsi_s101")
        if len(pts) >= 2:
            for k in range(len(pts) - 1):
                al = int((80 + 175 * (k / max(1, len(pts) - 1))) if is_win else (55 + 135 * (k / max(1, len(pts) - 1))))
                draw.line([pts[k], pts[k + 1]], fill=arm["color"] + (al,), width=5 if is_win else 3)
                if gdraw is not None and is_win:
                    gdraw.line([pts[k], pts[k + 1]], fill=arm["color"] + (95,), width=10)
        hx, hy = pts[-1]
        heads.append((idx, arm, hx, hy, is_win))
        if gdraw is not None and is_win:
            gdraw.ellipse([hx - 20, hy - 20, hx + 20, hy + 20], fill=arm["color"] + (145,))

    if glow is not None:
        canvas.alpha_composite(glow.filter(ImageFilter.GaussianBlur(radius=7)))
        draw = ImageDraw.Draw(canvas, "RGBA")

    # Non-overlapping endpoint callout offsets in the final phase (`sd_alpha > 0.55`)
    final_callouts = {
        "multiagent_no_alchemi_selfplay_s101": ("MA w/o ALCHEMI (8.14 GPa)", 2, 22, "left"),
        "single_agent_alchemi_s101": ("Single-Agent Z_0 (5.81 GPa, R^2=0.03)", 16, 0, "left"),
        "frozen_multiagent_alchemi_s101": ("Frozen MA (7.50 GPa, no weight update)", -14, -22, "right"),
        "unconstrained_lora_multiagent_alchemi_s101": ("Unconstrained LoRA (6.24 GPa, forgetting)", -14, 24, "right"),
        "isolated_4adapters_multiagent_alchemi_s101": ("Isolated 4-Adapter (4.94 GPa, R^2=0.43)", -18, -18, "right"),
    }

    for idx, arm, hx, hy, is_win in heads:
        if sd_alpha > 0.05:
            x0_e, _ = _mxy(_interp(arm["win_law"], t_round) - arm["law_sd_final"] * sd_alpha, _interp(arm["win_m3d"], t_round))
            x1_e, _ = _mxy(_interp(arm["win_law"], t_round) + arm["law_sd_final"] * sd_alpha, _interp(arm["win_m3d"], t_round))
            _, y0_e = _mxy(_interp(arm["win_law"], t_round), _interp(arm["win_m3d"], t_round) - arm["m3d_sd_final"] * sd_alpha)
            _, y1_e = _mxy(_interp(arm["win_law"], t_round), _interp(arm["win_m3d"], t_round) + arm["m3d_sd_final"] * sd_alpha)
            ecol = arm["color"] + (int(225 * sd_alpha),)
            draw.line([(x0_e, hy), (x1_e, hy)], fill=ecol, width=2)
            draw.line([(hx, y0_e), (hx, y1_e)], fill=ecol, width=2)

        outline_c = (255, 255, 255, 245) if th["mode"] == "dark" else (23, 33, 30, 240)
        _draw_marker(draw, arm["shape"], hx, hy, 10.0 if is_win else 7.4, arm["color"] + (255,), outline_c, width=2)

        if is_win and t_round >= 2.5:
            lbl_w = f"Shared Orth. LoRA: {_interp(arm['win_m3d'], t_round):.2f} GPa, Law R^2={_interp(arm['win_law'], t_round):.2f}"
            tw = int(draw.textlength(lbl_w, font=F_LEG_B)) + 20
            bx_r = max(px0 + tw + 8, hx - 18)
            draw.rounded_rectangle([bx_r - tw, hy - 15, bx_r, hy + 15], radius=7, fill=th["subbox_bg"], outline=th["teal"] + (230,), width=2)
            draw.text((bx_r - tw // 2, hy), lbl_w, font=F_LEG_B, fill=th["teal"], anchor="mm")
        elif (not is_win) and sd_alpha > 0.55 and arm["key"] in final_callouts:
            ctxt, dx_o, dy_o, side = final_callouts[arm["key"]]
            al_c = int(245 * ((sd_alpha - 0.55) / 0.45))
            tw_c = int(draw.textlength(ctxt, font=F_ARM_SUB)) + 14
            cy_box = hy + dy_o
            cx_l = (hx + dx_o) if side == "left" else (hx + dx_o - tw_c)
            bg_p = th["subbox_bg"][:3] + (int(228 * ((sd_alpha - 0.55) / 0.45)),)
            bd_p = th["subbox_border"][:3] + (int(195 * ((sd_alpha - 0.55) / 0.45)),)
            draw.rounded_rectangle([cx_l, cy_box - 11, cx_l + tw_c, cy_box + 11], radius=5, fill=bg_p, outline=bd_p, width=1)
            draw.text((cx_l + tw_c // 2, cy_box), ctxt, font=F_ARM_SUB, fill=th["txt_dim"] + (al_c,), anchor="mm")


def render_2panel_variant(task: tuple[str, str, str, str]) -> str:
    results_json, out_dir, layout_tag, theme_mode = task
    data = json.load(open(results_json, "r", encoding="utf-8"))
    th = get_theme(theme_mode)
    arms = _extract_arm_curves(data, th)

    if layout_tag == "Widescreen":
        W, H = 1920, 1080
        pad, gap = 24, 24
        cw = (W - 2 * pad - gap) // 2
        box1 = (pad, pad, pad + cw, H - pad)
        box2 = (pad + cw + gap, pad, W - pad, H - pad)
    else:
        W, H = 1080, 1920
        pad, gap = 24, 24
        ch = (H - 2 * pad - gap) // 2
        box1 = (pad, pad, W - pad, pad + ch)
        box2 = (pad, pad + ch + gap, W - pad, H - pad)

    FPS = 30
    N_FRAMES = 600

    bg_arr = np.zeros((H, W, 4), dtype=np.uint8)
    ys_lin = np.linspace(0.0, 1.0, H)[:, None]
    for c in range(3):
        bg_arr[:, :, c] = (th["bg_top"][c] * (1.0 - ys_lin) + th["bg_bot"][c] * ys_lin).astype(np.uint8)
    bg_arr[:, :, 3] = 255
    bg_template = Image.fromarray(bg_arr)

    tag = f"{layout_tag}_{theme_mode.capitalize()}"
    mp4_path = os.path.join(out_dir, f"Dominance_2Panel_{tag}.mp4")
    poster_path = os.path.join(out_dir, f"Poster_2Panel_{tag}.png")

    ff_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        mp4_path,
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    for f_idx in range(N_FRAMES):
        if f_idx < 45:
            t_round, sd_alpha = 0.0, 0.0
        elif f_idx < 480:
            u = (f_idx - 45) / 435.0
            u_s = 0.85 * u + 0.15 * (0.5 - 0.5 * math.cos(math.pi * u))
            t_round = min(10.0, u_s * 10.0)
            sd_alpha = float(np.clip((t_round - 7.5) / 2.5, 0.0, 1.0))
        else:
            t_round, sd_alpha = 10.0, 1.0

        frame = bg_template.copy()
        draw = ImageDraw.Draw(frame, "RGBA")
        draw_wide_error_race(draw, th, arms, t_round, sd_alpha, *box1)
        draw_wide_pareto(frame, draw, th, arms, t_round, sd_alpha, *box2)

        rgb = frame.convert("RGB")
        proc.stdin.write(rgb.tobytes())
        if f_idx == 540:
            rgb.save(poster_path)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed on {tag} with {rc}")
    return mp4_path


def main():
    results_json = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    tasks = [
        (results_json, out_dir, "Widescreen", "dark"),
        (results_json, out_dir, "Widescreen", "light"),
        (results_json, out_dir, "Vertical", "dark"),
        (results_json, out_dir, "Vertical", "light"),
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(render_2panel_variant, tasks))
    for o in outs:
        print("RENDERED:", o)


if __name__ == "__main__":
    main()
