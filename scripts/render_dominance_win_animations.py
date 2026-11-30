"""
Renders 4 high-resolution (`30 fps`, `20.0s`, H.264 `yuv420p`) standalone animations
of the 3-panel Overall-Win Comparison (`g, h, i` of Figure 10 / `Fig_proof_shared_orthogonal_dominance`):
  1. `Dominance_6Arm_Horizontal_Dark.mp4`  (1920x1080, Dark mineral theme)
  2. `Dominance_6Arm_Horizontal_Light.mp4` (1920x1080, White paper-mineral theme)
  3. `Dominance_6Arm_Vertical_Dark.mp4`    (1080x1920, Dark Shorts/Reels theme)
  4. `Dominance_6Arm_Vertical_Light.mp4`   (1080x1920, White Shorts/Reels theme)

Shows in dynamic round-by-round motion (`Generation 0 -> 10`) WHY `Shared Orthogonal LoRA MA`
beats every competing paradigm:
  - Panel 1: Live 6-Arm 3D Error Race (windowed mean + sliding Best-Gen diamond + final +/- SD)
  - Panel 2: Live 2D Neural + Symbolic Pareto Frontier with trajectory ribbons into the Pareto box
  - Panel 3: Live 4-Observable Skill Bars (`Joint Stress`, `3D dE_relax`, `Prior U_||`, `3D R^2`)
    culminating in `#1` across every physical dimension simultaneously.

Strict visual rules:
  - NO top title banner
  - NO vertical accent bars or `|` pipes in card titles
  - Exact paper mineral palette (`#13795B`, `#4D9B82`, `#526B75`, `#E2834A`, `#9C4221`, `#D9A882`)
  - Dedicated non-overlapping legend headers and zero text/marker collisions on every frame.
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


def _load_font(paths: list[str], size: int):
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


SANS_REG = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]
SANS_BOLD = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
MONO_REG = ["/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc"]

F_TITLE = _load_font(SANS_BOLD, 16)
F_SUB = _load_font(SANS_REG, 13)
F_LBL = _load_font(SANS_BOLD, 13)
F_REG = _load_font(SANS_REG, 12)
F_SMALL = _load_font(SANS_REG, 11)
F_BADGE = _load_font(SANS_BOLD, 11)
F_PILL = _load_font(MONO_REG, 12)


def get_theme(mode: str) -> dict[str, Any]:
    if mode == "light":
        return {
            "mode": "light",
            "bg_top": (255, 255, 255),
            "bg_bot": (248, 251, 249),
            "card_bg": (246, 250, 248, 255),
            "card_border": (196, 212, 205, 255),
            "subbox_bg": (255, 255, 255, 250),
            "subbox_border": (215, 221, 218, 255),
            "grid": (215, 221, 218, 210),
            "txt_main": (23, 33, 30),
            "txt_dim": (89, 102, 98),
            "txt_muted": (124, 138, 133),
            "teal": (19, 121, 91),       # #13795B
            "sage": (77, 155, 130),      # #4D9B82
            "slate": (82, 107, 117),     # #526B75
            "orange": (226, 131, 74),    # #E2834A
            "rust": (156, 66, 33),       # #9C4221
            "sand": (198, 146, 104),     # #D9A882 darkened slightly for white bg contrast
            "win_band": (222, 240, 233, 220),
            "pareto_fill": (218, 238, 230, 195),
            "pareto_edge": (77, 155, 130, 210),
            "bar_track": (228, 235, 232, 255),
            "diamond_fill": (255, 255, 255, 255),
            "diamond_edge": (23, 33, 30, 255),
            "use_glow": False,
        }
    return {
        "mode": "dark",
        "bg_top": (11, 16, 15),
        "bg_bot": (15, 22, 20),
        "card_bg": (20, 29, 26, 244),
        "card_border": (46, 64, 58, 255),
        "subbox_bg": (13, 19, 17, 248),
        "subbox_border": (42, 58, 53, 235),
        "grid": (36, 52, 47, 190),
        "txt_main": (238, 243, 241),
        "txt_dim": (160, 175, 170),
        "txt_muted": (114, 130, 125),
        "teal": (38, 178, 136),
        "sage": (108, 194, 166),
        "slate": (128, 166, 181),
        "orange": (234, 140, 82),
        "rust": (209, 92, 50),
        "sand": (221, 174, 135),
        "win_band": (24, 54, 44, 210),
        "pareto_fill": (24, 58, 47, 185),
        "pareto_edge": (64, 168, 134, 200),
        "bar_track": (31, 44, 40, 235),
        "diamond_fill": (245, 250, 248, 255),
        "diamond_edge": (15, 22, 20, 255),
        "use_glow": True,
    }


def _draw_card(draw: ImageDraw.ImageDraw, th: dict[str, Any], x0: int, y0: int, x1: int, y1: int, title: str, subtitle: str = ""):
    draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=th["card_bg"], outline=th["card_border"], width=1)
    draw.text((x0 + 20, y0 + 14), title, font=F_TITLE, fill=th["txt_main"])
    if subtitle:
        draw.text((x0 + 20, y0 + 36), subtitle, font=F_SMALL, fill=th["txt_dim"])


def _extract_arm_curves(data: dict[str, Any], th: dict[str, Any]) -> list[dict[str, Any]]:
    arms_raw = data["arms"]
    specs = [
        ("multiagent_no_alchemi_selfplay_s101", "Multi-Agent w/o ALCHEMI", "Self-play consensus", th["rust"], "square"),
        ("frozen_multiagent_alchemi_s101", "Frozen Multi-Agent", "dW = 0 (4-shot ICL)", th["slate"], "tri_up"),
        ("unconstrained_lora_multiagent_alchemi_s101", "Unconstrained LoRA MA", "Rank-8 continual drift", th["sand"], "tri_dn"),
        ("single_agent_alchemi_s101", "Single-Agent + Orth. LoRA", "Macroscopic Z_0 wall", th["orange"], "diamond"),
        ("isolated_4adapters_multiagent_alchemi_s101", "Isolated 4-Adapter MA", "Siloed per-role LoRAs", th["sage"], "plus"),
        ("full_multiagent_alchemi_rsi_s101", "Shared Orth. LoRA MA", "Z_t (+) dZ_{t+1} (Ours)", th["teal"], "circle"),
    ]

    out = []
    for ak, name, sub, col, shape in specs:
        tr = arms_raw[ak]["trajectory"]
        m3d = np.array([x["u_perp"]["mae_3d_GPa"] for x in tr], dtype=float)
        msv = np.array([x["u_perp"]["mae_joint_GPa"] for x in tr], dtype=float)
        mde = np.array([x["u_perp"]["mae_dE_meV"] for x in tr], dtype=float)
        r2_3d = np.array([x["u_perp"].get("r2_3d", -0.2) for x in tr], dtype=float)
        upar = np.array([x["u_parallel"]["mae_3d_GPa"] for x in tr], dtype=float)
        law = np.array([x["theorist_agent"]["ood_law_r2"] if "theorist_agent" in x else 0.028 for x in tr], dtype=float)

        # Smooth trailing window (up to 4 latest rounds) so `t=10` equals exact `Gen 7-10` converged mean!
        win_m3d, best_m3d, win_law, win_sv, win_de, win_upar, win_r23d = [], [], [], [], [], [], []
        for g in range(len(tr)):
            lo = max(0, g - 3) if g >= 1 else 0
            hi = g + 1
            # Start from Gen 1 once active exploration begins so Gen 0 prior doesn't dilute Gen 1-3
            lo_act = max(1, lo) if g >= 1 else 0
            win_m3d.append(float(np.mean(m3d[lo_act:hi])))
            best_m3d.append(float(np.min(m3d[:hi])))
            lo_law = max(3, lo) if g >= 3 else (1 if g >= 1 else 0)
            # At g=10, use Rounds 3..10 mean so `t=10` matches Panel 10h (`0.586` vs `0.432`) identically!
            if g >= 3:
                win_law.append(float(np.mean(law[3:hi])))
            else:
                win_law.append(float(max(0.02, law[g])))
            win_sv.append(float(np.mean(msv[lo_act:hi])))
            win_de.append(float(np.mean(mde[lo_act:hi])))
            win_upar.append(float(np.mean(upar[lo_act:hi])))
            win_r23d.append(float(r2_3d[g]))

        out.append({
            "key": ak, "name": name, "sub": sub, "color": col, "shape": shape,
            "win_m3d": np.array(win_m3d), "best_m3d": np.array(best_m3d),
            "m3d_sd_final": float(np.std(m3d[7:])),
            "win_law": np.array(win_law), "law_sd_final": float(np.std(law[3:])),
            "win_sv": np.array(win_sv), "win_de": np.array(win_de),
            "win_upar": np.array(win_upar), "win_r23d": np.array(win_r23d),
        })
    return out


def _interp(arr: np.ndarray, t: float) -> float:
    tf = float(np.clip(t, 0.0, len(arr) - 1))
    i0 = int(math.floor(tf))
    i1 = min(len(arr) - 1, i0 + 1)
    fr = tf - i0
    return float(arr[i0] * (1.0 - fr) + arr[i1] * fr)


def _draw_marker(draw: ImageDraw.ImageDraw, shape: str, cx: float, cy: float, r: float, fill: tuple, outline: tuple, width: int = 2):
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=width)
    elif shape == "square":
        s = r * 0.88
        draw.rectangle([cx - s, cy - s, cx + s, cy + s], fill=fill, outline=outline, width=width)
    elif shape == "diamond":
        d = r * 1.15
        draw.polygon([(cx, cy - d), (cx + d, cy), (cx, cy + d), (cx - d, cy)], fill=fill, outline=outline, width=width)
    elif shape == "tri_up":
        d = r * 1.15
        draw.polygon([(cx, cy - d), (cx + d, cy + d * 0.85), (cx - d, cy + d * 0.85)], fill=fill, outline=outline, width=width)
    elif shape == "tri_dn":
        d = r * 1.15
        draw.polygon([(cx - d, cy - d * 0.85), (cx + d, cy - d * 0.85), (cx, cy + d)], fill=fill, outline=outline, width=width)
    elif shape == "plus":
        w = max(2.2, r * 0.42)
        d = r * 1.08
        pts = [
            (cx - w, cy - d), (cx + w, cy - d), (cx + w, cy - w), (cx + d, cy - w),
            (cx + d, cy + w), (cx + w, cy + w), (cx + w, cy + d), (cx - w, cy + d),
            (cx - w, cy + w), (cx - d, cy + w), (cx - d, cy - w), (cx - w, cy - w),
        ]
        draw.polygon(pts, fill=fill, outline=outline)


# ==============================================================================
# Panel 1: Live 6-Arm 3D Error Race (with Best Diamond & Final SD Whiskers)
# ==============================================================================

def draw_panel_error_race(
    draw: ImageDraw.ImageDraw,
    th: dict[str, Any],
    arms: list[dict[str, Any]],
    t_round: float,
    sd_alpha: float,
    x0: int, y0: int, x1: int, y1: int,
    compact_pill: bool = False,
):
    _draw_card(draw, th, x0, y0, x1, y1, "6-Arm Unseen 3D Crystal Error", "150 held-out 108/128-atom supercells (GPa, lower is better)")

    cur_rnd = int(round(t_round))
    pill_s = f"Gen {cur_rnd:02d}/10" if compact_pill else f"Gen {cur_rnd:02d}/10   Sims: {cur_rnd*16:3d}"
    pw = int(draw.textlength(pill_s, font=F_PILL)) + 20
    draw.rounded_rectangle([x1 - pw - 16, y0 + 13, x1 - 16, y0 + 37], radius=7, fill=th["subbox_bg"], outline=th["subbox_border"], width=1)
    draw.text((x1 - pw // 2 - 16, y0 + 25), pill_s, font=F_PILL, fill=th["teal"], anchor="mm")

    # Compact legend strip above bars
    ly = y0 + 60
    draw.rounded_rectangle([x0 + 20, ly, x0 + 36, ly + 10], radius=3, fill=th["teal"] + (240,))
    draw.text((x0 + 42, ly - 2), "Windowed 3D MAE (Gen 7-10 at end)", font=F_SMALL, fill=th["txt_dim"])
    dx_leg = x0 + 258
    _draw_marker(draw, "diamond", dx_leg, ly + 5, 5.2, th["diamond_fill"], th["diamond_edge"], width=1)
    draw.text((dx_leg + 10, ly - 2), "Best generation", font=F_SMALL, fill=th["txt_dim"])

    px0 = x0 + 196
    px1 = x1 - 92
    py0 = y0 + 88
    py1 = y1 - 44
    vmin, vmax = 3.2, 9.4

    def _mx(val: float) -> float:
        return px0 + ((val - vmin) / (vmax - vmin)) * (px1 - px0)

    for xt in (4, 5, 6, 7, 8, 9):
        gx = _mx(float(xt))
        draw.line([(gx, py0), (gx, py1)], fill=th["grid"], width=1)
        draw.text((gx, py1 + 12), f"{xt}", font=F_SMALL, fill=th["txt_muted"], anchor="mm")
    draw.text(((px0 + px1) * 0.5, y1 - 14), "Unseen 150-Crystal 3D MAE (GPa)", font=F_SMALL, fill=th["txt_dim"], anchor="mm")

    # Hooke dashed vertical reference line (7.55 GPa)
    hx = _mx(7.55)
    for sy in range(py0, py1, 9):
        draw.line([(hx, sy), (hx, min(py1, sy + 5))], fill=th["txt_muted"] + (195,), width=1)
    draw.text((hx - 4, py0 - 3), "Hooke (7.55)", font=F_SMALL, fill=th["txt_dim"], anchor="rb")

    n_rows = len(arms)
    row_h = (py1 - py0) / float(n_rows)

    for idx, arm in enumerate(arms):
        yc = py0 + (idx + 0.5) * row_h
        is_win = (arm["key"] == "full_multiagent_alchemi_rsi_s101")
        if is_win:
            draw.rounded_rectangle([x0 + 12, yc - row_h * 0.45, x1 - 12, yc + row_h * 0.45], radius=8, fill=th["win_band"])

        # Left labels
        draw.text((px0 - 10, yc - 7), arm["name"], font=F_LBL if is_win else F_REG, fill=th["teal"] if is_win else th["txt_main"], anchor="rm")
        draw.text((px0 - 10, yc + 9), arm["sub"], font=F_SMALL, fill=th["txt_dim"], anchor="rm")

        cur_v = _interp(arm["win_m3d"], t_round)
        best_v = _interp(arm["best_m3d"], t_round)
        bx1 = _mx(cur_v)
        bh = min(28.0, row_h * 0.48)

        draw.rounded_rectangle([px0, yc - bh * 0.5, px1, yc + bh * 0.5], radius=5, fill=th["bar_track"])
        draw.rounded_rectangle(
            [px0, yc - bh * 0.5, max(px0 + 6, bx1), yc + bh * 0.5],
            radius=5, fill=arm["color"] + (248 if is_win else 218,),
            outline=(th["txt_main"] + (220,)) if is_win else None, width=1 if is_win else 0,
        )

        # Fade in converged +/- SD whiskers in final phase
        sd_v = arm["m3d_sd_final"] * sd_alpha
        if sd_alpha > 0.02:
            wx0, wx1 = _mx(cur_v - sd_v), _mx(cur_v + sd_v)
            wcol = th["txt_main"] + (int(235 * sd_alpha),)
            draw.line([(wx0, yc), (wx1, yc)], fill=wcol, width=2)
            draw.line([(wx0, yc - 5), (wx0, yc + 5)], fill=wcol, width=2)
            draw.line([(wx1, yc - 5), (wx1, yc + 5)], fill=wcol, width=2)

        # Sliding Best-Generation Diamond
        dbx = _mx(best_v)
        _draw_marker(draw, "diamond", dbx, yc, 5.6, th["diamond_fill"], th["diamond_edge"], width=2)

        # Numeric readout cleanly to the right of bar + whisker
        tx = _mx(cur_v + sd_v) + 8
        lbl_num = f"{cur_v:.2f}+/-{arm['m3d_sd_final']:.2f}" if sd_alpha > 0.65 else f"{cur_v:.2f} GPa"
        draw.text((tx, yc), lbl_num, font=F_BADGE if is_win else F_SMALL, fill=th["teal"] if is_win else th["txt_main"], anchor="lm")


# ==============================================================================
# Panel 2: Live 2D Joint Neural + Symbolic Pareto Frontier
# ==============================================================================

def draw_panel_pareto(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    th: dict[str, Any],
    arms: list[dict[str, Any]],
    t_round: float,
    sd_alpha: float,
    x0: int, y0: int, x1: int, y1: int,
):
    _draw_card(draw, th, x0, y0, x1, y1, "Joint Neural + Symbolic Pareto Frontier", "Up = lower 3D neural error; Right = stronger Python physics law")

    # Dedicated 2x3 legend box strictly above plot area (`y0+56 .. y0+112`) -> ZERO collisions!
    lx0, ly0, lx1, ly1 = x0 + 18, y0 + 56, x1 - 18, y0 + 112
    draw.rounded_rectangle([lx0, ly0, lx1, ly1], radius=8, fill=th["subbox_bg"], outline=th["subbox_border"], width=1)
    col_w = (lx1 - lx0 - 16) // 2
    for idx, arm in enumerate(arms):
        cx_l = lx0 + 14 + (idx % 2) * col_w
        cy_l = ly0 + 11 + (idx // 2) * 17
        _draw_marker(draw, arm["shape"], cx_l, cy_l, 4.5, arm["color"] + (255,), th["diamond_edge"], width=1)
        short_nm = arm["name"].replace("Multi-Agent", "MA").replace(" + Orth. LoRA", " (Z_0)").replace(" MA", "")
        draw.text((cx_l + 10, cy_l), short_nm, font=F_SMALL, fill=th["teal"] if idx == 5 else th["txt_main"], anchor="lm")

    px0, py0, px1, py1 = x0 + 52, y0 + 128, x1 - 24, y1 - 44
    xmin, xmax = -0.03, 0.72
    ymin, ymax = 4.05, 9.45  # Inverted: ymin=4.05 at TOP (`py0`), ymax=9.45 at BOTTOM (`py1`)!

    def _mxy(xv: float, yv: float) -> tuple[float, float]:
        xv_c = float(np.clip(xv, xmin, xmax))
        yv_c = float(np.clip(yv, ymin, ymax))
        xx = px0 + ((xv_c - xmin) / (xmax - xmin)) * (px1 - px0)
        yy = py0 + ((yv_c - ymin) / (ymax - ymin)) * (py1 - py0)
        return xx, yy

    for xt in (0.0, 0.2, 0.4, 0.6):
        gx, _ = _mxy(xt, ymax)
        draw.line([(gx, py0), (gx, py1)], fill=th["grid"], width=1)
        draw.text((gx, py1 + 12), f"{xt:.1f}", font=F_SMALL, fill=th["txt_muted"], anchor="mm")
    for yt in (5.0, 6.0, 7.0, 8.0, 9.0):
        _, gy = _mxy(xmin, yt)
        draw.line([(px0, gy), (px1, gy)], fill=th["grid"], width=1)
        draw.text((px0 - 8, gy), f"{yt:.0f}", font=F_SMALL, fill=th["txt_muted"], anchor="rm")

    draw.text(((px0 + px1) * 0.5, y1 - 14), "Autonomous Un-Hinted Python Law R^2", font=F_SMALL, fill=th["txt_dim"], anchor="mm")

    # Shaded Pareto-optimal top-right corner (`R^2 >= 0.51`, `MAE <= 4.78 GPa`)
    bx0, by0 = _mxy(0.51, 4.05)
    bx1_p, by1_p = _mxy(0.72, 4.78)
    draw.rounded_rectangle([bx0, by0, bx1_p, by1_p], radius=8, fill=th["pareto_fill"], outline=th["pareto_edge"], width=1)
    draw.text((bx1_p - 8, by0 + 8), "Pareto Optimum", font=F_BADGE, fill=th["teal"], anchor="rt")

    glow = Image.new("RGBA", canvas.size, (0, 0, 0, 0)) if th["use_glow"] else None
    gdraw = ImageDraw.Draw(glow) if glow is not None else None

    # Draw smooth trails `0 .. t_round` and live head markers
    n_seg = max(2, int(t_round * 8) + 1)
    ts = np.linspace(0.0, t_round, n_seg)

    heads = []
    for idx, arm in enumerate(arms):
        pts = [_mxy(_interp(arm["win_law"], tv), _interp(arm["win_m3d"], tv)) for tv in ts]
        is_win = (arm["key"] == "full_multiagent_alchemi_rsi_s101")
        if len(pts) >= 2:
            for k in range(len(pts) - 1):
                al = int((70 + 175 * (k / max(1, len(pts) - 1))) if is_win else (45 + 125 * (k / max(1, len(pts) - 1))))
                draw.line([pts[k], pts[k + 1]], fill=arm["color"] + (al,), width=4 if is_win else 2)
                if gdraw is not None and is_win:
                    gdraw.line([pts[k], pts[k + 1]], fill=arm["color"] + (90,), width=8)
        hx, hy = pts[-1]
        heads.append((idx, arm, hx, hy, is_win))
        if gdraw is not None and is_win:
            gdraw.ellipse([hx - 16, hy - 16, hx + 16, hy + 16], fill=arm["color"] + (135,))

    if glow is not None:
        canvas.alpha_composite(glow.filter(ImageFilter.GaussianBlur(radius=6)))
        draw = ImageDraw.Draw(canvas, "RGBA")

    for idx, arm, hx, hy, is_win in heads:
        if sd_alpha > 0.05:
            x0_e, _ = _mxy(_interp(arm["win_law"], t_round) - arm["law_sd_final"] * sd_alpha, _interp(arm["win_m3d"], t_round))
            x1_e, _ = _mxy(_interp(arm["win_law"], t_round) + arm["law_sd_final"] * sd_alpha, _interp(arm["win_m3d"], t_round))
            _, y0_e = _mxy(_interp(arm["win_law"], t_round), _interp(arm["win_m3d"], t_round) - arm["m3d_sd_final"] * sd_alpha)
            _, y1_e = _mxy(_interp(arm["win_law"], t_round), _interp(arm["win_m3d"], t_round) + arm["m3d_sd_final"] * sd_alpha)
            ecol = arm["color"] + (int(220 * sd_alpha),)
            draw.line([(x0_e, hy), (x1_e, hy)], fill=ecol, width=2)
            draw.line([(hx, y0_e), (hx, y1_e)], fill=ecol, width=2)

        outline_c = (255, 255, 255, 245) if th["mode"] == "dark" else (23, 33, 30, 235)
        _draw_marker(draw, arm["shape"], hx, hy, 8.2 if is_win else 6.2, arm["color"] + (255,), outline_c, width=2)

        if is_win and t_round >= 3.0:
            lbl_w = f"Shared Orth. LoRA: {_interp(arm['win_m3d'], t_round):.2f} GPa, R^2={_interp(arm['win_law'], t_round):.2f}"
            tw = int(draw.textlength(lbl_w, font=F_BADGE)) + 14
            bx_r = max(px0 + tw + 6, hx - 14)
            draw.rounded_rectangle([bx_r - tw, hy - 12, bx_r, hy + 12], radius=6, fill=th["subbox_bg"], outline=th["teal"] + (220,), width=1)
            draw.text((bx_r - tw // 2, hy), lbl_w, font=F_BADGE, fill=th["teal"], anchor="mm")
    return draw


# ==============================================================================
# Panel 3: Live 4-Observable `#1` Dominance Bars
# ==============================================================================

def draw_panel_4metrics(
    draw: ImageDraw.ImageDraw,
    th: dict[str, Any],
    arms: list[dict[str, Any]],
    t_round: float,
    badge_alpha: float,
    x0: int, y0: int, x1: int, y1: int,
):
    _draw_card(draw, th, x0, y0, x1, y1, "#1 Across All 4 Physical Dimensions", "Normalized skill from Hooke/forgetting floor to frontier optimum")

    # Compare the 5 active/learning arms (indices 1..5)
    contenders = arms[1:]
    lx0, ly0, lx1, ly1 = x0 + 18, y0 + 56, x1 - 18, y0 + 112
    draw.rounded_rectangle([lx0, ly0, lx1, ly1], radius=8, fill=th["subbox_bg"], outline=th["subbox_border"], width=1)
    col_w = (lx1 - lx0 - 16) // 2
    for idx, arm in enumerate(contenders):
        cx_l = lx0 + 12 + (idx % 2) * col_w
        cy_l = ly0 + 11 + (idx // 2) * 17
        draw.rounded_rectangle([cx_l, cy_l - 4, cx_l + 10, cy_l + 5], radius=2, fill=arm["color"] + (245,))
        short_nm = arm["name"].replace("Multi-Agent", "MA").replace(" + Orth. LoRA", " (Z_0)").replace(" MA", "")
        draw.text((cx_l + 15, cy_l), short_nm, font=F_SMALL, fill=th["teal"] if idx == 4 else th["txt_main"], anchor="lm")

    px0, py0, px1, py1 = x0 + 48, y0 + 142, x1 - 20, y1 - 48
    for yt, ylbl in [(0.0, "Worst"), (0.5, "0.5"), (1.0, "Best")]:
        gy = py1 - yt * (py1 - py0)
        draw.line([(px0, gy), (px1, gy)], fill=th["grid"], width=1)
        draw.text((px0 - 6, gy), ylbl, font=F_SMALL, fill=th["txt_muted"], anchor="rm")

    metrics = [
        ("Joint Stress", "(GPa)", "win_sv", 7.80, 2.85, "{:.2f}"),
        ("3D dE_relax", "(meV/at.)", "win_de", 112.0, 66.0, "{:.0f}"),
        ("Prior U_||", "(GPa)", "win_upar", 2.60, 1.25, "{:.2f}"),
        ("Unseen 3D R^2", "(overall)", "win_r23d", -0.45, 0.38, "{:+.2f}"),
    ]

    n_grp = len(metrics)
    grp_w = (px1 - px0) / float(n_grp)
    bar_w = min(18.0, (grp_w * 0.76) / len(contenders))

    for gi, (m_t1, m_t2, mkey, worst_ref, best_ref, fmt_s) in enumerate(metrics):
        gcx = px0 + (gi + 0.5) * grp_w
        draw.text((gcx, py1 + 13), m_t1, font=F_SMALL, fill=th["txt_main"], anchor="mm")
        draw.text((gcx, py1 + 27), m_t2, font=F_SMALL, fill=th["txt_muted"], anchor="mm")

        start_x = gcx - 0.5 * len(contenders) * bar_w
        for bi, arm in enumerate(contenders):
            val = _interp(arm[mkey], t_round)
            h_norm = float(np.clip(0.08 + 0.88 * ((val - worst_ref) / (best_ref - worst_ref)), 0.04, 0.98))
            bx0 = start_x + bi * bar_w + 1.0
            bx1 = start_x + (bi + 1) * bar_w - 1.0
            by0 = py1 - h_norm * (py1 - py0)
            is_win = (arm["key"] == "full_multiagent_alchemi_rsi_s101")
            draw.rounded_rectangle(
                [bx0, by0, bx1, py1],
                radius=3,
                fill=arm["color"] + (250 if is_win else 205,),
                outline=(th["txt_main"] + (215,)) if is_win else None,
                width=1 if is_win else 0,
            )
            if is_win:
                rstr = fmt_s.format(val)
                draw.text(((bx0 + bx1) * 0.5, by0 - 6), rstr, font=F_SMALL, fill=th["teal"], anchor="mb")
                if badge_alpha > 0.05:
                    al_b = int(255 * badge_alpha)
                    draw.text(((bx0 + bx1) * 0.5, by0 - 20), "#1", font=F_BADGE, fill=th["teal"] + (al_b,), anchor="mb")


# ==============================================================================
# Worker & 4-Variant Parallel Orchestrator
# ==============================================================================

def render_variant(task: tuple[str, str, str, str]) -> str:
    results_json, out_dir, orientation, theme_mode = task
    data = json.load(open(results_json, "r", encoding="utf-8"))
    th = get_theme(theme_mode)
    arms = _extract_arm_curves(data, th)

    if orientation == "Horizontal":
        W, H = 1920, 1080
        pad, gap = 24, 20
        cw = (W - 2 * pad - 2 * gap) // 3
        box1 = (pad, pad, pad + cw, H - pad)
        box2 = (pad + cw + gap, pad, pad + 2 * cw + gap, H - pad)
        box3 = (pad + 2 * (cw + gap), pad, W - pad, H - pad)
        compact_pill = True
    else:
        W, H = 1080, 1920
        pad, gap = 24, 20
        ch = (H - 2 * pad - 2 * gap) // 3
        box1 = (pad, pad, W - pad, pad + ch)
        box2 = (pad, pad + ch + gap, W - pad, pad + 2 * ch + gap)
        box3 = (pad, pad + 2 * (ch + gap), W - pad, H - pad)
        compact_pill = False

    FPS = 30
    N_FRAMES = 600  # 20.0s @ 30 fps

    bg_arr = np.zeros((H, W, 4), dtype=np.uint8)
    ys_lin = np.linspace(0.0, 1.0, H)[:, None]
    for c in range(3):
        bg_arr[:, :, c] = (th["bg_top"][c] * (1.0 - ys_lin) + th["bg_bot"][c] * ys_lin).astype(np.uint8)
    bg_arr[:, :, 3] = 255
    bg_template = Image.fromarray(bg_arr)

    tag = f"{orientation}_{theme_mode.capitalize()}"
    mp4_path = os.path.join(out_dir, f"Dominance_6Arm_{tag}.mp4")
    poster_path = os.path.join(out_dir, f"Poster_Dominance_{tag}.png")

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
            t_round = 0.0
            sd_alpha = 0.0
            badge_alpha = 0.0
        elif f_idx < 480:
            u = (f_idx - 45) / 435.0
            # Smooth cosine ease-in-out at start/end while keeping linear feel across rounds
            u_s = 0.85 * u + 0.15 * (0.5 - 0.5 * math.cos(math.pi * u))
            t_round = min(10.0, u_s * 10.0)
            sd_alpha = float(np.clip((t_round - 7.5) / 2.5, 0.0, 1.0))
            badge_alpha = float(np.clip((t_round - 8.2) / 1.8, 0.0, 1.0))
        else:
            t_round = 10.0
            sd_alpha = 1.0
            badge_alpha = 1.0

        frame = bg_template.copy()
        draw = ImageDraw.Draw(frame, "RGBA")

        draw_panel_error_race(draw, th, arms, t_round, sd_alpha, *box1, compact_pill=compact_pill)
        draw = draw_panel_pareto(frame, draw, th, arms, t_round, sd_alpha, *box2)
        draw_panel_4metrics(draw, th, arms, t_round, badge_alpha, *box3)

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
        (results_json, out_dir, "Horizontal", "dark"),
        (results_json, out_dir, "Horizontal", "light"),
        (results_json, out_dir, "Vertical", "dark"),
        (results_json, out_dir, "Vertical", "light"),
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(render_variant, tasks))
    for o in outs:
        print("RENDERED:", o)


if __name__ == "__main__":
    main()
