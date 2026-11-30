"""
Renders all 4 requested social-media MP4 variants (and high-res poster PNGs):
  1. `Discovery_MultiAgent_Horizontal_Dark.mp4`  (1920x1080, 30 fps, Dark paper-mineral theme)
  2. `Discovery_MultiAgent_Horizontal_Light.mp4` (1920x1080, 30 fps, White paper-mineral theme)
  3. `Discovery_MultiAgent_Vertical_Dark.mp4`    (1080x1920, 30 fps, Dark Shorts/Reels theme)
  4. `Discovery_MultiAgent_Vertical_Light.mp4`   (1080x1920, 30 fps, White Shorts/Reels theme)

Design specifications per user feedback:
  - NO overall video title banner (full canvas dedicated to the scientific panels)
  - NO vertical accent bars or `|` pipes in front of or inside panel titles
  - Exact paper mineral color palette (`#13795B` Teal, `#4D9B82` Sage, `#526B75` Slate,
    `#E2834A` Terracotta Orange, `#9C4221` Burnt Sienna, `#D9A882` Warm Sand)
  - Dedicated non-overlapping legend band above the plot grid in the MAE panel so
    the Rust `w/o ALCHEMI` curve never touches the legend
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


# ==============================================================================
# 1. Fonts & Exact Paper Mineral Color Themes (Dark & Light)
# ==============================================================================

def _load_font(paths: list[str], size: int, index: int = 0):
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size=size, index=index)
            except Exception:
                pass
    return ImageFont.load_default()


SANS_REG = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]
SANS_BOLD = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
MONO_REG = ["/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc"]

F_PANEL_H = _load_font(SANS_BOLD, 15)
F_NODE_B = _load_font(SANS_BOLD, 13)
F_NODE_S = _load_font(SANS_BOLD, 11)
F_SMALL = _load_font(SANS_REG, 12)
F_TINY = _load_font(SANS_REG, 11)
F_CODE = _load_font(MONO_REG, 12)
F_CODE_V = _load_font(MONO_REG, 11)
F_PILL = _load_font(MONO_REG, 12)


def get_theme(mode: str) -> dict[str, Any]:
    """Exact mineral palette from `plot_alchemi_discovery.py` & `plot_foundation_scaling.py`."""
    if mode == "light":
        return {
            "mode": "light",
            "bg_top": (255, 255, 255),
            "bg_bot": (249, 251, 250),
            "card_bg": (246, 250, 248, 255),       # #F6FAF8 (`boxbg` in main.tex)
            "card_border": (196, 212, 205, 255),   # #C4D4CD
            "subbox_bg": (255, 255, 255, 250),
            "subbox_border": (215, 221, 218, 255), # #D7DDDA (`GRID`)
            "grid": (215, 221, 218, 210),          # #D7DDDA
            "ring": (190, 204, 198, 130),
            "txt_main": (23, 33, 30),              # #17211E (`INK`)
            "txt_dim": (89, 102, 98),              # #596662 (`INK2`)
            "txt_muted": (124, 138, 133),
            "teal": (19, 121, 91),                 # #13795B (`TEAL`)
            "sage": (62, 142, 116),                # #3E8E74 (`TEAL_MID`)
            "slate": (68, 98, 110),                # #44626E (`SLATE`)
            "orange": (226, 131, 74),              # #E2834A (`OA`)
            "rust": (156, 66, 33),                 # #9C4221 (`OB`)
            "sand": (188, 134, 90),                # #BC865A (`OCe`)
            "node_fill": (255, 255, 255, 250),
            "packet_core": (19, 121, 91, 255),
            "bond_rgb": (118, 134, 129),
            "bar_track": (228, 235, 232, 255),
            "use_glow": False,
        }
    return {
        "mode": "dark",
        "bg_top": (11, 16, 15),
        "bg_bot": (15, 22, 20),
        "card_bg": (20, 29, 26, 242),
        "card_border": (46, 64, 58, 255),
        "subbox_bg": (12, 18, 16, 248),
        "subbox_border": (42, 58, 53, 235),
        "grid": (35, 50, 45, 190),
        "ring": (42, 60, 54, 115),
        "txt_main": (238, 243, 241),
        "txt_dim": (158, 173, 168),
        "txt_muted": (112, 128, 123),
        "teal": (38, 172, 132),                    # Luminous #13795B mineral teal
        "sage": (108, 192, 165),                   # Luminous #4D9B82 sage
        "slate": (126, 164, 179),                  # Luminous #526B75 mineral slate
        "orange": (234, 140, 82),                  # Luminous #E2834A terracotta orange
        "rust": (209, 92, 50),                     # Luminous #9C4221 burnt sienna
        "sand": (221, 174, 135),                   # Luminous #D9A882 warm sand
        "node_fill": (18, 27, 24, 250),
        "packet_core": (255, 255, 255, 245),
        "bond_rgb": (126, 148, 141),
        "bar_track": (32, 45, 41, 235),
        "use_glow": True,
    }


def regime_palette(th: dict[str, Any]) -> dict[str, tuple]:
    return {
        "void_clusters": th["teal"],
        "interstitials": th["orange"],
        "hea_sro": th["sage"],
        "planar_slip_comp": th["rust"],
        "bcc_refractory": th["slate"],
    }


# ==============================================================================
# 2. 3D Supercell Scenes (Paper Mineral Palette)
# ==============================================================================

def build_showcase_3d_supercells(th: dict[str, Any]) -> list[dict[str, Any]]:
    c_host = (204, 214, 210) if th["mode"] == "dark" else (164, 178, 173)
    c_teal = th["teal"]
    c_sage = th["sage"]
    c_orng = th["orange"]
    c_rust = th["rust"]
    c_slat = th["slate"]
    c_sand = th["sand"]

    def _fcc_sites(nx=3, ny=3, nz=3, a0=3.92):
        basis = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0.0]], dtype=np.float64)
        pts = [((np.array([i, j, k]) + b) * a0) for i in range(nx) for j in range(ny) for k in range(nz) for b in basis]
        return np.array(pts), nx * a0

    def _bcc_sites(nx=4, ny=4, nz=4, a0=3.26):
        basis = np.array([[0, 0, 0], [0.5, 0.5, 0.5]], dtype=np.float64)
        pts = [((np.array([i, j, k]) + b) * a0) for i in range(nx) for j in range(ny) for k in range(nz) for b in basis]
        return np.array(pts), nx * a0

    scenes = []

    # 1. Clustered Void Nucleus
    pos, L = _fcc_sites(3, 3, 3, 3.90)
    center = np.array([L * 0.5] * 3)
    vac_idx = np.argsort(np.linalg.norm(pos - center, axis=1))[:4]
    vac_pts = (pos[vac_idx] - center) * 1.07
    keep = np.ones(len(pos), dtype=bool)
    keep[vac_idx] = False
    pos_k = (pos[keep] - center) * 1.07
    for vi in vac_pts:
        dv = pos_k - vi
        dn = np.linalg.norm(dv, axis=1, keepdims=True) + 1e-6
        m = dn[:, 0] < 3.2
        pos_k[m] -= 0.18 * (dv[m] / dn[m])
    cols = [c_host if i % 4 != 0 else c_orng for i in range(len(pos_k))]
    scenes.append({
        "title": "Regime 1: Clustered Void Nucleus (FCC Pt-Cu, 104 atoms)",
        "tag": "void_clusters", "pos": pos_k, "colors": cols,
        "highlight_pts": vac_pts, "highlight_mode": "void",
        "bond_cut": 3.15, "hooke_err": 10.52, "single_err": 1.48, "ma_err": 0.89,
    })

    # 2. Split-Dumbbell Interstitial
    pos, L = _fcc_sites(3, 3, 3, 3.95)
    pos_c = pos - L * 0.5
    ci = int(np.argmin(np.linalg.norm(pos_c, axis=1)))
    p0 = pos_c[ci].copy()
    pos_c[ci] = p0 - np.array([0.82, 0.0, 0.0])
    pos_c = np.vstack([pos_c, (p0 + np.array([0.82, 0.0, 0.0]))[None, :]])
    for k in range(len(pos_c) - 1):
        if k != ci:
            dv = pos_c[k] - p0
            dn = float(np.linalg.norm(dv))
            if dn < 3.1:
                pos_c[k] += 0.22 * (dv / (dn + 1e-6))
    cols = [c_sand if i % 3 != 0 else c_teal for i in range(len(pos_c))]
    cols[ci] = c_rust
    cols[-1] = c_rust
    scenes.append({
        "title": "Regime 2: <100> Split-Dumbbell Interstitial (FCC Au-Ni, 109 atoms)",
        "tag": "interstitials", "pos": pos_c, "colors": cols,
        "highlight_pts": np.array([pos_c[ci], pos_c[-1]]), "highlight_mode": "dumbbell",
        "bond_cut": 3.05, "hooke_err": 5.86, "single_err": 4.40, "ma_err": 1.37,
    })

    # 3. Quaternary MPEA + Chemical SRO
    pos, L = _fcc_sites(3, 3, 3, 3.84)
    pos_c = (pos - L * 0.5) * 1.05
    cols = []
    for p in pos_c:
        if p[0] + p[1] > 1.2:
            cols.append(c_teal)
        elif p[0] - p[2] < -1.5:
            cols.append(c_orng)
        elif p[2] > 1.5:
            cols.append(c_slat)
        else:
            cols.append(c_host)
    scenes.append({
        "title": "Regime 3: Quaternary MPEA + Chemical SRO (Pt-Pd-Cu-Ni, 108 atoms)",
        "tag": "hea_sro", "pos": pos_c, "colors": cols,
        "highlight_pts": np.empty((0, 3)), "highlight_mode": "sro",
        "bond_cut": 2.98, "hooke_err": 7.53, "single_err": 1.35, "ma_err": 1.12,
    })

    # 4. Planar Stacking-Fault Slip
    pos, L = _fcc_sites(3, 3, 3, 3.82)
    pos_c = pos - L * 0.5
    pos_c[pos_c[:, 2] > 0.1, 0] += 0.34 * (3.82 / math.sqrt(2.0))
    pos_c = pos_c @ np.array([[1.05, 0.09, 0.0], [0.09, 1.04, 0.0], [0.0, 0.0, 1.03]]).T
    cols = [c_rust if abs(p[2]) < 1.15 else (c_orng if i % 3 else c_host) for i, p in enumerate(pos_c)]
    scenes.append({
        "title": "Regime 4: Planar Stacking-Fault Slip (FCC Cu-Pd, N=108 aliased)",
        "tag": "planar_slip_comp", "pos": pos_c, "colors": cols,
        "highlight_pts": np.empty((0, 3)), "highlight_mode": "slip",
        "bond_cut": 3.02, "hooke_err": 12.47, "single_err": 5.84, "ma_err": 1.88,
    })

    # 5. Refractory BCC Shear-Dilation
    pos, L = _bcc_sites(4, 4, 4, 3.25)
    pos_c = pos - L * 0.5
    keep = np.ones(len(pos_c), dtype=bool)
    keep[np.argsort(np.linalg.norm(pos_c, axis=1))[:2]] = False
    pos_c = np.vstack([pos_c[keep], np.array([[1.62, 0.0, 0.0]])])
    pos_c = pos_c @ np.array([[1.06, -0.06, 0.04], [-0.06, 1.04, 0.0], [0.04, 0.0, 0.99]]).T
    bcc_pal = [c_slat, c_teal, c_sand, c_sage]
    cols = [bcc_pal[i % 4] for i in range(len(pos_c) - 1)] + [c_rust]
    scenes.append({
        "title": "Regime 5: Refractory BCC Shear-Dilation (Ta-Nb-Mo-V, 127 atoms)",
        "tag": "bcc_refractory", "pos": pos_c, "colors": cols,
        "highlight_pts": pos_c[-1:], "highlight_mode": "bcc",
        "bond_cut": 3.08, "hooke_err": 6.14, "single_err": 2.25, "ma_err": 1.68,
    })

    for sc in scenes:
        p = sc["pos"]
        dist = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
        ii, jj = np.where((dist < sc["bond_cut"]) & (np.triu(np.ones_like(dist, dtype=bool), 1)))
        if len(ii) > 260:
            step = max(1, len(ii) // 260)
            ii, jj = ii[::step], jj[::step]
        sc["bonds"] = list(zip(ii.tolist(), jj.tolist()))
    return scenes


# ==============================================================================
# 3. Resolution-Adaptive Force-Directed Epistemic Network Engine
# ==============================================================================

class EpistemicNetworkSim:
    def __init__(self, box_x0: float, box_y0: float, box_w: float, box_h: float, th: dict[str, Any]):
        self.x0 = box_x0
        self.y0 = box_y0
        self.w = box_w
        self.h = box_h
        self.sx = box_w / 1124.0
        self.sy = box_h / 790.0
        self.cx = box_x0 + box_w * 0.50
        self.cy = box_y0 + box_h * 0.53
        self.th = th
        self.reg_cols = regime_palette(th)
        self.rng = np.random.default_rng(101)

        self.nodes: list[dict[str, Any]] = []
        self.edges: list[dict[str, Any]] = []
        self.packets: list[dict[str, Any]] = []
        self.spawned_rounds: set[int] = set()
        self.rejected_spawned: set[tuple[int, int]] = set()

        dx_a = 338.0 * self.sx
        dy_a = 205.0 * self.sy
        self._add_node("alchemi", "NVIDIA ALCHEMI\n3D Oracle", self.cx, self.cy, th["orange"], radius=25, pinned=True, kind="oracle")
        self._add_node("exp", "EXPERIMENTALIST\nCrystal Designer", self.cx - dx_a, self.cy - dy_a, th["slate"], radius=19, pinned=True, kind="agent")
        self._add_node("micro", "3D MICROSCOPIST\nOrder Parameters", self.cx - dx_a, self.cy + dy_a, th["teal"], radius=19, pinned=True, kind="agent")
        self._add_node("theo", "SYMBOLIC THEORIST\nConstitutive Laws", self.cx + dx_a, self.cy + dy_a, th["sage"], radius=19, pinned=True, kind="agent")
        self._add_node("consol", "CRITIC & WEIGHTS\nZ_t + dZ_{t+1}", self.cx + dx_a, self.cy - dy_a, th["orange"], radius=19, pinned=True, kind="agent")

        for a, b, col in [
            ("exp", "alchemi", th["slate"]), ("alchemi", "micro", th["orange"]),
            ("micro", "theo", th["teal"]), ("theo", "consol", th["sage"]),
            ("consol", "exp", th["orange"]), ("alchemi", "consol", th["orange"]),
            ("exp", "micro", th["slate"]), ("theo", "exp", th["sage"]),
        ]:
            self._add_edge(a, b, col, rest_len=250.0 * self.sx, k_spring=0.0, width=1.9, kind="backbone")

        z0_names = ["B0_mix", "G0_mix", "eps_vol", "gamma_oct", "net_def"]
        for idx, nm in enumerate(z0_names):
            ang = -0.6 + idx * 0.35
            nx = self.cx + 145 * self.sx * math.cos(ang)
            ny = self.cy + 36 * self.sy + 112 * self.sy * math.sin(ang)
            nid = f"z0_{idx}"
            self._add_node(nid, nm, nx, ny, th["slate"], radius=7.8, pinned=False, kind="z0", anchor=(nx, ny), anchor_k=0.07)
            self._add_edge(nid, "theo", th["slate"], rest_len=150.0 * self.sx, k_spring=0.012, width=1.0, kind="z0")

        for idx, bnm in enumerate(["B0*ev^2", "G0*gm^2"]):
            nid = f"law0_{idx}"
            tx = self.cx + (235 + (idx - 0.5) * 44) * self.sx
            ty = self.cy + 115 * self.sy
            self._add_node(nid, bnm, tx, ty, th["sage"], radius=7.8, pinned=False, kind="law", anchor=(tx, ty), anchor_k=0.08)
            self._add_edge("theo", nid, th["sage"], rest_len=80.0 * self.sx, k_spring=0.03, width=1.3, kind="law")
            self._add_edge("z0_2", nid, th["sage"], rest_len=120.0 * self.sx, k_spring=0.01, width=0.9, kind="law")

    def _add_node(self, nid: str, label: str, x: float, y: float, color: tuple, radius: float,
                  pinned: bool = False, kind: str = "crystal", anchor: tuple | None = None, anchor_k: float = 0.02, ttl: int = -1):
        self.nodes.append({
            "id": nid, "label": label, "x": float(x), "y": float(y), "vx": 0.0, "vy": 0.0,
            "color": color, "radius": radius, "pinned": pinned, "kind": kind,
            "anchor": anchor, "anchor_k": anchor_k, "age": 0, "ttl": ttl,
        })

    def _find_idx(self, nid: str) -> int:
        for i, n in enumerate(self.nodes):
            if n["id"] == nid:
                return i
        return -1

    def _add_edge(self, src_id: str, dst_id: str, color: tuple, rest_len: float = 90.0, k_spring: float = 0.03, width: float = 1.2, kind: str = "link"):
        if self._find_idx(src_id) >= 0 and self._find_idx(dst_id) >= 0:
            self.edges.append({
                "src": src_id, "dst": dst_id, "color": color,
                "rest_len": rest_len, "k": k_spring, "width": width, "kind": kind, "age": 0,
            })

    def emit_packet(self, src_id: str, dst_id: str, color: tuple, speed: float = 0.045, size: float = 4.2):
        if self._find_idx(src_id) >= 0 and self._find_idx(dst_id) >= 0:
            self.packets.append({"src": src_id, "dst": dst_id, "t": 0.0, "speed": speed, "color": color, "size": size})

    def trigger_round_events(self, rnd: int, sub_p: float):
        if rnd < 1 or rnd > 10:
            return
        th = self.th

        if rnd not in self.spawned_rounds and sub_p >= 0.08:
            self.spawned_rounds.add(rnd)
            reg_list = ["void_clusters", "interstitials", "hea_sro", "planar_slip_comp", "bcc_refractory"]
            sector_angles = [-2.35, -1.55, 2.35, 1.65, -0.75]
            for k in range(4):
                r_idx = (rnd * 3 + k) % 5
                r_tag = reg_list[r_idx]
                ang = sector_angles[r_idx] + float(self.rng.normal(0.0, 0.22))
                rad = (108.0 + 13.0 * (rnd % 4) + float(self.rng.uniform(-10, 15))) * min(self.sx, self.sy)
                tx = self.cx + rad * math.cos(ang)
                ty = self.cy + rad * math.sin(ang)
                cid = f"cryst_r{rnd}_{k}"
                sx0 = self.cx + float(self.rng.normal(0, 7))
                sy0 = self.cy + float(self.rng.normal(0, 7))
                col_c = self.reg_cols[r_tag]
                self._add_node(cid, "", sx0, sy0, col_c, radius=5.2, pinned=False, kind=f"cryst:{r_tag}", anchor=(tx, ty), anchor_k=0.05)
                self._add_edge("alchemi", cid, col_c, rest_len=rad, k_spring=0.02, width=1.0, kind="oracle_cryst")
                self.emit_packet("exp", "alchemi", th["slate"], speed=0.055, size=4.8)
                self.emit_packet("alchemi", cid, th["orange"], speed=0.05, size=3.8)
                if self._find_idx("phi_1") >= 0 and r_tag in ("hea_sro", "planar_slip_comp", "interstitials", "void_clusters"):
                    self._add_edge("phi_1", cid, th["teal"], rest_len=155.0 * self.sx, k_spring=0.004, width=0.95, kind="probe_link")
                if self._find_idx("phi_2") >= 0:
                    self._add_edge("phi_2", cid, th["teal"], rest_len=155.0 * self.sx, k_spring=0.004, width=0.95, kind="probe_link")

        if (rnd, 1) not in self.rejected_spawned and sub_p >= 0.30:
            self.rejected_spawned.add((rnd, 1))
            for j in range(2):
                tid = f"cand_{rnd}_{j}"
                mx = self.cx - (245 - j * 42) * self.sx
                my = self.cy + (130 - j * 28) * self.sy
                self._add_node(tid, "cand", mx, my, th["rust"], radius=5.0, pinned=False, kind="rejected", anchor=(mx, my), anchor_k=0.04, ttl=28)
                self.emit_packet("micro", tid, th["rust"], speed=0.07, size=3.6)

            if rnd == 3 and self._find_idx("phi_1") < 0:
                px, py = self.cx - 218 * self.sx, self.cy + 122 * self.sy
                self._add_node("phi_1", "phi_1: det(C)*q", self.cx - 310 * self.sx, self.cy + 185 * self.sy, th["teal"], radius=13.5, pinned=False, kind="instrument", anchor=(px, py), anchor_k=0.17)
                self._add_edge("micro", "phi_1", th["teal"], rest_len=140.0 * self.sx, k_spring=0.02, width=2.2, kind="inst_core")
                self._add_edge("phi_1", "theo", th["teal"], rest_len=330.0 * self.sx, k_spring=0.004, width=1.9, kind="inst_bridge")
                self._add_edge("phi_1", "consol", th["teal"], rest_len=350.0 * self.sx, k_spring=0.003, width=1.3, kind="inst_bridge")
                for n in list(self.nodes):
                    if n["kind"].startswith("cryst:"):
                        self._add_edge("phi_1", n["id"], th["teal"], rest_len=160.0 * self.sx, k_spring=0.004, width=0.95, kind="probe_link")
                for _ in range(3):
                    self.emit_packet("micro", "phi_1", th["teal"], speed=0.045, size=5.2)

            if rnd == 5 and self._find_idx("phi_2") < 0:
                px, py = self.cx - 235 * self.sx, self.cy - 10 * self.sy
                self._add_node("phi_2", "phi_2: 3D Pair", self.cx - 310 * self.sx, self.cy + 185 * self.sy, th["teal"], radius=13.5, pinned=False, kind="instrument", anchor=(px, py), anchor_k=0.17)
                self._add_edge("micro", "phi_2", th["teal"], rest_len=165.0 * self.sx, k_spring=0.02, width=2.2, kind="inst_core")
                self._add_edge("phi_2", "theo", th["teal"], rest_len=350.0 * self.sx, k_spring=0.004, width=1.9, kind="inst_bridge")
                self._add_edge("phi_1", "phi_2", th["teal"], rest_len=135.0 * self.sy, k_spring=0.01, width=1.5, kind="inst_core")
                for n in list(self.nodes)[-16:]:
                    if n["kind"].startswith("cryst:"):
                        self._add_edge("phi_2", n["id"], th["teal"], rest_len=160.0 * self.sx, k_spring=0.004, width=0.95, kind="probe_link")
                for _ in range(3):
                    self.emit_packet("micro", "phi_2", th["teal"], speed=0.045, size=5.2)

            if rnd == 10 and self._find_idx("phi_3") < 0:
                px, py = self.cx - 195 * self.sx, self.cy - 115 * self.sy
                self._add_node("phi_3", "phi_3: Shell dR", self.cx - 310 * self.sx, self.cy + 185 * self.sy, th["teal"], radius=13.5, pinned=False, kind="instrument", anchor=(px, py), anchor_k=0.17)
                self._add_edge("micro", "phi_3", th["teal"], rest_len=195.0 * self.sx, k_spring=0.02, width=2.2, kind="inst_core")
                self._add_edge("phi_3", "theo", th["teal"], rest_len=360.0 * self.sx, k_spring=0.004, width=1.9, kind="inst_bridge")
                self._add_edge("phi_2", "phi_3", th["teal"], rest_len=115.0 * self.sy, k_spring=0.01, width=1.5, kind="inst_core")
                for n in list(self.nodes)[-12:]:
                    if n["kind"].startswith("cryst:"):
                        self._add_edge("phi_3", n["id"], th["teal"], rest_len=160.0 * self.sx, k_spring=0.004, width=0.95, kind="probe_link")
                for _ in range(3):
                    self.emit_packet("micro", "phi_3", th["teal"], speed=0.045, size=5.2)

        if (rnd, 2) not in self.rejected_spawned and sub_p >= 0.56:
            self.rejected_spawned.add((rnd, 2))
            law_schedule = {
                1: [("psi_1: q*(B+G)", "z0_2"), ("B0*ev", "z0_0")],
                2: [("psi_2: ev*gm*Pugh", "z0_3"), ("G0*gm", "z0_1")],
                3: [("B0*phi_1", "phi_1")],
                5: [("G0*phi_2", "phi_2")],
                8: [("psi_3: nonlin", "z0_4")],
                10: [("B0*phi_3", "phi_3")],
            }
            for idx_l, (lnm, parent_id) in enumerate(law_schedule.get(rnd, [])):
                lid = f"law_r{rnd}_{idx_l}"
                k_ex = len([n for n in self.nodes if n["kind"] == "law"])
                # Strictly upper-left fan from Symbolic Theorist so no diamond ever enters its bottom label!
                ang = -2.92 + 0.145 * (k_ex % 9)
                rad_l = (105.0 + 26.0 * (k_ex % 2)) * min(self.sx, self.sy)
                tx = self.cx + 315 * self.sx + rad_l * math.cos(ang)
                ty = self.cy + 185 * self.sy + rad_l * math.sin(ang)
                self._add_node(lid, lnm, self.cx + 315 * self.sx, self.cy + 190 * self.sy, th["sage"], radius=7.8, pinned=False, kind="law", anchor=(tx, ty), anchor_k=0.16)
                self._add_edge("theo", lid, th["sage"], rest_len=rad_l, k_spring=0.015, width=1.3, kind="law")
                if self._find_idx(parent_id) >= 0:
                    self._add_edge(parent_id, lid, th["sage"], rest_len=200.0 * self.sx, k_spring=0.003, width=1.05, kind="law_couple")
                    self.emit_packet(parent_id, lid, th["teal"] if "phi" in parent_id else th["sage"], speed=0.045, size=4.4)

        if self.rng.random() < 0.36 and len(self.edges) > 0:
            ed = self.edges[int(self.rng.integers(0, len(self.edges)))]
            self.emit_packet(ed["src"], ed["dst"], ed["color"], speed=float(self.rng.uniform(0.032, 0.062)), size=3.5)

    def step_physics(self):
        n_cnt = len(self.nodes)
        id_to_i = {n["id"]: i for i, n in enumerate(self.nodes)}
        xs = np.array([n["x"] for n in self.nodes], dtype=np.float64)
        ys = np.array([n["y"] for n in self.nodes], dtype=np.float64)
        fx = np.zeros(n_cnt, dtype=np.float64)
        fy = np.zeros(n_cnt, dtype=np.float64)

        dx = xs[:, None] - xs[None, :]
        dy = ys[:, None] - ys[None, :]
        d2 = dx * dx + dy * dy + 25.0
        dist = np.sqrt(d2)
        np.fill_diagonal(dist, 1e9)
        rep = 390.0 / (d2 * dist)
        fx += np.sum(dx * rep, axis=1)
        fy += np.sum(dy * rep, axis=1)

        for ed in self.edges:
            ed["age"] += 1
            ia = id_to_i.get(ed["src"], -1)
            ib = id_to_i.get(ed["dst"], -1)
            if ia < 0 or ib < 0 or ed["k"] <= 0.0:
                continue
            vx, vy = xs[ib] - xs[ia], ys[ib] - ys[ia]
            dl = math.hypot(vx, vy) + 1e-6
            f_mag = ed["k"] * (dl - ed["rest_len"])
            fx[ia] += f_mag * (vx / dl)
            fy[ia] += f_mag * (vy / dl)
            fx[ib] -= f_mag * (vx / dl)
            fy[ib] -= f_mag * (vy / dl)

        alive_nodes = []
        expired_ids = set()
        for i, n in enumerate(self.nodes):
            n["age"] += 1
            if n["ttl"] > 0 and n["age"] > n["ttl"]:
                expired_ids.add(n["id"])
                continue
            if not n["pinned"]:
                if n["anchor"] is not None:
                    fx[i] += n["anchor_k"] * (n["anchor"][0] - n["x"])
                    fy[i] += n["anchor_k"] * (n["anchor"][1] - n["y"])
                n["vx"] = (n["vx"] + fx[i]) * 0.78
                n["vy"] = (n["vy"] + fy[i]) * 0.78
                sp = math.hypot(n["vx"], n["vy"])
                if sp > 8.5:
                    n["vx"] *= 8.5 / sp
                    n["vy"] *= 8.5 / sp
                n["x"] = float(np.clip(n["x"] + n["vx"], self.x0 + 34.0, self.x0 + self.w - 34.0))
                n["y"] = float(np.clip(n["y"] + n["vy"], self.y0 + 52.0, self.y0 + self.h - 46.0))
            alive_nodes.append(n)

        self.nodes = alive_nodes
        if expired_ids:
            self.edges = [e for e in self.edges if e["src"] not in expired_ids and e["dst"] not in expired_ids]

        id_map = {n["id"]: n for n in self.nodes}
        self.packets = [
            p for p in self.packets
            if (p.update({"t": p["t"] + p["speed"]}) or True) and p["t"] < 1.0 and p["src"] in id_map and p["dst"] in id_map
        ]


# ==============================================================================
# 4. Panel Renderers (Zero Title Bars, Zero `|` Pipes, Zero Legend Overlaps)
# ==============================================================================

def _draw_card(draw: ImageDraw.ImageDraw, th: dict[str, Any], x0: int, y0: int, x1: int, y1: int, title: str):
    """Clean panel card with plain title (NO leading vertical bar, NO `|` character)."""
    draw.rounded_rectangle([x0, y0, x1, y1], radius=12, fill=th["card_bg"], outline=th["card_border"], width=1)
    draw.text((x0 + 18, y0 + 12), title, font=F_PANEL_H, fill=th["txt_main"])


def _interp_series(ys: list[float], t_float: float) -> tuple[np.ndarray, np.ndarray, float]:
    max_i = len(ys) - 1
    tf = float(np.clip(t_float, 0.0, max_i))
    i0 = int(math.floor(tf))
    i1 = min(max_i, i0 + 1)
    frac = tf - i0
    cur_v = ys[i0] * (1.0 - frac) + ys[i1] * frac
    xs_out = [float(k) for k in range(i0 + 1)]
    ys_out = [float(ys[k]) for k in range(i0 + 1)]
    if frac > 1e-4:
        xs_out.append(tf)
        ys_out.append(cur_v)
    return np.array(xs_out), np.array(ys_out), float(cur_v)


def _draw_epistemic_network(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    sim: EpistemicNetworkSim,
    th: dict[str, Any],
    frame_idx: int,
    t_round: float,
    live_r2: float,
    x0: int, y0: int, x1: int, y1: int,
):
    _draw_card(draw, th, x0, y0, x1, y1, "Self-Organizing Epistemic Reasoning & Discovery Network")

    # Compact inline round & simulation counter pill in top-right of network card (no `|` pipes!)
    cur_rnd = int(round(t_round))
    n_sims = int(round(t_round * 16))
    b_dim = 5 + (1 if t_round >= 2.5 else 0) + (1 if t_round >= 4.5 else 0) + (1 if t_round >= 9.5 else 0)
    pill_txt = f"Round {cur_rnd:02d}/10   Sims: {n_sims:3d}   3D Basis: {b_dim}   Law R^2: {live_r2:.3f}"
    pw = int(draw.textlength(pill_txt, font=F_PILL)) + 24
    draw.rounded_rectangle([x1 - pw - 16, y0 + 9, x1 - 16, y0 + 33], radius=7, fill=th["subbox_bg"], outline=th["subbox_border"], width=1)
    draw.text((x1 - pw // 2 - 16, y0 + 21), pill_txt, font=F_PILL, fill=th["teal"], anchor="mm")

    r_scale = min(sim.sx, sim.sy)
    for rr in (102 * r_scale, 188 * r_scale, 276 * r_scale):
        draw.ellipse([sim.cx - rr, sim.cy - rr, sim.cx + rr, sim.cy + rr], outline=th["ring"], width=1)

    glow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0)) if th["use_glow"] else None
    gdraw = ImageDraw.Draw(glow_layer) if glow_layer is not None else None
    id_map = {n["id"]: n for n in sim.nodes}

    for ed in sim.edges:
        na, nb = id_map.get(ed["src"]), id_map.get(ed["dst"])
        if na is None or nb is None:
            continue
        fade_in = min(1.0, ed["age"] / 15.0)
        base_a = 175 if th["mode"] == "light" else 150
        low_a = 105 if th["mode"] == "light" else 82
        alpha_e = int((base_a if ed["kind"] in ("backbone", "inst_core", "inst_bridge") else low_a) * fade_in)
        w_e = max(1, int(round(ed["width"])))
        draw.line([(na["x"], na["y"]), (nb["x"], nb["y"])], fill=ed["color"] + (alpha_e,), width=w_e)
        if gdraw is not None and ed["kind"] in ("inst_core", "inst_bridge"):
            gdraw.line([(na["x"], na["y"]), (nb["x"], nb["y"])], fill=ed["color"] + (85,), width=w_e + 3)

    for pk in sim.packets:
        na, nb = id_map.get(pk["src"]), id_map.get(pk["dst"])
        if na is None or nb is None:
            continue
        px = na["x"] + (nb["x"] - na["x"]) * pk["t"]
        py = na["y"] + (nb["y"] - na["y"]) * pk["t"]
        sz = pk["size"]
        if gdraw is not None:
            gdraw.ellipse([px - sz * 2.1, py - sz * 2.1, px + sz * 2.1, py + sz * 2.1], fill=pk["color"] + (155,))
        else:
            draw.ellipse([px - sz * 1.6, py - sz * 1.6, px + sz * 1.6, py + sz * 1.6], fill=pk["color"] + (75,))
        draw.ellipse([px - sz, py - sz, px + sz, py + sz], fill=pk["color"] + (255,) if th["mode"] == "light" else th["packet_core"])

    if glow_layer is not None and gdraw is not None:
        for n in sim.nodes:
            nx, ny, r, col, kind = n["x"], n["y"], n["radius"], n["color"], n["kind"]
            if kind == "oracle":
                rp = r * (1.0 + 0.11 * math.sin(frame_idx * 0.18))
                gdraw.ellipse([nx - rp * 1.8, ny - rp * 1.8, nx + rp * 1.8, ny + rp * 1.8], fill=col + (105,))
            elif kind == "agent":
                gdraw.ellipse([nx - r * 1.65, ny - r * 1.65, nx + r * 1.65, ny + r * 1.65], fill=col + (80,))
            elif kind == "instrument":
                pts_hex = [(nx + r * 1.25 * math.cos(k * math.pi / 3), ny + r * 1.25 * math.sin(k * math.pi / 3)) for k in range(6)]
                gdraw.polygon(pts_hex, fill=col + (130,))
        canvas.alpha_composite(glow_layer.filter(ImageFilter.GaussianBlur(radius=6)))
        draw = ImageDraw.Draw(canvas, "RGBA")

    # Concentric Orthogonal Subspace Expansion Arcs around Critic & Consolidator
    nc = id_map["consol"]
    for b_i in range(1, 11):
        arc_r = 26 + b_i * 3.0
        active_b = (b_i <= cur_rnd)
        col_arc = th["orange"] + ((205 if th["mode"] == "light" else 185) if active_b else 42,)
        a0 = -60 + b_i * 28 + frame_idx * 0.6
        draw.arc([nc["x"] - arc_r, nc["y"] - arc_r, nc["x"] + arc_r, nc["y"] + arc_r], start=a0, end=a0 + 210, fill=col_arc, width=2 if active_b else 1)

    for n in sim.nodes:
        nx, ny, r, col, kind = n["x"], n["y"], n["radius"], n["color"], n["kind"]
        if kind == "oracle":
            rp = r * (1.0 + 0.11 * math.sin(frame_idx * 0.18))
            draw.ellipse([nx - rp, ny - rp, nx + rp, ny + rp], fill=th["node_fill"], outline=col + (255,), width=3)
            draw.ellipse([nx - 7.5, ny - 7.5, nx + 7.5, ny + 7.5], fill=col + (255,))
            draw.rounded_rectangle([nx - 84, ny - rp - 37, nx + 84, ny - rp - 4], radius=5, fill=th["card_bg"])
            draw.text((nx, ny - rp - 27), "NVIDIA ALCHEMI Oracle", font=F_NODE_B, fill=col, anchor="mm")
            draw.text((nx, ny - rp - 12), "MACE-MP-0 + FIRE2 (3D)", font=F_TINY, fill=th["txt_dim"], anchor="mm")
        elif kind == "agent":
            draw.ellipse([nx - r, ny - r, nx + r, ny + r], fill=th["node_fill"], outline=col + (255,), width=3)
            draw.ellipse([nx - 5.5, ny - 5.5, nx + 5.5, ny + 5.5], fill=col + (255,))
            lines_l = n["label"].split("\n")
            top_off = 66 if n["id"] == "consol" else 28
            ly = ny - r - top_off if ny < sim.cy else ny + r + 14
            draw.text((nx, ly), lines_l[0], font=F_NODE_B, fill=col, anchor="mm")
            if len(lines_l) > 1:
                draw.text((nx, ly + 15), lines_l[1], font=F_TINY, fill=th["txt_dim"], anchor="mm")
        elif kind == "instrument":
            pts_hex = [(nx + r * 1.15 * math.cos(k * math.pi / 3), ny + r * 1.15 * math.sin(k * math.pi / 3)) for k in range(6)]
            draw.polygon(pts_hex, fill=th["node_fill"], outline=col + (255,))
            draw.ellipse([nx - 4, ny - 4, nx + 4, ny + 4], fill=col + (255,))
            draw.text((nx, ny + r + 13), n["label"], font=F_NODE_S, fill=col, anchor="mm")
        elif kind == "law":
            pts_d = [(nx, ny - r * 1.15), (nx + r * 1.15, ny), (nx, ny + r * 1.15), (nx - r * 1.15, ny)]
            draw.polygon(pts_d, fill=th["node_fill"], outline=col + (245,))
            if n["label"]:
                draw.text((nx, ny + r + 10), n["label"], font=F_TINY, fill=th["txt_dim"], anchor="mm")
        elif kind == "z0":
            draw.ellipse([nx - r, ny - r, nx + r, ny + r], fill=th["node_fill"], outline=col + (225,), width=2)
            draw.text((nx, ny - r - 9), n["label"], font=F_TINY, fill=th["txt_dim"], anchor="mm")
        elif kind == "rejected":
            fade = max(0.0, 1.0 - n["age"] / float(max(1, n["ttl"])))
            al = int(230 * fade)
            draw.ellipse([nx - r, ny - r, nx + r, ny + r], outline=col + (al,), width=2)
            draw.line([(nx - 4, ny - 4), (nx + 4, ny + 4)], fill=col + (al,), width=2)
            draw.line([(nx - 4, ny + 4), (nx + 4, ny - 4)], fill=col + (al,), width=2)
        else:
            outline_c = (255, 255, 255, 190) if th["mode"] == "dark" else (23, 33, 30, 140)
            draw.ellipse([nx - r, ny - r, nx + r, ny + r], fill=col + (235,), outline=outline_c, width=1)

    n_inst = sum(1 for n in sim.nodes if n["kind"] == "instrument")
    n_law = sum(1 for n in sim.nodes if n["kind"] == "law")
    stat_str = f"Graph: {len(sim.nodes)} Nodes, {len(sim.edges)} Edges, {n_inst} Invented 3D Probes, {n_law} Symbolic Basis Terms"
    draw.text((x0 + 18, y1 - 42), stat_str, font=F_SMALL, fill=th["txt_main"])

    leg_items = [
        ("ALCHEMI Oracle", th["orange"]), ("Agent Hub", th["slate"]),
        ("Invented 3D Probe phi", th["teal"]), ("Symbolic Law Term", th["sage"]),
        ("BIC-Pruned Hypothesis", th["rust"]),
    ]
    lx = x0 + 18
    for lbl, lcol in leg_items:
        draw.ellipse([lx, y1 - 21, lx + 9, y1 - 12], fill=lcol + (255,))
        draw.text((lx + 13, y1 - 23), lbl, font=F_TINY, fill=th["txt_dim"])
        lx += 13 + int(draw.textlength(lbl, font=F_TINY)) + 20


def _draw_3d_supercell_card(
    draw: ImageDraw.ImageDraw,
    th: dict[str, Any],
    scenes: list[dict[str, Any]],
    frame_idx: int,
    progress_round: float,
    x0: int, y0: int, x1: int, y1: int,
):
    sc = scenes[(frame_idx // 156) % len(scenes)]
    reg_cols = regime_palette(th)
    _draw_card(draw, th, x0, y0, x1, y1, "Live 3D Atomistic Oracle (108/128-Atom Supercell)")
    draw.text((x0 + 18, y0 + 34), sc["title"], font=F_TINY, fill=reg_cols[sc["tag"]])

    ang_y = frame_idx * 0.032
    ang_x = 0.42 + 0.10 * math.sin(frame_idx * 0.018)
    cy, sy = math.cos(ang_y), math.sin(ang_y)
    cx, sx = math.cos(ang_x), math.sin(ang_x)
    R = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]) @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])

    pts = sc["pos"] @ R.T
    vcx = x0 + int((x1 - x0) * 0.35)
    vcy = y0 + int((y1 - y0) * 0.58)
    fov = 250.0
    cam_d = 21.5
    scale_2d = fov / (cam_d - pts[:, 2])
    px = vcx + pts[:, 0] * scale_2d
    py = vcy - pts[:, 1] * scale_2d

    br, bg_c, bb = th["bond_rgb"]
    for i_a, i_b in sorted(sc["bonds"], key=lambda ij: 0.5 * (pts[ij[0], 2] + pts[ij[1], 2])):
        zb = 0.5 * (pts[i_a, 2] + pts[i_b, 2])
        alpha_b = int(np.clip(95 + zb * 12, 40, 165))
        draw.line([(px[i_a], py[i_a]), (px[i_b], py[i_b])], fill=(br, bg_c, bb, alpha_b), width=1)

    if sc["highlight_mode"] == "void" and len(sc["highlight_pts"]) > 0:
        hpts = sc["highlight_pts"] @ R.T
        hs = fov / (cam_d - hpts[:, 2])
        for k in range(len(hpts)):
            hx, hy = vcx + hpts[k, 0] * hs[k], vcy - hpts[k, 1] * hs[k]
            draw.ellipse([hx - 7.5, hy - 7.5, hx + 7.5, hy + 7.5], outline=th["teal"] + (235,), width=2)

    atom_edge = (18, 26, 24, 185) if th["mode"] == "dark" else (40, 52, 48, 155)
    for idx in np.argsort(pts[:, 2]):
        col = sc["colors"][idx]
        shade = float(np.clip(0.74 + 0.055 * pts[idx, 2], 0.48, 1.15))
        rc = tuple(int(np.clip(c * shade, 0, 255)) for c in col)
        rad = float(np.clip(4.6 * scale_2d[idx] / 11.8, 3.0, 7.2))
        ax_i, ay_i = px[idx], py[idx]
        draw.ellipse([ax_i - rad, ay_i - rad, ax_i + rad, ay_i + rad], fill=rc + (255,), outline=atom_edge, width=1)
        hr = max(1.1, rad * 0.33)
        hl_c = tuple(min(255, c + 65) for c in rc)
        draw.ellipse([ax_i - rad * 0.36 - hr, ay_i - rad * 0.36 - hr, ax_i - rad * 0.36 + hr, ay_i - rad * 0.36 + hr], fill=hl_c + (220,))

    rx0 = x0 + int((x1 - x0) * 0.64)
    ry0 = y0 + 62
    draw.text((rx0, ry0), "Regime Stress Error (GPa)", font=F_NODE_S, fill=th["txt_dim"])
    alpha_prog = float(np.clip(progress_round / 6.0, 0.0, 1.0))
    cur_single = sc["hooke_err"] * (1.0 - alpha_prog) + sc["single_err"] * alpha_prog
    cur_ma = sc["hooke_err"] * (1.0 - alpha_prog) + sc["ma_err"] * alpha_prog

    for r_i, (nm, val, col_b) in enumerate([
        ("Hooke Law", sc["hooke_err"], th["rust"]),
        ("Single-Agent", cur_single, th["orange"]),
        ("Multi-Agent", cur_ma, th["teal"]),
    ]):
        by = ry0 + 26 + r_i * 58
        draw.text((rx0, by), f"{nm}: {val:.2f} GPa", font=F_SMALL, fill=th["txt_main"])
        bw_max = x1 - rx0 - 22
        bw = int(bw_max * min(1.0, val / 12.6))
        draw.rounded_rectangle([rx0, by + 19, rx0 + bw_max, by + 31], radius=4, fill=th["bar_track"])
        if bw > 3:
            draw.rounded_rectangle([rx0, by + 19, rx0 + bw, by + 31], radius=4, fill=col_b + (245,))


def _draw_mae_trajectory_card(
    draw: ImageDraw.ImageDraw,
    th: dict[str, Any],
    series: dict[str, list[float]],
    t_round: float,
    x0: int, y0: int, x1: int, y1: int,
):
    """Dedicated 2x2 legend header band strictly ABOVE `py0` so no curve ever touches the legend!"""
    _draw_card(draw, th, x0, y0, x1, y1, "Unseen 150-Crystal 3D Frontier Error (MAE, GPa)")

    curves = [
        ("no_alc", "Multi-Agent w/o ALCHEMI", th["rust"]),
        ("ma_frz", "Frozen Multi-Agent (dW=0)", th["slate"]),
        ("single", "Single-Agent + LoRA (Z_0)", th["orange"]),
        ("ma_rsi", "Shared Orth. LoRA MA", th["teal"]),
    ]

    # Dedicated Legend Strip: y0 + 36 .. y0 + 74 (strictly above plot area py0 = y0 + 88!)
    leg_x0, leg_y0, leg_x1, leg_y1 = x0 + 18, y0 + 36, x1 - 18, y0 + 75
    draw.rounded_rectangle([leg_x0, leg_y0, leg_x1, leg_y1], radius=7, fill=th["subbox_bg"], outline=th["subbox_border"], width=1)
    col_w = (leg_x1 - leg_x0 - 20) // 2

    computed_curves = []
    for idx_c, (key, lbl, col) in enumerate(curves):
        xs_c, ys_c, cur_v = _interp_series(series[key], t_round)
        computed_curves.append((xs_c, ys_c, cur_v, col))
        bx = leg_x0 + 12 + (idx_c % 2) * col_w
        by = leg_y0 + 4 + (idx_c // 2) * 18
        draw.ellipse([bx, by + 3, bx + 8, by + 11], fill=col + (255,))
        draw.text((bx + 13, by), f"{lbl}: {cur_v:.2f} GPa", font=F_TINY, fill=th["txt_main"])

    # Plot box starts cleanly at y0 + 88 (zero overlap with legend!)
    px0, py0, px1, py1 = x0 + 50, y0 + 88, x1 - 22, y1 - 34
    all_v = [v for vals in series.values() for v in vals]
    ymin = max(1.0, min(all_v) - 0.6)
    ymax = max(9.2, max(all_v) + 0.6)

    def _map_xy(xv: float, yv: float) -> tuple[float, float]:
        xx = px0 + (xv / 10.0) * (px1 - px0)
        yy = py1 - ((yv - ymin) / (ymax - ymin)) * (py1 - py0)
        return xx, yy

    for ytick in np.linspace(round(ymin + 0.4, 1), round(ymax - 0.4, 1), 5):
        _, gy = _map_xy(0, float(ytick))
        draw.line([(px0, gy), (px1, gy)], fill=th["grid"], width=1)
        draw.text((px0 - 7, gy), f"{ytick:.1f}", font=F_TINY, fill=th["txt_muted"], anchor="rm")
    for xtick in range(0, 11, 2):
        gx, _ = _map_xy(xtick, ymin)
        draw.line([(gx, py0), (gx, py1)], fill=th["grid"], width=1)
        draw.text((gx, py1 + 11), f"{xtick}", font=F_TINY, fill=th["txt_muted"], anchor="mm")
    draw.text(((px0 + px1) * 0.5, y1 - 10), "Discovery Round t (16 ALCHEMI Supercells / Round)", font=F_TINY, fill=th["txt_dim"], anchor="mm")

    _, hy = _map_xy(0, 6.893)
    for sx in range(px0, px1, 10):
        draw.line([(sx, hy), (min(px1, sx + 5), hy)], fill=th["txt_muted"] + (165,), width=1)
    draw.text((px1 - 4, hy + 10), "Hooke Law (6.89 GPa)", font=F_TINY, fill=th["txt_dim"], anchor="rm")

    dot_edge = (255, 255, 255, 235) if th["mode"] == "dark" else (23, 33, 30, 200)
    for xs_c, ys_c, _, col in computed_curves:
        pts = [_map_xy(xv, yv) for xv, yv in zip(xs_c, ys_c)]
        if len(pts) >= 2:
            draw.line(pts, fill=col + (245,), width=3)
        ex, ey = pts[-1]
        draw.ellipse([ex - 4.8, ey - 4.8, ex + 4.8, ey + 4.8], fill=col + (255,), outline=dot_edge, width=1)


def _draw_r2_and_regime_card(
    draw: ImageDraw.ImageDraw,
    th: dict[str, Any],
    r2_series: list[float],
    nll_w_series: list[float],
    nll_f_series: list[float],
    reg_traj_single: list[dict[str, float]],
    reg_traj_ma: list[dict[str, float]],
    t_round: float,
    x0: int, y0: int, x1: int, y1: int,
):
    _draw_card(draw, th, x0, y0, x1, y1, "Autonomous 3D Symbolic Law R^2 & 5-Regime Resolution")

    mid_x = x0 + int((x1 - x0) * 0.47)
    px0, py0, px1, py1 = x0 + 44, y0 + 50, mid_x - 14, y1 - 34
    for yt in (0.0, 0.5, 1.0):
        gy = py1 - yt * (py1 - py0)
        draw.line([(px0, gy), (px1, gy)], fill=th["grid"], width=1)
        draw.text((px0 - 6, gy), f"{yt:.1f}", font=F_TINY, fill=th["txt_muted"], anchor="rm")

    xs_r, ys_r, cur_r2 = _interp_series(r2_series, t_round)
    pts_r = [(px0 + (xv / 10.0) * (px1 - px0), py1 - max(0.0, yv) * (py1 - py0)) for xv, yv in zip(xs_r, ys_r)]
    if len(pts_r) >= 2:
        draw.line(pts_r, fill=th["teal"] + (255,), width=3)
    dot_edge = (255, 255, 255, 235) if th["mode"] == "dark" else (23, 33, 30, 200)
    draw.ellipse([pts_r[-1][0] - 4.8, pts_r[-1][1] - 4.8, pts_r[-1][0] + 4.8, pts_r[-1][1] + 4.8], fill=th["teal"] + (255,), outline=dot_edge)

    _, _, cur_nll_w = _interp_series(nll_w_series, t_round)
    _, _, cur_nll_f = _interp_series(nll_f_series, t_round)
    nll_x = px0 + int((px1 - px0) * 0.34)
    draw.text((px0 + 44, py0 + 44), f"Python Law R^2 = {cur_r2:.3f}", font=F_NODE_S, fill=th["teal"])
    draw.text((nll_x, py1 - 34), f"Shared LoRA NLL: {cur_nll_w:.2f} nats", font=F_TINY, fill=th["teal"])
    draw.text((nll_x, py1 - 18), f"Frozen MA NLL: {cur_nll_f:.2f} nats", font=F_TINY, fill=th["txt_dim"])
    draw.text(((px0 + px1) * 0.5, y1 - 11), "Discovery Round t", font=F_TINY, fill=th["txt_dim"], anchor="mm")

    rx0, ry0, rx1 = mid_x + 12, y0 + 44, x1 - 18
    # Small 2-item bar legend at top of right half
    draw.rounded_rectangle([rx0 + 80, ry0 - 4, rx0 + 90, ry0 + 5], radius=2, fill=th["orange"] + (230,))
    draw.text((rx0 + 94, ry0 - 6), "Single-Agent", font=F_TINY, fill=th["txt_dim"])
    draw.rounded_rectangle([rx0 + 176, ry0 - 4, rx0 + 186, ry0 + 5], radius=2, fill=th["teal"] + (245,))
    draw.text((rx0 + 190, ry0 - 6), "Multi-Agent", font=F_TINY, fill=th["txt_dim"])

    r_keys = [
        ("planar_slip_comp", "Planar Slip"),
        ("interstitials", "Interstitials"),
        ("bcc_refractory", "BCC Refract."),
        ("void_clusters", "Void Clusters"),
        ("hea_sro", "HEA + SRO"),
    ]
    tf = float(np.clip(t_round, 0.0, len(reg_traj_ma) - 1))
    i0, i1 = int(math.floor(tf)), min(len(reg_traj_ma) - 1, int(math.floor(tf)) + 1)
    fr = tf - i0
    bw_max = rx1 - rx0 - 116
    row_step = max(32, (y1 - (ry0 + 14) - 10) // 5)
    for idx_r, (rk, rlbl) in enumerate(r_keys):
        by = ry0 + 14 + idx_r * row_step
        vs = reg_traj_single[i0][rk] * (1 - fr) + reg_traj_single[i1][rk] * fr
        vm = reg_traj_ma[i0][rk] * (1 - fr) + reg_traj_ma[i1][rk] * fr
        draw.text((rx0, by + 5), rlbl, font=F_TINY, fill=th["txt_dim"])
        bx_s = rx0 + 80
        w_s = int(bw_max * min(1.0, vs / 7.5))
        w_m = int(bw_max * min(1.0, vm / 7.5))
        draw.rounded_rectangle([bx_s, by + 2, bx_s + max(4, w_s), by + 11], radius=3, fill=th["orange"] + (225,))
        draw.rounded_rectangle([bx_s, by + 14, bx_s + max(4, w_m), by + 23], radius=3, fill=th["teal"] + (245,))
        draw.text((bx_s + max(w_s, w_m) + 5, by + 8), f"{vm:.1f}G", font=F_TINY, fill=th["teal"])


def _draw_code_ticker(
    draw: ImageDraw.ImageDraw,
    th: dict[str, Any],
    cur_round: int,
    sub_p: float,
    x0: int, y0: int, x1: int, y1: int,
    compact_font: bool = False,
):
    _draw_card(draw, th, x0, y0, x1, y1, "Multi-Agent Reasoning Stream & Discovered Python Physics")

    if cur_round == 0:
        stage_txt = "Phase 0: Calibrating macroscopic archive C_0 (FCC & BCC elasticity) before active ALCHEMI exploration"
        stage_col = th["txt_dim"]
    elif sub_p < 0.28:
        stage_txt = f"Round {cur_round:02d} [Experimentalist -> ALCHEMI]: Dispatching 16 active space-filling 3D supercells in Z_t"
        stage_col = th["slate"]
    elif sub_p < 0.55:
        stage_txt = f"Round {cur_round:02d} [3D Microscopist]: Probing 3D coordinates (cell, dist_mat, r_cov) via 5-fold CV BIC"
        stage_col = th["teal"]
    elif sub_p < 0.80:
        stage_txt = f"Round {cur_round:02d} [Symbolic Theorist]: Synthesizing un-hinted nonlinear invariants psi_m over Z_t"
        stage_col = th["sage"]
    else:
        stage_txt = f"Round {cur_round:02d} [Predictor & Shared LoRA]: Consolidating all 4 roles in Z_t (+) dZ_{{t+1}}"
        stage_col = th["orange"]

    draw.text((x0 + 18, y0 + 36), stage_txt, font=F_SMALL, fill=stage_col)

    cx_mid = x0 + int((x1 - x0) * 0.50)
    draw.rounded_rectangle([x0 + 16, y0 + 58, cx_mid - 7, y1 - 12], radius=8, fill=th["subbox_bg"], outline=th["subbox_border"], width=1)
    draw.rounded_rectangle([cx_mid + 7, y0 + 58, x1 - 16, y1 - 12], radius=8, fill=th["subbox_bg"], outline=th["subbox_border"], width=1)

    cf = F_CODE_V if compact_font else F_CODE
    line_h = 18 if compact_font else 20

    if cur_round >= 3:
        p_hdr = "# 3D Microscopist — Discovered 3D Probes (phi_1..3):"
        p_lines = [
            "def compute_feature(s):  # 3D Jacobian x strain",
            "  st, b0, g0 = s['strain_6'], s['b0_atom'], s['g0_atom']",
            "  q = (np.mean(st[:3])**2 + np.mean(st[3:])**2)**0.5",
            "  return (np.linalg.det(s['cell'])/np.mean(b0*g0))**0.5 * q",
        ]
    else:
        p_hdr = "# 3D Microscopist — Scanning 3D coordinates..."
        p_lines = [
            "# Macro Z_0: [B0_mix, G0_mix, eps_vol, gamma_oct, net_def]",
            "# Planar slip (N=108) & SRO (+/-0.9) aliased in Z_0",
            "# Accumulating ALCHEMI 3D residual supercells...",
        ]
    draw.text((x0 + 26, y0 + 65), p_hdr, font=cf, fill=th["teal"])
    for li, ln in enumerate(p_lines):
        draw.text((x0 + 26, y0 + 84 + li * line_h), ln, font=cf, fill=th["txt_main"] if cur_round >= 3 else th["txt_muted"])

    t_hdr = "# Symbolic Theorist — Discovered Couplings (psi_1..3):"
    if cur_round >= 2:
        t_lines = [
            "def compute_invariant(d):  # shear-dilation x Pugh",
            "  # psi_1: hypot(eps_vol, gamma_oct) * (B0 + G0)",
            "  s, p = d['eps_vol']*d['gamma_oct'], d['B0_mix']/d['G0_mix']",
            "  return s * math.exp(d['net_deficit'] - p)  # psi_2",
        ]
    elif cur_round >= 1:
        t_lines = [
            "def compute_invariant(d):  # psi_1 (dBIC = +21.7)",
            "  q = math.hypot(d['eps_vol'], d['gamma_oct'])",
            "  return q * (d['B0_mix'] + d['G0_mix'])",
        ]
    else:
        t_lines = [
            "# Zero formula hints — awaiting Round 1 ALCHEMI data",
            "# Hooke baseline: B0*eps_vol, sqrt(3)*G0*gamma_oct",
        ]
    draw.text((cx_mid + 17, y0 + 65), t_hdr, font=cf, fill=th["sage"])
    for li, ln in enumerate(t_lines):
        draw.text((cx_mid + 17, y0 + 84 + li * line_h), ln, font=cf, fill=th["txt_main"])


# ==============================================================================
# 5. Single-Variant Worker & Parallel 4-Variant Orchestrator
# ==============================================================================

def render_single_variant(task: tuple[str, str, str, str]) -> str:
    results_json, out_dir, orientation, theme_mode = task
    data = json.load(open(results_json, "r", encoding="utf-8"))
    arms = data["arms"]

    tr_w = arms["full_multiagent_alchemi_rsi_s101"]["trajectory"]
    tr_f = arms["frozen_multiagent_alchemi_s101"]["trajectory"]
    tr_s = arms["single_agent_alchemi_s101"]["trajectory"]
    tr_n = arms["multiagent_no_alchemi_selfplay_s101"]["trajectory"]

    no_alc_mae = [x["u_perp"]["mae_3d_GPa"] for x in tr_n]
    while len(no_alc_mae) < 11:
        no_alc_mae.append(no_alc_mae[-1])

    series_mae = {
        "no_alc": no_alc_mae[:11],
        "single": [x["u_perp"]["mae_3d_GPa"] for x in tr_s[:11]],
        "ma_rsi": [x["u_perp"]["mae_3d_GPa"] for x in tr_w[:11]],
        "ma_frz": [x["u_perp"]["mae_3d_GPa"] for x in tr_f[:11]],
    }
    r2_law = [tr_w[i]["theorist_agent"]["ood_law_r2"] for i in range(11)]
    nll_w = [x["u_perp"]["nll"] for x in tr_w[:11]]
    nll_f = [x["u_perp"]["nll"] for x in tr_f[:11]]
    reg_single = [x["u_perp"]["regime_mae_3d_GPa"] for x in tr_s[:11]]
    reg_ma = [tr_w[i]["u_perp"]["regime_mae_3d_GPa"] for i in range(11)]

    th = get_theme(theme_mode)
    scenes_3d = build_showcase_3d_supercells(th)
    for sc in scenes_3d:
        rk = sc["tag"]
        sc["single_err"] = float(np.mean([reg_single[k][rk] for k in range(8, 11)]))
        sc["ma_err"] = float(np.mean([reg_ma[k][rk] for k in range(8, 11)]))

    if orientation == "Horizontal":
        W, H = 1920, 1080
        net_box = (24, 24, 1156, 848)
        code_box = (24, 864, 1156, 1056)
        c3d_box = (1174, 24, 1896, 352)
        mae_box = (1174, 368, 1896, 720)
        r2_box = (1174, 736, 1896, 1056)
        compact_code = False
    else:
        W, H = 1080, 1920
        net_box = (24, 24, 1056, 748)
        c3d_box = (24, 764, 1056, 1086)
        mae_box = (24, 1102, 1056, 1438)
        r2_box = (24, 1454, 1056, 1712)
        code_box = (24, 1728, 1056, 1898)
        compact_code = True

    FPS = 30
    N_FRAMES = 780

    bg_arr = np.zeros((H, W, 4), dtype=np.uint8)
    ys_lin = np.linspace(0.0, 1.0, H)[:, None]
    for c in range(3):
        bg_arr[:, :, c] = (th["bg_top"][c] * (1.0 - ys_lin) + th["bg_bot"][c] * ys_lin).astype(np.uint8)
    bg_arr[:, :, 3] = 255
    bg_template = Image.fromarray(bg_arr)

    sim = EpistemicNetworkSim(
        box_x0=net_box[0], box_y0=net_box[1],
        box_w=net_box[2] - net_box[0], box_h=net_box[3] - net_box[1],
        th=th,
    )

    tag = f"{orientation}_{theme_mode.capitalize()}"
    mp4_path = os.path.join(out_dir, f"Discovery_MultiAgent_{tag}.mp4")
    poster_path = os.path.join(out_dir, f"Poster_{tag}.png")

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
        if f_idx < 60:
            t_round, cur_rnd, sub_p = 0.0, 0, 0.0
        elif f_idx < 660:
            u = (f_idx - 60) / 60.0
            t_round = min(10.0, u)
            cur_rnd = min(10, int(math.floor(u)) + 1)
            sub_p = u - math.floor(u)
        else:
            t_round, cur_rnd, sub_p = 10.0, 10, 0.99

        sim.trigger_round_events(cur_rnd, sub_p)
        sim.step_physics()

        frame = bg_template.copy()
        draw = ImageDraw.Draw(frame, "RGBA")
        _, _, live_r2 = _interp_series(r2_law, t_round)

        _draw_epistemic_network(frame, draw, sim, th, f_idx, t_round, live_r2, *net_box)
        draw = ImageDraw.Draw(frame, "RGBA")
        _draw_3d_supercell_card(draw, th, scenes_3d, f_idx, t_round, *c3d_box)
        _draw_mae_trajectory_card(draw, th, series_mae, t_round, *mae_box)
        _draw_r2_and_regime_card(draw, th, r2_law, nll_w, nll_f, reg_single, reg_ma, t_round, *r2_box)
        _draw_code_ticker(draw, th, cur_rnd if f_idx >= 60 else 0, sub_p, *code_box, compact_font=compact_code)

        rgb = frame.convert("RGB")
        proc.stdin.write(rgb.tobytes())
        if f_idx == 720:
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
        outs = list(ex.map(render_single_variant, tasks))
    for o in outs:
        print("RENDERED:", o)


if __name__ == "__main__":
    main()
