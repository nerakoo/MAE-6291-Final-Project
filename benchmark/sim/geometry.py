"""Frame transforms and native layout verification."""

import math

import numpy as np

from ..layouts import four as L


def quat_matrix(wxyz) -> np.ndarray:
    w, x, y, z = (float(v) for v in wxyz)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def tcp_world(expert, state) -> np.ndarray:
    r8 = quat_matrix(state["link8_quat_wxyz"])
    return np.asarray(state["link8_pos"]) + r8 @ expert.tcp_offset


def check_reset(
    rows: list[dict], layouts: list, info: list[dict], subtypes: list
) -> list[tuple[bool, dict]]:
    out = []
    for e, layout in enumerate(layouts):
        if layout is None:
            out.append((False, {}))
            continue
        row = rows[e]
        coms = [p["com"] for p in row["placed"]]
        visible = row["ann"].get("external_object_pixels")
        ok, evidence = L.verify_layout(layout, subtypes[e], coms, visible, info[e]["external_cam"])
        table_top = info[e]["table_bounds"][2] - 0.03
        if min(c[2] for c in coms) < table_top - 0.02:
            ok = False
            evidence["reasons"].append("object_off_table")
        out.append((ok, evidence))
    return out


def preflight(env):
    for k in range(3):  # first renders after start can be white
        env.v2_call("set_layouts", [None] * 4)
        obs, _ = env.reset(seed=[17 + k * 4 + e for e in range(4)])
    for e in range(4):
        if float(obs["main_images"][e].float().std()) < 5:
            raise RuntimeError("Preflight render looks blank.")
