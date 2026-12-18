"""Original V2 case IDs, balanced asset schedule and instruction templates."""

import hashlib
import random
from collections import Counter

SCENES = ["seed_86", "seed_7986", "seed_8473", "seed_7944"]
# Names used in instructions (category of each asset; all 16 are distinct).
NAMES = {
    "SPAB-OBJ-000016": "bottle",
    "SPAB-OBJ-000097": "flashlight",
    "SPAB-OBJ-000123": "boat",
    "SPAB-OBJ-000181": "orange",
    "SPAB-OBJ-000194": "lemon",
    "SPAB-OBJ-000198": "pear",
    "SPAB-OBJ-000212": "peach",
    "SPAB-OBJ-000295": "bell pepper",
    "SPAB-OBJ-000322": "garlic",
    "SPAB-OBJ-000341": "onion",
    "SPAB-OBJ-000408": "cookie",
    "SPAB-OBJ-000452": "peanut butter jar",
    "SPAB-OBJ-000482": "toothpaste",
    "SPAB-OBJ-000584": "coconut",
    "SPAB-OBJ-000598": "ice cream",
    "SPAB-OBJ-000676": "mouse",
}
ASSET_IDS = list(NAMES)
SUBTYPES = ["a", "b0", "b1", "c1", "c2", "d"]
TEMPLATES = {
    "a": ["pick up the {t}", "grab the {t}", "pick the {t} up from the table"],
    "b0": [
        "pick up the leftmost object",
        "pick up the object on the far left",
        "grab the leftmost object",
    ],
    "b1": [
        "pick up the rightmost object",
        "pick up the object on the far right",
        "grab the rightmost object",
    ],
    "c1": [
        "pick up the object nearest to the {x}",
        "pick up the object closest to the {x}",
        "grab the object nearest to the {x}",
    ],
    "c2": [
        "pick up the object farthest from the {x}",
        "pick up the object farthest away from the {x}",
        "grab the object farthest from the {x}",
    ],
    "d": [
        "pick up the object between the {x} and the {y}",
        "pick up the object in between the {x} and the {y}",
        "grab the object between the {x} and the {y}",
    ],
}


def stable_seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") % (2**31 - 1)


def case_spec(scene: str, subtype: str, index: int) -> dict:
    """Deterministic case: target asset balanced per 16 cases; X/Y cycle over the others."""
    perm = random.Random(stable_seed(f"v2/{scene}/{subtype}/targets")).sample(ASSET_IDS, len(ASSET_IDS))
    target = perm[index % 16]
    ti = ASSET_IDS.index(target)
    k = 1 + (index // 16) % 15
    case = {
        "id": f"{scene}/{subtype}/{index:05d}",
        "scene": scene,
        "subtype": subtype,
        "index": index,
        "target": target,
        "template": index % len(TEMPLATES[subtype]),
    }
    if subtype in ("c1", "c2", "d"):
        case["x"] = ASSET_IDS[(ti + k) % 16]
    if subtype == "d":
        j = 1 + (index * 7 + index // 16) % 15
        candidate = (ti + j) % 16
        while ASSET_IDS[candidate] in (target, case["x"]):
            candidate = (candidate + 1) % 16
        case["y"] = ASSET_IDS[candidate]
    case["instruction"] = TEMPLATES[subtype][case["template"]].format(
        t=NAMES[target], x=NAMES.get(case.get("x")), y=NAMES.get(case.get("y"))
    )
    return case


def groups(objects, scene, dynamic=False):
    """Five-object trials inherit the four-object IDs. Six-object trials use fresh seeds."""
    if objects not in (4, 5, 6) or (dynamic and objects == 6):
        raise ValueError("Invalid object count for this track")
    offset = 200000 if objects == 6 else 100000
    prefix = "eval/reasoning25k/20261206/" + ("objects6-fresh/" if objects == 6 else "")
    for block in range(8):
        start = offset + 16 * SCENES.index(scene) + 4 * block
        for task in ["a"] if dynamic else SUBTYPES:
            batch = [case_spec(scene, task, start + i) for i in range(4)]
            for case in batch:
                case["eval_noise_seed"] = stable_seed(prefix + "noise/" + case["id"])
                case["eval_layout_seed"] = stable_seed(prefix + "layout/" + case["id"])
            yield batch


if __name__ == "__main__":
    for n in (4, 5, 6):
        cases = [c for scene in SCENES for batch in groups(n, scene) for c in batch]
        counts = Counter((c["subtype"], c["target"]) for c in cases)
        assert len(counts) == 6 * 16 and set(counts.values()) == {8}
        print(f"{n} objects, {len(cases)} static cases, {128 * 3 if n < 6 else 0} dynamic trials")
