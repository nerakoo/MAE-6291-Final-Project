"""Complete, episode-local action windows from the restored Stage 2 dataset."""

import hashlib
import json
from functools import lru_cache

import av
import numpy as np
import pyarrow.parquet as pq

from .inputs import HORIZON, condition


def training_ids(root, split):
    if split:
        data = json.loads(split.read_text())
        train = data.get("splits", data)["train"]
        return set(train["episode_indices"] if isinstance(train, dict) else train)

    # Keep every occurrence of a scene and object arrangement in one partition.
    ids = set()
    for path in (root / "annotations").glob("chunk-*/episode_*.json"):
        ann = json.loads(path.read_text())
        layout = sorted((obj["asset_id"], obj["slot"]) for obj in ann["objects"])
        key = json.dumps([ann["scene"], layout]).encode()
        if int(hashlib.sha256(key).hexdigest(), 16) % 10 != 0:
            ids.add(ann["episode_index"])
    return ids


class Windows:
    def __init__(self, root, mode, stats, tokenizer, split=None):
        self.root, self.mode = root, mode
        self.stats, self.tokenizer = stats, tokenizer
        self.table = lru_cache(maxsize=32)(self._table)
        self.video = lru_cache(maxsize=6)(self._video)
        self.chunks = json.loads((root / "meta/info.json").read_text())["chunks_size"]
        ids = training_ids(root, split)
        with (root / "meta/episodes.jsonl").open() as f:
            self.episodes = [e for e in map(json.loads, f) if e["episode_index"] in ids]
        if not ids or len(self.episodes) != len(ids):
            raise ValueError("Check the restored dataset and training episode IDs")
        self.ends = np.cumsum([max(0, e["length"] - HORIZON + 1) for e in self.episodes])

    def __len__(self):
        return int(self.ends[-1])

    def _table(self, chunk, name):
        cols = ["state", "actions", "frame_index"]
        if self.mode == "vector":
            cols.append("tcp_to_target_base")
        if self.mode == "point":
            for view in ("external", "wrist"):
                cols.extend([f"target_com_px_{view}", f"target_com_px_{view}_valid"])
        path = self.root / "data" / chunk / f"{name}.parquet"
        table = pq.read_table(path, columns=cols)
        values = {k: np.asarray(table[k].to_pylist(), dtype=np.float32) for k in cols}
        if not np.array_equal(values["frame_index"].ravel(), np.arange(len(table))):
            raise ValueError(f"Nonconsecutive frames in {path}")
        return values

    def _video(self, chunk, name, camera):
        path = self.root / "videos" / chunk / camera / f"{name}.mp4"
        with av.open(str(path)) as stream:
            return np.stack([frame.to_ndarray(format="rgb24") for frame in stream.decode(video=0)])

    def __getitem__(self, index):
        slot = np.searchsorted(self.ends, index, side="right")
        t = index - (self.ends[slot - 1] if slot else 0)
        episode = self.episodes[slot]
        eid = episode["episode_index"]
        chunk, name = f"chunk-{eid // self.chunks:03d}", f"episode_{eid:06d}"
        data = self.table(chunk, name)
        fields = {k: v[t] for k, v in data.items()}
        camera, prompt = condition(self.mode, t, episode["tasks"][0], fields)
        state = fields["state"]
        actions = data["actions"][t : t + HORIZON]
        if state.shape != (8,) or actions.shape != (HORIZON, 8):
            raise ValueError(f"Invalid control window in {name} at frame {t}")
        return dict(
            external=self.video(chunk, name, camera)[t].copy(),
            wrist=self.video(chunk, name, "wrist_image")[t].copy(),
            actions=self.stats.targets(state, actions),
            **self.stats.encode(state, prompt, self.tokenizer),
        )
