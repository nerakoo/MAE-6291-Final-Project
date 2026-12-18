"""π0.5 model, two-view observation and action sampling."""

import torch
from safetensors.torch import load_model

from .inputs import HORIZON, Droid, condition


def load_policy(checkpoint, device):
    from openpi.models.pi0_config import Pi0Config
    from openpi.models.tokenizer import PaligemmaTokenizer
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch

    config = Pi0Config(
        pi05=True, action_horizon=HORIZON, action_dim=32, max_token_len=200, dtype="float32"
    )
    model = PI0Pytorch(config)
    model.paligemma_with_expert.paligemma.tie_weights()
    load_model(model, str(checkpoint / "model.safetensors"), strict=True)
    return model.to(device), Droid(checkpoint), PaligemmaTokenizer(config.max_token_len)


def observation(batch, device):
    from openpi.models.model import Observation

    def image(key):
        return batch[key].to(device).permute(0, 3, 1, 2).float() / 127.5 - 1

    external = image("external")
    valid = torch.ones(len(external), dtype=torch.bool, device=device)
    return Observation(
        images={
            "base_0_rgb": external,
            "left_wrist_0_rgb": image("wrist"),
            "right_wrist_0_rgb": torch.full_like(external, -1),
        },
        image_masks={"base_0_rgb": valid, "left_wrist_0_rgb": valid, "right_wrist_0_rgb": ~valid},
        state=batch["state"].to(device),
        tokenized_prompt=batch["tokens"].to(device),
        tokenized_prompt_mask=batch["mask"].to(device),
    )


class Policy:
    """Translate one fresh simulator observation into 15 absolute controls."""

    def __init__(self, checkpoint, mode, device="cuda"):
        self.device, self.mode = device, mode
        self.model, self.stats, self.tokenizer = load_policy(checkpoint, device)
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, frame, step, instruction):
        camera, prompt = condition(self.mode, step, instruction, frame)
        state = frame["state"].astype("float32")
        inputs = self.stats.encode(state, prompt, self.tokenizer)
        inputs.update(external=frame[camera], wrist=frame["wrist_image"])
        batch = {k: torch.as_tensor(v).unsqueeze(0) for k, v in inputs.items()}
        obs = observation(batch, self.device)
        chunk = self.model.sample_actions(self.device, obs, num_steps=10)
        return self.stats.decode(state, chunk[0].float().cpu().numpy())
