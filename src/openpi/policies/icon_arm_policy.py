import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model

# [x, y, z (mm), rotvec (rad), gripper (raw xarm units)] -- see
# scripts/hardware/convert_hw_to_lerobot.py for the full unit contract.
ICON_ARM_DIM = 7


def make_icon_arm_example() -> dict:
    """Creates a random input example for the ICON xArm policy."""
    return {
        "observation/state": np.random.rand(ICON_ARM_DIM),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "pick up the red apple and place it in the black bin",
    }


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class IconArmInputs(transforms.DataTransformFn):
    """Maps the ICON xArm dataset / inference observation into model inputs.

    Two cameras: ``camera_top`` (third-person, mounted high and to the left) and
    ``camera_wrist``. There is no second wrist camera, so the right wrist slot is
    zero-padded and masked, exactly as in the Libero transform.
    """

    model_type: _model.ModelType

    def __call__(self, data: dict) -> dict:
        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])

        inputs = {
            "state": data["observation/state"],
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": np.zeros_like(base_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if self.model_type == _model.ModelType.PI0_FAST else np.False_,
            },
        }

        if "actions" in data:
            inputs["actions"] = data["actions"]
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclasses.dataclass(frozen=True)
class IconArmOutputs(transforms.DataTransformFn):
    """Strips the model's action padding back down to the arm's 7 dimensions."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, :ICON_ARM_DIM])}
