import unittest
from types import SimpleNamespace

import numpy as np
import torch

from scripts.open_loop_eval import prepare_eval_observation


class TestOpenLoopEval(unittest.TestCase):
    def test_image_and_video_cameras_keep_the_same_pixels(self):
        transform = SimpleNamespace(
            org_features={"images": ["image", "video"], "actions": [], "states": []},
            disabled_image_features=False,
            apply=lambda item: item,
            unapply=lambda item: item,
        )
        policy = SimpleNamespace(vla=SimpleNamespace(feature_transform=transform))
        rgb = torch.tensor([[[0, 64]], [[128, 192]], [[240, 255]]], dtype=torch.uint8)
        traj = {"image": rgb.float() / 255, "video": rgb}

        observation, _ = prepare_eval_observation(policy, traj)

        expected = rgb.permute(1, 2, 0).numpy()
        for key in ("image", "video"):
            with self.subTest(camera=key):
                self.assertEqual(observation[key].dtype, np.uint8)
                np.testing.assert_array_equal(observation[key], expected)
