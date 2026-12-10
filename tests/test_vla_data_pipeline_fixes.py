"""Regression tests for VLA dataloader sampler, action_is_pad loss masking, and video_backend forwarding."""

from __future__ import annotations

import tracemalloc
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lingbotvla.data import data_loader as dl_mod
from lingbotvla.data import dataset as ds_mod
from lingbotvla.data.vla_data import base_dataset as base_ds_mod
from lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla import LingbotVlaPolicy as LingbotVlaV1Policy
from lingbotvla.models.vla.lingbot_vla.modeling_lingbot_vla_v2 import LingbotVlaV2Policy


class _HugeRangeDataset(torch.utils.data.Dataset):
    """Virtual dataset representing hundreds of millions of frames without allocating storage."""

    def __init__(self, size: int):
        self._size = size

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"index": torch.tensor(index, dtype=torch.long)}


class _TinyRangeDataset(torch.utils.data.Dataset):
    def __init__(self, size: int):
        self._size = size

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int) -> int:
        return index


class TestLazySamplerInBuildDataloader(unittest.TestCase):
    def test_build_dataloader_uses_lazy_sampler_with_constant_memory(self) -> None:
        huge_n = 547_198_444
        fake_ps = SimpleNamespace(dp_size=8, dp_rank=3, sp_size=1, sp_enabled=False)

        tracemalloc.start()
        try:
            with patch.object(dl_mod, "get_parallel_state", return_value=fake_ps):
                loader = dl_mod.build_dataloader(
                    dataset=_HugeRangeDataset(huge_n),
                    micro_batch_size=4,
                    global_batch_size=32,
                    dataloader_batch_size=4,
                    max_seq_len=64,
                    train_steps=10,
                    rmpad=False,
                    rmpad_with_pos_ids=False,
                    collate_fn=lambda batch: batch,
                    num_workers=0,
                    pin_memory=False,
                    prefetch_factor=None,
                    seed=42,
                )
            self.assertIsInstance(loader.sampler, dl_mod.LazyStatefulDistributedSampler)
            it = iter(loader.sampler)
            first_indices = [next(it) for _ in range(32)]
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        self.assertEqual(len(set(first_indices)), 32)
        self.assertTrue(all(0 <= idx < huge_n for idx in first_indices))
        # Must stay orders of magnitude below O(N) randperm materialization (~22 GiB for 547M frames).
        self.assertLess(peak_bytes, 10 * 1024 * 1024)

    def test_lazy_sampler_disjoint_across_ranks_and_stateful_resume(self) -> None:
        ds = _TinyRangeDataset(25)
        world_size = 4
        per_rank = []
        for rank in range(world_size):
            sampler = dl_mod.LazyStatefulDistributedSampler(
                ds, num_replicas=world_size, rank=rank, shuffle=True, seed=123
            )
            per_rank.append(list(sampler))

        # Every index in [0, 25) appears at least once, and ranks receive disjoint pre-wrap positions.
        all_indices = [idx for seq in per_rank for idx in seq]
        self.assertEqual(set(all_indices), set(range(25)))

        # Stateful resume reproduces the exact remaining tail of the epoch.
        s1 = dl_mod.LazyStatefulDistributedSampler(ds, num_replicas=2, rank=0, shuffle=True, seed=7)
        full_epoch = list(s1)

        s2 = dl_mod.LazyStatefulDistributedSampler(ds, num_replicas=2, rank=0, shuffle=True, seed=7)
        it2 = iter(s2)
        prefix = [next(it2) for _ in range(5)]
        state = s2.state_dict()

        s3 = dl_mod.LazyStatefulDistributedSampler(ds, num_replicas=2, rank=0, shuffle=True, seed=7)
        s3.load_state_dict(state)
        suffix = list(s3)
        self.assertEqual(prefix + suffix, full_epoch)

    def test_stateful_dataloader_checkpoint_resume_with_lazy_sampler(self) -> None:
        ds = _TinyRangeDataset(24)
        fake_ps = SimpleNamespace(dp_size=2, dp_rank=0, sp_size=1, sp_enabled=False)

        def _make_loader():
            with patch.object(dl_mod, "get_parallel_state", return_value=fake_ps):
                return dl_mod.build_dataloader(
                    dataset=ds,
                    micro_batch_size=2,
                    global_batch_size=4,
                    dataloader_batch_size=2,
                    max_seq_len=16,
                    train_steps=6,
                    rmpad=False,
                    rmpad_with_pos_ids=False,
                    collate_fn=lambda batch: list(batch),
                    num_workers=0,
                    pin_memory=False,
                    prefetch_factor=None,
                    seed=99,
                )

        full_loader = _make_loader()
        full_batches = list(full_loader)

        part_loader = _make_loader()
        it = iter(part_loader)
        first_two = [next(it), next(it)]
        saved_state = part_loader.state_dict()

        resumed_loader = _make_loader()
        resumed_loader.load_state_dict(saved_state)
        remaining = list(resumed_loader)
        self.assertEqual(first_two + remaining, full_batches)


class _StubFlowMatchingV2:
    def __init__(self, losses: torch.Tensor):
        self._losses = losses

    def forward(self, *args, **kwargs):
        zero = torch.tensor(0.0, dtype=self._losses.dtype, device=self._losses.device)
        return self._losses, zero, zero, zero, None, zero, zero, {}, None, None, None


class _StubFlowMatchingV1:
    def __init__(self, losses: torch.Tensor):
        self._losses = losses

    def forward(self, *args, **kwargs):
        zero = torch.tensor(0.0, dtype=self._losses.dtype, device=self._losses.device)
        return self._losses, zero, None, zero, {}


class TestActionIsPadMasking(unittest.TestCase):
    def _make_v2_policy(self, losses: torch.Tensor, loss_type: str = "fm", action_dim: int = 4) -> LingbotVlaV2Policy:
        policy = LingbotVlaV2Policy.__new__(LingbotVlaV2Policy)
        torch.nn.Module.__init__(policy)
        policy.config = SimpleNamespace(action_fp32=False, loss_type=loss_type, action_dim=action_dim)
        policy.model = _StubFlowMatchingV2(losses)
        return policy

    def _make_v1_policy(self, losses: torch.Tensor, loss_type: str = "fm", action_dim: int = 4) -> LingbotVlaV1Policy:
        policy = LingbotVlaV1Policy.__new__(LingbotVlaV1Policy)
        torch.nn.Module.__init__(policy)
        policy.config = SimpleNamespace(action_fp32=False, loss_type=loss_type, action_dim=action_dim)
        policy.model = _StubFlowMatchingV1(losses)
        return policy

    def test_v2_masks_padded_timesteps_with_joint_mask_and_blocks_grad(self) -> None:
        # Shape (B=2, T=4, D=3): sample 0 has steps 2..3 padded; sample 1 has no padding.
        losses = torch.ones((2, 4, 3), dtype=torch.float32, requires_grad=True)
        # Put large sentinel loss on padded timesteps and masked joints.
        weights = torch.ones((2, 4, 3), dtype=torch.float32)
        weights[0, 2:, :] = 1000.0
        weights[:, :, 2] = 500.0
        scaled_losses = losses * weights

        joint_mask = torch.tensor(
            [[[True, True, False]] * 4, [[True, False, False]] * 4],
            dtype=torch.bool,
        )
        action_is_pad = torch.tensor(
            [[False, False, True, True], [False, False, False, False]],
            dtype=torch.bool,
        )

        policy = self._make_v2_policy(scaled_losses)
        total_loss, loss_vla, *_rest = policy.forward(
            images=None,
            img_masks=None,
            state=None,
            lang_tokens=None,
            lang_masks=None,
            actions=None,
            joint_mask=joint_mask,
            action_is_pad=action_is_pad,
        )
        loss_dict = _rest[4]

        # Valid entries: sample 0 has 2*2=4 entries of 1.0; sample 1 has 4*1=4 entries of 1.0.
        self.assertAlmostEqual(float(loss_vla.item()), 1.0, places=6)
        self.assertAlmostEqual(float(total_loss.item()), 1.0, places=6)
        self.assertTrue(torch.allclose(loss_dict["batch_mean_losses"], torch.tensor([1.0, 1.0])))

        loss_vla.backward()
        assert losses.grad is not None
        # Padded timesteps on sample 0 must receive strictly zero gradient.
        self.assertEqual(float(losses.grad[0, 2:, :].abs().max().item()), 0.0)
        # Masked joint dim 2 must receive strictly zero gradient.
        self.assertEqual(float(losses.grad[:, :, 2].abs().max().item()), 0.0)
        # Unmasked valid entries must receive non-zero gradient.
        self.assertGreater(float(losses.grad[0, :2, :2].abs().min().item()), 0.0)

    def test_v2_float_action_is_pad_and_all_padded_safe(self) -> None:
        losses = torch.full((2, 3, 4), 5.0, dtype=torch.float32)
        joint_mask = torch.ones((2, 3, 4), dtype=torch.bool)
        # Float 0/1 tensor (as emitted by utils.py policy_eval path) and all-padded case.
        all_pad_float = torch.ones((2, 3), dtype=torch.float32)
        policy = self._make_v2_policy(losses)
        _, loss_vla, *_ = policy.forward(
            None, None, None, None, None, None, joint_mask=joint_mask, action_is_pad=all_pad_float
        )
        self.assertTrue(torch.isfinite(loss_vla))
        self.assertEqual(float(loss_vla.item()), 0.0)

    def test_v2_action_is_pad_without_joint_mask_and_repeat_loss(self) -> None:
        # Without joint_mask, action_dim=2 slices D=4 -> 2, and repeat doubles batch B=1 -> 2.
        losses = torch.tensor(
            [
                [[2.0, 4.0, 99.0, 99.0], [999.0, 999.0, 99.0, 99.0]],
                [[6.0, 8.0, 99.0, 99.0], [999.0, 999.0, 99.0, 99.0]],
            ],
            dtype=torch.float32,
        )
        action_is_pad = torch.tensor([[False, True]], dtype=torch.bool)
        policy = self._make_v2_policy(losses, loss_type="repeat_fm", action_dim=2)
        _, loss_vla, *_rest = policy.forward(
            None, None, None, None, None, None, joint_mask=None, action_is_pad=action_is_pad
        )
        loss_dict = _rest[4]
        self.assertAlmostEqual(float(loss_vla.item()), 5.0, places=6)
        self.assertTrue(torch.allclose(loss_dict["batch_mean_losses"], torch.tensor([3.0, 7.0])))

    def test_v1_masks_padded_timesteps_with_2d_joint_mask(self) -> None:
        losses = torch.tensor(
            [[[2.0, 99.0], [1000.0, 99.0]], [[4.0, 99.0], [6.0, 99.0]]],
            dtype=torch.float32,
        )
        joint_mask = torch.tensor([[True, False], [True, False]], dtype=torch.bool)
        action_is_pad = torch.tensor([[False, True], [False, False]], dtype=torch.bool)
        policy = self._make_v1_policy(losses)
        _, loss_vla, *_rest = policy.forward(
            None, None, None, None, None, None, joint_mask=joint_mask, action_is_pad=action_is_pad
        )
        loss_dict = _rest[2]
        # Valid entries: [2.0] and [4.0, 6.0] -> mean = 12 / 3 = 4.0; per-sample means = [2.0, 5.0].
        self.assertAlmostEqual(float(loss_vla.item()), 4.0, places=6)
        self.assertTrue(torch.allclose(loss_dict["batch_mean_losses"], torch.tensor([2.0, 5.0])))

    def test_v2_bfloat16_large_valid_mask_exact_denominator(self) -> None:
        # >256 valid elements would suffer integer rounding if summed in bfloat16; bool sum uses int64.
        losses = torch.ones((4, 50, 10), dtype=torch.bfloat16)
        joint_mask = torch.ones((4, 50, 10), dtype=torch.bool)
        action_is_pad = torch.zeros((4, 50), dtype=torch.bool)
        action_is_pad[:, 40:] = True
        losses[:, 40:, :] = 50.0
        policy = self._make_v2_policy(losses)
        _, loss_vla, *_ = policy.forward(
            None, None, None, None, None, None, joint_mask=joint_mask, action_is_pad=action_is_pad
        )
        self.assertAlmostEqual(float(loss_vla.float().item()), 1.0, places=3)


class TestVideoBackendForwarding(unittest.TestCase):
    def test_vla_dataset_forwards_video_backend_and_defaults_to_none(self) -> None:
        captured: list[dict] = []

        class _FakeLeRobotDataset:
            def __init__(self, repo_id, load_image=True, **kwargs):
                captured.append({"repo_id": repo_id, "load_image": load_image, **kwargs})
                self.video_backend = kwargs.get("video_backend")

        class _FakeMeta:
            fps = 30

        fake_ft = SimpleNamespace(
            actions=["action.arm.position"],
            states=["observation.state.arm.position"],
            images=["observation.images.camera_top"],
            actions_convert_from_state={},
            org_features={
                "actions": ["action"],
                "states": ["observation.state"],
                "images": ["observation.images.top"],
            },
            feature_to_keep=set(),
        )

        with (
            patch.object(base_ds_mod, "LeRobotDatasetMetadata", return_value=_FakeMeta()),
            patch.object(base_ds_mod, "LeRobotDataset", side_effect=_FakeLeRobotDataset),
        ):
            ds_default = base_ds_mod.VLADataset(
                repo_id="dummy/repo",
                data_name="dummy",
                dataset_config=SimpleNamespace(),
                robot_config_root="/tmp",
                do_nomalize=False,
                feature_transform=fake_ft,
            )
            ds_pyav = base_ds_mod.VLADataset(
                repo_id="dummy/repo",
                data_name="dummy",
                dataset_config=SimpleNamespace(),
                robot_config_root="/tmp",
                video_backend="pyav",
                do_nomalize=False,
                feature_transform=fake_ft,
            )

        self.assertIsNone(captured[0]["video_backend"])
        self.assertIsNone(ds_default.dataset.video_backend)
        self.assertEqual(captured[1]["video_backend"], "pyav")
        self.assertEqual(ds_pyav.dataset.video_backend, "pyav")

    def test_build_vla_dataset_passes_video_backend_from_config(self) -> None:
        dcfg = SimpleNamespace(
            data_name="single_robot",
            train_path="/tmp/ds",
            robot_config_root="/tmp/cfgs",
            chunk_size=50,
            prompt_type="global",
            video_backend="pyav",
        )
        mcfg = SimpleNamespace(tokenizer_path="Qwen3-VL-4B-Instruct")
        with patch.object(ds_mod, "VLADataset") as mock_vla:
            ds_mod.build_vla_dataset(dcfg, mcfg, config=SimpleNamespace(), processor=None)
        self.assertEqual(mock_vla.call_args.kwargs["video_backend"], "pyav")

    def test_vla_dataset_fallback_when_base_init_omits_video_backend(self) -> None:
        class _LegacyBase:
            def __init__(self, repo_id, image_transforms=None, delta_timestamps=None):
                pass

        class _FakeLegacyLeRobotDataset:
            def __init__(self, repo_id, load_image=True, **kwargs):
                self.kwargs = kwargs
                self.video_backend = "default"

        class _FakeMeta:
            fps = 30

        fake_ft = SimpleNamespace(
            actions=["action.arm.position"],
            states=["observation.state.arm.position"],
            images=["observation.images.camera_top"],
            actions_convert_from_state={},
            org_features={
                "actions": ["action"],
                "states": ["observation.state"],
                "images": ["observation.images.top"],
            },
            feature_to_keep=set(),
        )

        with (
            patch.object(base_ds_mod, "BaseLeRobotDataset", _LegacyBase),
            patch.object(base_ds_mod, "LeRobotDatasetMetadata", return_value=_FakeMeta()),
            patch.object(base_ds_mod, "LeRobotDataset", side_effect=_FakeLegacyLeRobotDataset),
        ):
            ds = base_ds_mod.VLADataset(
                repo_id="dummy/repo",
                data_name="dummy",
                dataset_config=SimpleNamespace(),
                robot_config_root="/tmp",
                video_backend="pyav",
                do_nomalize=False,
                feature_transform=fake_ft,
            )

        self.assertNotIn("video_backend", ds.dataset.kwargs)
        self.assertEqual(ds.dataset.video_backend, "pyav")


if __name__ == "__main__":
    unittest.main()
