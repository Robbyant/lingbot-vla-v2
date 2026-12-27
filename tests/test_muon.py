from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from lingbotvla.optim.muon import DistributedMuon


def _check_updates(mesh, shape, dim):
    generator = torch.Generator().manual_seed(612)

    def split_batch(tensor):
        return tensor.unbind() if len(shape) == 2 else (tensor,)

    # Keep the dense reference batched too: BF16 addmm and baddbmm can round differently.
    dense_shape = (2, *shape) if len(shape) == 2 else shape
    dense = torch.nn.Parameter(torch.randn(dense_shape, generator=generator))
    axes = dim if isinstance(dim, tuple) else (dim,) * len(split_batch(dense))

    def shards(tensor):
        assert len(split_batch(tensor)) == len(axes)
        return [distribute_tensor(p, mesh, [Shard(axis)]) for p, axis in zip(split_batch(tensor), axes)]

    sharded = [torch.nn.Parameter(p) for p in shards(dense.detach())]
    reference = DistributedMuon([dense], lr=0.1)
    optimizer = DistributedMuon(sharded, lr=0.1)

    for _ in range(2):
        dense.grad = torch.randn(dense_shape, generator=generator)
        for param, grad in zip(sharded, shards(dense.grad)):
            param.grad = grad
        reference.step()
        optimizer.step()
        momentum = reference.state[dense]["momentum_buffer"]
        for param, full, buffer in zip(sharded, split_batch(dense), split_batch(momentum)):
            torch.testing.assert_close(param.full_tensor(), full)
            torch.testing.assert_close(optimizer.state[param]["momentum_buffer"].full_tensor(), buffer)


def _run_muon(rank, world_size, init_method):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world_size, init_method=init_method, timeout=timedelta(seconds=30)
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        for shape, dim in [
            ((7, 8), 0),  # torch.chunk gives [3, 3, 1], not [3, 2, 2].
            ((8, 7), 1),
            ((7, 8), (0, 1)),  # Same global shape, incompatible local shapes.
            ((4, 8), 0),  # [2, 2, 0]
            ((1, 8), 0),  # More than one empty shard.
            ((6, 8), 0),
            ((5, 8), 0),
            ((2, 7, 8), 1),  # Expert matrices sharded along rows or columns.
            ((2, 8, 4), 2),
            ((7, 4, 8), 0),  # Complete experts stay local.
        ]:
            _check_updates(mesh, shape, dim)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_distributed_muon_matches_unsharded_updates(tmp_path):
    world_size = 3
    mp.spawn(_run_muon, args=(world_size, (tmp_path / "store").as_uri()), nprocs=world_size)
