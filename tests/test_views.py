"""The Molmo2 order-loss views (models/molmo2_views.py), without the model."""
import torch

from regain.models import molmo2_views as views


def test_view_frames():
    times = [0.0, 0.5, 1.0, 1.5]
    assert views.view_frames("drop", times, k=1) == ([0, 2, 3], [0.0, 1.0, 1.5])
    assert views.view_frames("reverse", times, perm=[3, 2, 1, 0]) == ([3, 2, 1, 0], times)
    assert views.view_frames("shuffle", times, perm=[2, 0, 3, 1]) == ([2, 0, 3, 1], times)


def test_edit_pooling_moves_whole_frames():
    pool = torch.arange(4 * 2 * 3).view(4 * 2, 3)                         # 4 frames, 2 tokens each, 6 patches per frame
    pool[pool % 5 == 0] = -1
    out = views.edit_pooling(pool, [2, 0], 4, 6)
    assert torch.equal(out[:2][out[:2] >= 0], pool[4:6][pool[4:6] >= 0] - 12)          # frame 2's rows moved to slot 0
    assert torch.equal(out[2:], torch.where(pool[:2] >= 0, pool[:2] + 6, pool[:2]))      # frame 0 moved to slot 1
