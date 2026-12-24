"""CPU checks of the method's pieces: python -m pytest tests."""
import json
import random

import pytest
import torch
import torch.nn.functional as F

from regain.data import Captions, micro_batches
from regain.method.cka import debiased_cka, linear_cka, zdim
from regain.method.objective import AlignmentLoss, infonce_loss, kl_to_baseline
from regain.method.transforms import TRANSFORMS, transform_index
from regain.models.base import IGNORE_INDEX, Batch


def test_debiased_cka_identity_and_chance():
    torch.manual_seed(0)
    x = torch.randn(16, 256)
    assert float(debiased_cka(x, x)) == pytest.approx(1.0, abs=1e-5)
    pairs = [(torch.randn(16, 256), torch.randn(16, 128)) for _ in range(50)]
    unbiased = sum(float(debiased_cka(a, b)) for a, b in pairs) / len(pairs)
    biased = sum(float(linear_cka(a, b)) for a, b in pairs) / len(pairs)
    assert abs(unbiased) < 0.05 and biased > 0.5     # unrelated trajectories: ~0 debiased, high with the biased estimator


def test_debiased_cka_invariances():
    torch.manual_seed(0)
    x = torch.randn(12, 64)
    q, _ = torch.linalg.qr(torch.randn(64, 64))
    assert float(debiased_cka(x, x @ q * 3.0)) == pytest.approx(1.0, abs=1e-5)
    y = x[:, :32] + 0.5 * torch.randn(12, 32)
    assert float(debiased_cka(x + 50 * torch.randn(1, 64), y + 30)) == pytest.approx(float(debiased_cka(x, y)), abs=1e-4)


def test_static_clip_stays_finite():
    torch.manual_seed(0)
    other = zdim(torch.randn(12, 32))
    for scale in (1.0, 1e2, 1e4):
        static = (scale * torch.randn(1, 2048)).repeat(12, 1)
        z = zdim(static)
        assert torch.isfinite(z).all() and z.abs().max() < 0.01
        for x in (z, static, static + 1e-6 * scale * torch.randn(12, 2048)):
            for v in (debiased_cka(x, other), debiased_cka(other, x)):
                assert torch.isfinite(v).all() and abs(float(v)) < 0.01


def test_zdim_standardizes_each_dimension():
    torch.manual_seed(0)
    x = torch.randn(16, 64) * torch.logspace(-2, 3, 64) + 7.0
    z = zdim(x)
    assert z.mean(0).abs().max() < 1e-4
    sd = z.std(0)
    assert float(sd.max()) <= 1.0 and float(sd.max() / sd.median()) < 1.2
    assert float(sd[0]) < 0.1


def test_transforms_are_reindexings():
    rng = random.Random(0)
    for name in TRANSFORMS:
        for t in (6, 8, 16):
            p = transform_index(name, t, rng)
            assert sorted(p.tolist()) == list(range(t))
    assert transform_index("reverse", 4, rng).tolist() == [3, 2, 1, 0]
    assert all(transform_index("shuffle", 4, rng).tolist() != [0, 1, 2, 3] for _ in range(50))
    with pytest.raises(ValueError):
        transform_index("unknown", 4, rng)


def test_shuffle_draws_are_reproducible():
    """The order loss seeds one random.Random per (seed, step, rank, micro-batch): the same key gives the same negatives."""
    key = (42, 7, 0, 3)
    a = [transform_index("shuffle", 16, random.Random(hash(key))).tolist() for _ in range(2)]
    assert a[0] == a[1]


def test_infonce_loss_is_cross_entropy_on_cosines():
    torch.manual_seed(0)
    S, P = F.normalize(torch.randn(3, 8), dim=-1), F.normalize(torch.randn(3, 8), dim=-1)
    N = [F.normalize(torch.randn(3, 8), dim=-1) for _ in range(2)]
    loss, logits = infonce_loss(S, P, N, 0.1)
    for i in range(3):
        c = torch.tensor([S[i] @ P[i], S[i] @ N[0][i], S[i] @ N[1][i]]) / 0.1
        assert torch.allclose(logits[i], c, atol=1e-6)
    want = -torch.stack([torch.log_softmax(logits[i], 0)[0] for i in range(3)]).mean()
    assert float(loss) == pytest.approx(float(want), rel=1e-6)
    assert float(infonce_loss(S, S, [-S, -S], 0.1)[0]) < 1e-6


def test_kl_is_zero_for_identical_logits_and_masks_the_prompt():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 11)
    labels = torch.tensor([[IGNORE_INDEX] * 3 + [1, 2, 3], [IGNORE_INDEX] * 4 + [4, 5]])
    assert float(kl_to_baseline(logits, logits, labels)) == pytest.approx(0.0, abs=1e-6)
    other = logits.clone()
    other[:, :2] += 5.0                                   # positions that predict prompt tokens: ignored
    assert float(kl_to_baseline(logits, other, labels)) == pytest.approx(0.0, abs=1e-6)


def test_alignment_targets_calibrate_then_pull_from_both_sides(tmp_path):
    """Step 1 only measures; afterwards the loss |target - alignment| is nonzero on either side of the target."""
    from regain.config import load_config
    cfg = load_config().method
    align = AlignmentLoss(cfg, tmp_path)
    torch.manual_seed(0)
    t = torch.randn(12, 32)
    unrelated = {L: [(torch.randn(12, 48), t)] for L in align.layers}
    value, m = align(unrelated, unrelated, training=True)
    assert value is None and f"align_L{align.layers[0]}" in m
    align.finalize()
    saved = json.loads((tmp_path / "targets.json").read_text())
    assert saved["margin"] == 0.2 and set(map(int, saved["targets"])) == set(align.layers)
    for llm in (torch.cat([t, t], 1) @ torch.randn(64, 48), torch.randn(12, 48)):
        s = llm.clone().requires_grad_(True)
        value, _ = align({L: [(s, t)] for L in align.layers}, unrelated, training=True)
        assert float(value.detach()) > 0.05
        value.backward()
        assert s.grad is not None and s.grad.abs().sum() > 0
    assert AlignmentLoss(cfg, tmp_path).targets is not None          # a resumed run reads the saved targets


def test_trajectories_average_each_frame(tmp_path):
    from types import SimpleNamespace
    from regain.config import load_config
    x, v = torch.randn(8, 5, 16), torch.randn(8, 5, 12)
    model = SimpleNamespace(visual_tokens=lambda out, batch, L, i: x)
    out, batch = SimpleNamespace(vision_feats=[v]), type("B", (), {"steps": [8], "__len__": lambda self: 1})()
    align = AlignmentLoss(load_config().method, tmp_path)
    llm, vision = align.trajectories(model, out, batch)[align.layers[0]][0]
    assert torch.allclose(llm, zdim(x.mean(1))) and torch.allclose(vision, zdim(v.mean(1)))


def test_micro_batches_shard_and_resume():
    a = micro_batches(103, micro=4, rank=0, world=2, seed=1, epoch=0)
    b = micro_batches(103, micro=4, rank=1, world=2, seed=1, epoch=0)
    assert len(a) == len(b) == 12 and not set(sum(a, [])) & set(sum(b, []))
    assert micro_batches(103, 4, 0, 2, 1, 0) == a
    assert micro_batches(103, 4, 0, 2, 1, 1) != a


def test_final_token_position_without_caption_labels():
    labels = torch.tensor([[IGNORE_INDEX] * 3 + [7, 8], [IGNORE_INDEX] * 5])
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]])
    b = Batch(inputs={"attention_mask": mask}, labels=labels, video_mask=mask.bool(), steps=[8, 8], videos=["a", "b"])
    assert b.final_token_positions() == [2, 3]


def test_captions_file_formats_and_missing(tmp_path):
    class Tok:
        def encode(self, text, add_special_tokens=False):
            return [len(w) for w in text.split()]
    f = tmp_path / "caps.json"
    f.write_text(json.dumps({"a": {"text": "x y", "ids": [5, 6, 99]}, "b": "hello big world"}))
    clips = [{"id": "a", "path": "/a"}, {"id": "b", "path": "/b"}, {"id": "c", "path": "/c"}]
    cap = Captions(str(f), clips, Tok(), max_tokens=100, end_id=99)
    assert cap("/a") == [5, 6, 99] and cap("/b") == [5, 3, 5, 99] and cap("/c") is None and cap.missing == 1
    with pytest.raises(FileNotFoundError):
        Captions(str(tmp_path / "none.json"), clips, Tok(), 100, 99)
