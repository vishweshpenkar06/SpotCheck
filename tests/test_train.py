import numpy as np
import torch
from PIL import Image

from spotcheck.train.augment import make_augment
from spotcheck.train.losses import ArcFaceHead
from spotcheck.train.sampler import PKSampler


def test_arcface_shapes_and_gradients():
    torch.manual_seed(0)
    head = ArcFaceHead(8, 5, margin=0.3, scale=30.0)
    x = torch.randn(4, 8, requires_grad=True)
    y = torch.tensor([0, 1, 2, 3])
    logits = head(x, y)
    assert logits.shape == (4, 5)
    assert torch.isfinite(logits).all()
    loss = head.loss(x, y)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert head.weight.grad is not None
    # margin changes only target-class cosines relative to margin=0
    head0 = ArcFaceHead(8, 5, margin=0.0, scale=30.0)
    head0.weight.data.copy_(head.weight.data)
    logits0 = head0(x.detach(), y)
    diff = (logits - logits0).abs().sum(dim=1)
    assert (diff > 1e-4).all()


def test_pk_sampler_batch_structure():
    labels = ["a"] * 5 + ["b"] * 1 + ["c"] * 3 + ["d"] * 2 + ["e"] * 4
    s = PKSampler(labels, P=2, K=3, seed=1)
    batches = list(s)
    assert len(batches) == 2  # 5 identities -> 2 full batches of P=2
    for b in batches:
        assert len(b) == 6
        ids = [labels[i] for i in b]
        uniq = set(ids)
        assert len(uniq) == 2
        for u in uniq:
            assert ids.count(u) == 3  # replacement when fewer than K available
    # determinism with same seed
    assert list(PKSampler(labels, P=2, K=3, seed=1)) == batches


def test_sampler_without_replacement():
    labels = ["a"] * 5 + ["b"] * 5
    s = PKSampler(labels, P=2, K=3, seed=3)
    b = list(s)[0]
    for ident in ["a", "b"]:
        got = [labels[i] for i in b if labels[i] == ident]
        assert len(got) == 3 and len(set([i for i in b if labels[i] == ident])) == 3


def test_augment_output():
    im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    for kind in ["no_aug", "degrade_aug"]:
        aug = make_augment(kind, seed=0)
        t = aug(im)
        assert tuple(t.shape) == (3, 224, 224)
        assert torch.isfinite(t).all()


def test_no_flip_in_augment():
    # left half bright, right half dark: RandomResizedCrop/rotation cannot swap halves completely;
    # mean of left third should remain > mean of right third on average across draws.
    arr = np.zeros((200, 200, 3), dtype=np.uint8)
    arr[:, :100] = 220
    im = Image.fromarray(arr)
    aug = make_augment("no_aug", seed=0)
    wins = 0
    for _ in range(10):
        t = aug(im)
        if t[:, :, :112].mean() > t[:, :, 112:].mean():
            wins += 1
    assert wins >= 9
