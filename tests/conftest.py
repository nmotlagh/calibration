"""Shared fixtures: synthetic logits with a known accuracy/confidence profile."""

import pytest
import torch

N_SAMPLES = 500
N_CLASSES = 4


@pytest.fixture()
def logits_labels():
    """Random logits and labels with a fixed seed (mixed correct/incorrect)."""
    gen = torch.Generator().manual_seed(0)
    logits = torch.randn(N_SAMPLES, N_CLASSES, generator=gen) * 3.0
    labels = torch.randint(0, N_CLASSES, (N_SAMPLES,), generator=gen)
    return logits, labels


@pytest.fixture()
def confident_correct():
    """Logits that are near-certain and always correct (ECE should be ~0)."""
    labels = torch.arange(N_SAMPLES) % N_CLASSES
    logits = torch.full((N_SAMPLES, N_CLASSES), -20.0)
    logits[torch.arange(N_SAMPLES), labels] = 20.0
    return logits, labels


@pytest.fixture()
def confident_wrong():
    """Logits that are near-certain and always wrong (ECE should be ~1)."""
    labels = torch.arange(N_SAMPLES) % N_CLASSES
    wrong = (labels + 1) % N_CLASSES
    logits = torch.full((N_SAMPLES, N_CLASSES), -20.0)
    logits[torch.arange(N_SAMPLES), wrong] = 20.0
    return logits, labels
