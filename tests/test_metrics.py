import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from calibration import ECE, PerClassECE, compute_ece


def test_ece_confident_correct_is_near_zero(confident_correct):
    logits, labels = confident_correct
    ece = compute_ece(logits, labels)
    assert ece.item() < 1e-3


def test_ece_confident_wrong_is_near_one(confident_wrong):
    logits, labels = confident_wrong
    ece = compute_ece(logits, labels)
    assert ece.item() > 0.99


def test_ece_in_unit_interval(logits_labels):
    logits, labels = logits_labels
    ece = compute_ece(logits, labels)
    assert 0.0 <= ece.item() <= 1.0


def test_ece_softmax_input_matches_logits_path(logits_labels):
    logits, labels = logits_labels
    module = ECE(n_bins=15)
    from_logits = module(logits, labels)
    from_softmax = module(torch.softmax(logits, dim=1), labels, sm=True)
    assert torch.allclose(from_logits, from_softmax, atol=1e-6)


def test_ece_compute_ece_with_model_and_loader(logits_labels):
    logits, labels = logits_labels
    loader = DataLoader(TensorDataset(logits, labels), batch_size=64)
    module = ECE(n_bins=15)
    from_loader = module.compute_ece(nn.Identity(), loader)
    direct = module(logits, labels)
    assert torch.allclose(from_loader, direct, atol=1e-6)


def test_per_class_ece_shape_and_range(logits_labels):
    logits, labels = logits_labels
    per_class = PerClassECE(n_bins=15)(logits, labels)
    assert per_class.shape == (logits.shape[1],)
    assert (per_class >= 0).all() and (per_class <= 1).all()


def test_per_class_ece_confident_correct_is_near_zero(confident_correct):
    logits, labels = confident_correct
    per_class = PerClassECE(n_bins=15)(logits, labels)
    assert per_class.max().item() < 1e-3


@pytest.mark.parametrize("metric_type", [ECE, PerClassECE])
def test_reliability_bins_count_boundary_examples_once(metric_type):
    probabilities = torch.tensor([[0.5, 0.5], [0.75, 0.25]])
    labels = torch.tensor([0, 1])
    metric = metric_type(n_bins=2)

    ece = metric(probabilities, labels, sm=True)
    if isinstance(metric, PerClassECE):
        precision, counts = metric.get_full_range_bin_precision(0)
    else:
        precision, counts = metric.get_full_range_bin_precision()

    torch.testing.assert_close(counts, torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(precision, torch.tensor([1.0, 0.0]))
    assert counts.sum().item() == labels.numel()
    torch.testing.assert_close(ece[0], torch.tensor(0.625))
