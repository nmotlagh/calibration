import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from calibration import HistogramBinning, histogram_binning_calibrate


@pytest.mark.parametrize("via_loader", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fit_and_lookup_share_right_closed_bins(via_loader, dtype):
    # A tie predicts class 0 at exactly 0.5. The adjacent bin has opposite accuracy.
    logits = torch.tensor([[0.0, 0.0], [2.0, 0.0]], dtype=dtype)
    labels = torch.tensor([0, 1])
    model = HistogramBinning(n_bins=2)
    if via_loader:
        model.histogram_binning(DataLoader(TensorDataset(logits, labels), batch_size=1))
    else:
        model.histogram_binning_from_logits(logits, labels)

    edge = logits.new_tensor(0.5)
    above = torch.nextafter(edge, logits.new_tensor(1.0))
    for query, expected in [(logits.new_tensor(0.0), 1), (edge, 1), (above, 0), (logits.new_tensor(1.0), 0)]:
        posterior, valid = model.get_posterior(query)
        assert valid == 1
        assert posterior.item() == expected
    output, flags, _ = model(logits)
    torch.testing.assert_close(output[:, 0], logits.new_tensor([1.0, 0.0]))
    assert flags.tolist() == [1.0, 1.0]


def test_nan_is_not_a_valid_posterior_query():
    model = HistogramBinning(n_bins=2)
    model.histogram_binning_from_logits(torch.zeros(1, 2), torch.zeros(1, dtype=torch.long))
    with pytest.raises(ValueError):
        model.get_posterior(torch.tensor(float("nan")))


def test_nonfinite_confidence_cannot_contaminate_last_bin():
    model = HistogramBinning(n_bins=2)
    model.histogram_binning_from_logits(torch.tensor([[1.0, 0.0]]), torch.tensor([0]))
    with pytest.raises(ValueError, match="finite"):
        model.histogram_binning_from_logits(torch.tensor([[float("nan"), 0.0]]), torch.tensor([0]))
    posterior, valid = model.get_posterior(torch.tensor(0.75))
    assert valid == 1 and posterior.item() == 1.0


def test_calibrate_shapes_and_ranges(logits_labels):
    logits, labels = logits_labels
    val_logits, test_logits = logits[:250], logits[250:]
    val_labels = labels[:250]

    sm_calib, valid_flag, preds = histogram_binning_calibrate(
        test_logits, val_logits, val_labels, n_bins=15
    )

    assert sm_calib.shape == test_logits.shape
    assert preds.shape == (test_logits.shape[0],)
    assert valid_flag.shape[0] == test_logits.shape[0]
    assert (sm_calib >= 0).all() and (sm_calib <= 1).all()


def test_predictions_match_uncalibrated_argmax(logits_labels):
    logits, labels = logits_labels
    val_logits, test_logits = logits[:250], logits[250:]
    val_labels = labels[:250]

    _, _, preds = histogram_binning_calibrate(
        test_logits, val_logits, val_labels, n_bins=15
    )
    assert torch.equal(preds, test_logits.argmax(dim=1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("n_correct", [0, 4, 5])
def test_saturated_predictions_preserve_fitted_posterior(dtype, n_classes, n_correct):
    val_logits = torch.zeros((5, n_classes), dtype=dtype)
    val_logits[:, 0] = 1000
    val_labels = torch.ones(5, dtype=torch.long)
    val_labels[:n_correct] = 0
    logits = (1000 * torch.eye(n_classes, dtype=dtype)).requires_grad_()
    original = logits.detach().clone()

    output, flags, preds = histogram_binning_calibrate(
        logits, val_logits, val_labels, n_bins=5
    )

    posterior = n_correct / 5
    expected = torch.full_like(output, (1 - posterior) / (n_classes - 1))
    expected.diagonal().fill_(posterior)
    torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(output.sum(1), torch.ones(n_classes, dtype=dtype))
    assert torch.isfinite(output).all()
    assert (output >= 0).all() and (output <= 1).all()
    assert torch.equal(flags, torch.ones_like(flags))
    assert torch.equal(preds, torch.arange(n_classes))
    assert torch.equal(logits.detach(), original)
    assert not output.requires_grad and output.grad_fn is None
    assert logits.grad is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_saturated_predictions_in_empty_bin_remain_unchanged(dtype):
    val_logits = torch.zeros((5, 3), dtype=dtype)
    val_labels = torch.zeros(5, dtype=torch.long)
    logits = 1000 * torch.eye(3, dtype=dtype)

    output, flags, preds = histogram_binning_calibrate(
        logits, val_logits, val_labels, n_bins=2
    )

    torch.testing.assert_close(output, torch.eye(3, dtype=dtype))
    assert torch.equal(flags, torch.zeros_like(flags))
    assert torch.equal(preds, torch.arange(3))


@pytest.mark.parametrize("dtype,tiny", [(torch.float32, 1e-30), (torch.float64, 1e-200)])
def test_positive_residual_mass_keeps_relative_weights(dtype, tiny):
    calibrator = HistogramBinning(n_bins=1)
    val_logits = torch.tensor([[1.0, 0.0, 0.0]] * 5, dtype=dtype)
    val_labels = torch.tensor([0, 0, 1, 1, 1])
    calibrator.histogram_binning_from_logits(val_logits, val_labels)
    sm = torch.tensor([[0.7, 0.1, 0.2], [1.0, tiny, 2 * tiny]], dtype=dtype)

    output, _, _ = calibrator.get_calibrated_softmax_vector(sm)

    expected = torch.tensor([[0.4, 0.2, 0.4]] * 2, dtype=dtype)
    torch.testing.assert_close(output, expected, atol=1e-6, rtol=1e-6)


def test_single_class_input_is_rejected():
    logits = torch.ones((2, 1))
    labels = torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError, match="at least two classes"):
        histogram_binning_calibrate(logits, logits, labels)
