import io
import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from calibration import (
    ModelWithTemperature,
    compute_ece,
    find_temperature,
    temperature_scale,
)

GRID = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]


@pytest.mark.parametrize("per_class", [False, True])
@pytest.mark.parametrize("correct, expected", [(True, 0.5), (False, 2.0)])
def test_default_grid_matches_functional_search(per_class, correct, expected):
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    labels = torch.tensor([0, 1] if correct else [1, 0])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=1)
    wrapper = ModelWithTemperature(strategy="grid", per_class=per_class)
    result = wrapper.set_temperature(loader)
    torch.testing.assert_close(result, torch.full_like(result, expected))
    torch.testing.assert_close(result, find_temperature(logits, labels, per_class=per_class))
    # An explicit identity-only search still opts out of calibration.
    torch.testing.assert_close(wrapper.set_temperature(loader, t_vals=[1.0]), torch.ones_like(result))


def test_temperature_scale_divides_logits(logits_labels):
    logits, _ = logits_labels
    scaled = temperature_scale(logits, 2.0)
    assert torch.allclose(scaled, logits / 2.0)


def test_find_temperature_grid_returns_grid_value(logits_labels):
    logits, labels = logits_labels
    temp = find_temperature(logits, labels, strategy="grid", t_vals=GRID)
    assert any(abs(temp.item() - t) < 1e-6 for t in GRID)


def test_grid_search_does_not_increase_ece(logits_labels):
    logits, labels = logits_labels
    before = compute_ece(logits, labels)
    temp = find_temperature(logits, labels, strategy="grid", t_vals=GRID)
    after = compute_ece(temperature_scale(logits, temp), labels)
    # 1.0 is in the grid, so the chosen temperature can never be worse.
    assert after.item() <= before.item() + 1e-6


def test_per_class_temperature_is_finite_and_positive(logits_labels):
    logits, labels = logits_labels
    temp = find_temperature(
        logits, labels, strategy="grid", per_class=True, t_vals=GRID
    )
    assert torch.isfinite(temp).all()
    assert (temp > 0).all()


def test_model_wrapper_set_temperature(logits_labels):
    logits, labels = logits_labels
    loader = DataLoader(TensorDataset(logits, labels), batch_size=64)
    wrapper = ModelWithTemperature(
        model=nn.Identity(), n_bins=15, strategy="grid", device="cpu"
    )
    temp = wrapper.set_temperature(loader, t_vals=GRID)
    assert torch.isfinite(torch.as_tensor(temp)).all()
    out = wrapper(logits)
    assert out.shape == logits.shape


@pytest.mark.parametrize("per_class", [False, True])
def test_learned_temperature_matches_analytic_optimum(per_class):
    logits = torch.tensor([[2.0, 0.0]] * 5)
    labels = torch.tensor([0, 0, 0, 0, 1])

    temperature = find_temperature(
        logits, labels, strategy="learn", per_class=per_class,
        lrs=[1.0], num_iters=[50],
    )

    # Confidence 4/5 is optimal for these identical, 80%-accurate predictions.
    expected_temperature = torch.tensor(2.0 / math.log(4.0))
    torch.testing.assert_close(temperature[0], expected_temperature, atol=1e-4, rtol=1e-3)
    if per_class:
        assert temperature[1].item() == 1.0  # No examples predict class 1.

    # Every example predicts class 0, so its temperature applies to every row.
    scaled_logits = temperature_scale(logits, temperature[0])
    before_nll = nn.functional.cross_entropy(logits, labels)
    after_nll = nn.functional.cross_entropy(scaled_logits, labels)
    optimal_nll = -(0.8 * math.log(0.8) + 0.2 * math.log(0.2))
    assert after_nll < before_nll
    assert abs(after_nll.item() - optimal_nll) < 1e-5


@pytest.mark.parametrize("per_class", [False, True])
def test_fitted_temperature_survives_save_load(per_class):
    logits = torch.tensor([[2.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
    labels = torch.tensor([0, 1, 1, 1])
    loader = DataLoader(TensorDataset(logits, labels), batch_size=4)
    fitted = ModelWithTemperature(strategy="grid", per_class=per_class)
    temperature = fitted.set_temperature(loader, t_vals=[1.0, 4.0])
    if per_class:
        assert temperature[0] != temperature[1]
    query = torch.tensor([[4.0, 2.0], [2.0, 4.0]])
    expected = fitted(query)

    checkpoint = io.BytesIO()
    torch.save(fitted.state_dict(), checkpoint)
    checkpoint.seek(0)
    restored = ModelWithTemperature(strategy="grid", per_class=per_class)
    restored.load_state_dict(torch.load(checkpoint))

    torch.testing.assert_close(restored(query), expected)
    torch.testing.assert_close(restored.temperature, temperature)


def test_per_class_function_matches_wrapper_without_changing_predictions():
    logits = torch.tensor([[2.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
    labels = torch.tensor([0, 1, 1, 1])
    temperature = find_temperature(logits, labels, per_class=True, t_vals=[1.0, 4.0])
    assert temperature[0] != temperature[1]
    wrapper = ModelWithTemperature(strategy="grid", per_class=True)
    wrapper.set_temperature(DataLoader(TensorDataset(logits, labels), batch_size=4), t_vals=[1.0, 4.0])
    query = torch.tensor([[4.0, 2.0], [2.0, 4.0]])

    output = temperature_scale(query, temperature, per_class=True)

    torch.testing.assert_close(output, wrapper(query))
    assert torch.equal(output.argmax(dim=1), query.argmax(dim=1))
    with pytest.raises(ValueError, match="scalar unless per_class=True"):
        temperature_scale(query, temperature)
