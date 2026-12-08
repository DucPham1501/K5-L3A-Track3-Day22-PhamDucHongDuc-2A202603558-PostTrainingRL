import pytest

from submission.stretch.dr_grpo import dr_grpo_loss
from submission.stretch.json_verifier import verify_net_quantity


@pytest.mark.parametrize(("text", "answer"), [
    ('{"net_quantity": -12}', "-12"),
    ('\n { "net_quantity": 0 }\n', "0"),
])
def test_json_accepts_integer_answers(text, answer):
    assert verify_net_quantity(text, answer) == 1.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 9, "net_quantity": 1}',
    r'{"net_quantity": 9, "net_\u0071uantity": 1}',
    '{"net_quantity": true}',
    '{"net_quantity": 9}',
    '{"net_quantity": 1.0}',
    '{"net_quantity": "1"}',
    '{"net_quantity": NaN}',
    '{"net_quantity": 1, "other": 0}',
    '{"other": 1}',
    '[{"net_quantity": 1}]',
    'Here is the result: {"net_quantity": 1}',
])
def test_json_rejects_invalid_or_incorrect_answers(text):
    assert verify_net_quantity(text, "1") == 0.0


def test_json_rejects_truncated_completion():
    assert verify_net_quantity('{"net_quantity": 1}', "1", truncated=True) == 0.0


def test_dr_grpo_matches_hand_calculation_with_padding():
    # (-1 + 1 + 1 + 1) / (2 * 4)
    per_token = [[-1, 99, 99], [1, 1, 1]]
    mask = [[1, 0, 0], [1, 1, 1]]
    assert dr_grpo_loss(per_token, mask, 4) == pytest.approx(0.25)


def test_dr_grpo_preserves_denominator_for_empty_completion():
    assert dr_grpo_loss([[3], []], [[1], []], 3) == pytest.approx(0.5)
    assert dr_grpo_loss([[4]], [[0]], 3) == 0.0
    assert dr_grpo_loss([], [], 3) == 0.0


@pytest.mark.parametrize(("losses", "mask", "cap"), [
    ([[1, 2]], [[1, 1]], 1),
    ([[1]], [[1]], 0),
    ([[1]], [[1]], True),
    ([[1, 2]], [[1]], 2),
    ([[1]], [[True]], 2),
])
def test_dr_grpo_rejects_invalid_inputs(losses, mask, cap):
    with pytest.raises(ValueError):
        dr_grpo_loss(losses, mask, cap)
