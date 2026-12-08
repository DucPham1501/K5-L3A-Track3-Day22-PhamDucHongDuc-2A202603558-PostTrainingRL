"""Dr. GRPO variant with a fixed normalization for masked token loss."""

from rlvr.objectives import aggregate_loss


def dr_grpo_loss(
    per_token: list[list[float]], mask: list[list[int]], max_completion_length: int
) -> float:
    """Divide the sum of unmasked token losses by batch size times the generation cap."""
    if type(max_completion_length) is not int or max_completion_length < 1:
        raise ValueError("max_completion_length must be a positive integer")
    token_mean = aggregate_loss(per_token, mask, "dapo")
    lengths = [sum(row) for row in mask]
    if any(length > max_completion_length for length in lengths):
        raise ValueError("A completion exceeds the generation cap")
    if not lengths:
        return 0.0
    return token_mean * (sum(lengths) / (len(lengths) * max_completion_length))
