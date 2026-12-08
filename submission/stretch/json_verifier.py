"""Verifier for a JSON object with one integer net_quantity."""

import json

from rlvr.verifiers import verify_integer


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def verify_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Accept a complete JSON object containing the canonical answer as an integer."""
    if not isinstance(text, str) or truncated is not False:
        return 0.0
    try:
        payload = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(payload, dict) or payload.keys() != {"net_quantity"}:
        return 0.0
    quantity = payload["net_quantity"]
    if type(quantity) is not int:
        return 0.0
    return verify_integer(str(quantity), answer)
