"""CPU-only arithmetic for Nemotron-Labs Cascade-3 storage and a synthetic SSM."""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence

MODEL = "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"
PARAMETERS = 31_577_937_344
MAX_CONTEXT = 1_048_576
ATTENTION_LAYERS = 6
KV_HEADS = 2
HEAD_DIM = 128
MAMBA_LAYERS = 23
MAMBA_HEADS = 64
MAMBA_HEAD_DIM = 64
SSM_STATE_DIM = 128
MAMBA_GROUPS = 8
CONV_KERNEL = 4


def _integer(name: str, value: int, low: int, high: int) -> None:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def plan(tokens: int, batch: int = 1, weight_bits: int = 16,
         kv_bytes: int = 2, state_bytes: int = 4, conv_bytes: int = 2) -> dict:
    """Payload estimate, not allocator state, free memory or usable context."""
    _integer("tokens", tokens, 1, MAX_CONTEXT)
    _integer("batch", batch, 1, 64)
    for name, value, choices in [
        ("weight_bits", weight_bits, (4, 8, 16, 32)),
        ("kv_bytes", kv_bytes, (1, 2, 4)),
        ("state_bytes", state_bytes, (2, 4)),
        ("conv_bytes", conv_bytes, (2, 4)),
    ]:
        if type(value) is not int or value not in choices:
            raise ValueError(f"{name} must be one of {choices}")

    # Shared parameters are stored once. Expert activation does not reduce
    # this weight-payload calculation for an all-resident hypothetical model.
    weights = (PARAMETERS * weight_bits + 7) // 8
    kv = batch * tokens * ATTENTION_LAYERS * 2 * KV_HEADS * HEAD_DIM * kv_bytes
    # Dense recurrent state shape assumption per active sequence:
    # [mamba_heads, mamba_head_dim, ssm_state_dim].
    ssm = batch * MAMBA_LAYERS * MAMBA_HEADS * MAMBA_HEAD_DIM * SSM_STATE_DIM * state_bytes
    # Hypothesis: store a whole kernel-width history for the x/B/C channels.
    conv_channels = MAMBA_HEADS * MAMBA_HEAD_DIM + 2 * MAMBA_GROUPS * SSM_STATE_DIM
    conv = batch * MAMBA_LAYERS * CONV_KERNEL * conv_channels * conv_bytes
    return {
        "kind": "analytical_payload_estimate_not_measurement",
        "model": MODEL,
        "tokens_per_sequence": tokens, "batch": batch,
        "assumptions": {"weight_bits": weight_bits, "kv_bytes": kv_bytes,
                        "ssm_bytes": state_bytes, "conv_bytes": conv_bytes},
        "payload_bytes": {"all_parameter_weights": weights, "attention_kv": kv,
                          "recurrent_ssm": ssm, "convolution_history_hypothesis": conv,
                          "sum_of_listed_payloads": weights + kv + ssm + conv},
        "excluded": ["runtime workspace", "allocator/page padding", "quantization scales and metadata",
                     "OS/driver/serving memory", "prefix checkpoints and other cache copies"],
        "hardware_fit": "not_assessed",
    }


def _vector(name: str, vector: Sequence[float], size: int | None = None) -> tuple[float, ...]:
    if not isinstance(vector, (list, tuple)) or not 1 <= len(vector) <= 64:
        raise ValueError(f"{name}: expected 1–64 elements")
    if size is not None and len(vector) != size:
        raise ValueError(f"{name}: dimensions differ")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in vector):
        raise ValueError(f"{name}: require finite numeric values")
    return tuple(float(x) for x in vector)


def advance(state: Sequence[float], decay: Sequence[float],
            gain: Sequence[float], token: float) -> tuple[float, ...]:
    """Synthetic diagonal recurrence s' = a*s + b*x, not full Mamba."""
    h = _vector("state", state)
    a = _vector("decay", decay, len(h))
    b = _vector("gain", gain, len(h))
    if not all(0.0 <= x <= 1.0 for x in a):
        raise ValueError("decay must be in [0, 1]")
    if type(token) not in (float, int) or not math.isfinite(token):
        raise ValueError("token must be finite")
    result = tuple(ai * hi + bi * token for hi, ai, bi in zip(h, a, b))
    if not all(math.isfinite(x) for x in result):
        raise ValueError("nonfinite recurrence result")
    return result


def scan(tokens: Sequence[float], state: Sequence[float],
         decay: Sequence[float], gain: Sequence[float]) -> tuple[float, ...]:
    """Run a bounded synthetic prefill, carrying state across chunk boundaries."""
    if not isinstance(tokens, (tuple, list)) or len(tokens) > 4096:
        raise ValueError("synthetic token sequence must contain at most 4096 values")
    carry = _vector("state", state)
    # Check dimensions and decay even for an empty prefill.
    a = _vector("decay", decay, len(carry))
    b = _vector("gain", gain, len(carry))
    if not all(0 <= x <= 1 for x in a):
        raise ValueError("decay must be in [0, 1]")
    for token in tokens:
        carry = advance(carry, a, b, token)
    return carry


def oracle() -> dict:
    tokens = (1.0, 2.0, -1.0, 3.0)
    initial, a, b = (0.0, 0.0), (0.5, 0.25), (1.0, -0.5)
    full = scan(tokens, initial, a, b)
    first = scan(tokens[:2], initial, a, b)
    chunked = scan(tokens[2:], first, a, b)
    return {"kind": "synthetic_diagonal_ssm_not_model_output",
            "state_after_two_tokens": first, "one_pass_state": full,
            "chunked_state": chunked, "equal": full == chunked}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    calc = commands.add_parser("plan", help="estimate listed payload bytes")
    calc.add_argument("--tokens", type=int, required=True)
    calc.add_argument("--batch", type=int, default=1)
    calc.add_argument("--weight-bits", type=int, default=16, choices=(4, 8, 16, 32))
    calc.add_argument("--kv-bytes", type=int, default=2, choices=(1, 2, 4))
    calc.add_argument("--state-bytes", type=int, default=4, choices=(2, 4))
    calc.add_argument("--conv-bytes", type=int, default=2, choices=(2, 4))
    commands.add_parser("oracle", help="run bounded synthetic recurrence example")
    args = p.parse_args(argv)
    try:
        result = (oracle() if args.command == "oracle" else
                  plan(args.tokens, args.batch, args.weight_bits, args.kv_bytes,
                       args.state_bytes, args.conv_bytes))
    except (ValueError, OverflowError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
