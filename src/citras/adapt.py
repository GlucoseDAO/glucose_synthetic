"""What a CITRAS-FM fine-tune is allowed to update, and which modules LoRA hits.

A leaf module on purpose: ``metabonet.train`` needs these names to declare its
CLI, and ``citras.predictor`` sits behind ``common.fm`` -> ``common.data.metabonet``
-> ``metabonet``, so importing the spec from the trainer closes an import cycle.
Nothing here imports anything but the standard library.
"""
from __future__ import annotations

from collections.abc import Sequence

ADAPT_FULL = "full"
ADAPT_LORA = "lora"
ADAPT_FROZEN = "frozen"
#: The three wave-2 adaptation arms. ``full`` fits every weight, ``lora`` fits
#: rank-r adapters on the attention projections and the gated FFN, ``frozen``
#: fits the forecast head alone -- the floor of adaptation.
CITRAS_ADAPT_MODES: tuple[str, ...] = (ADAPT_FULL, ADAPT_LORA, ADAPT_FROZEN)

#: LoRA targets on CITRAS-FM: the four attention projections and the gated FFN.
#: Verified against the pinned checkpoint's 158 state-dict keys -- 64 tensors
#: matching ``projection``, 16 each of ``fc1`` / ``fc2`` / ``fc_gate``.
CITRAS_LORA_TARGETS: tuple[str, ...] = (
    "query_projection",
    "key_projection",
    "value_projection",
    "out_projection",
    "fc1",
    "fc2",
    "fc_gate",
)

#: The forecast head. In the released checkpoint it is ``model.head.*`` -- six
#: tensors -- and it is the only thing the ``frozen`` arm trains. The wrapper
#: prefixes everything with ``backbone.``, hence the dotted-segment match below.
CITRAS_HEAD_PREFIXES: tuple[str, ...] = ("model.head.", "head.")


def trainable_parameter_names(names: Sequence[str], *, adapt: str) -> list[str]:
    """Which parameters an adaptation mode trains, given every parameter name.

    A pure function so the ``frozen`` arm can be checked without the checkpoint.
    It exists because the substring test it replaces -- ``"head" in name or
    "proj" in name`` -- also matched ``query_projection`` / ``key_projection`` /
    ``value_projection`` / ``out_projection``, so "head only" trained all 64
    attention projections. The floor-of-adaptation arm was not a floor.
    """
    if adapt == ADAPT_FULL:
        return list(names)
    if adapt == ADAPT_FROZEN:
        # Match a dotted path segment, never a bare substring: the wrapper adds a
        # `backbone.` prefix so anchoring to the start would miss the head, and
        # anchoring to nothing is how `proj` swallowed the attention.
        return [
            name
            for name in names
            if any(f".{h}" in f".{name}" for h in CITRAS_HEAD_PREFIXES)
        ]
    raise ValueError(
        f"adapt={adapt!r} does not select parameters directly; "
        "'lora' is applied by peft, which marks its own adapters trainable"
    )
