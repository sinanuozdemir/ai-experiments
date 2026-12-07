"""Bridge from the tinker types the cookbook's training utilities build to the installed SDK's types.

fireworks-ai 1.2.27 rejects tinker.ModelInput / tinker.AdamParams at the training
boundary. Converting there keeps every value (tokens, image chunks, weights,
targets, logprobs, advantages, optimizer settings) unchanged.
"""

from __future__ import annotations

from fireworks.training import sdk

AdamParams = sdk.AdamParams
_DTYPES = {"target_tokens": "int64"}


def _tensor(value, dtype: str) -> sdk.TensorData:
    if isinstance(value, (list, tuple)):
        return sdk.TensorData(data=list(value), dtype=dtype, shape=[len(value)])
    return sdk.TensorData(data=value.data, dtype=value.dtype, shape=value.shape)


def to_sdk_datum(datum) -> sdk.Datum:
    return sdk.Datum(
        model_input=sdk.ModelInput.model_validate(datum.model_input.model_dump()),
        loss_fn_inputs={k: _tensor(v, _DTYPES.get(k, "float32")) for k, v in datum.loss_fn_inputs.items()},
    )
