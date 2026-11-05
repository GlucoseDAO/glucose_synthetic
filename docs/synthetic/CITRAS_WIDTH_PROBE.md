# CITRAS-FM covariate width probe

One forward pass of the public checkpoint (revision `86339409`) on CPU, batch of 2, 288 context steps, 24-step horizon, random covariates. Run 2026-10-14T23:47:40Z, 6 s.

| observed covariates | result | detail |
|---|---|---|
| 0 | accepted | output (2, 24, 1) |
| 3 | accepted | output (2, 24, 1) |
| 4 | accepted | output (2, 24, 1) |
| 7 | accepted | output (2, 24, 1) |

Parameters whose name mentions covariates, exogenous inputs or channels (shape): `model.decoder.attn_layers.channel0.attention.query_projection.weight` (256, 256), `model.decoder.attn_layers.channel0.attention.query_projection.bias` (256,), `model.decoder.attn_layers.channel0.attention.key_projection.weight` (256, 256), `model.decoder.attn_layers.channel0.attention.key_projection.bias` (256,), `model.decoder.attn_layers.channel0.attention.value_projection.weight` (256, 256), `model.decoder.attn_layers.channel0.attention.value_projection.bias` (256,), `model.decoder.attn_layers.channel0.attention.out_projection.weight` (256, 256), `model.decoder.attn_layers.channel0.attention.out_projection.bias` (256,), `model.decoder.attn_layers.channel0.ffn.fc1.weight` (688, 256), `model.decoder.attn_layers.channel0.ffn.fc1.bias` (688,), `model.decoder.attn_layers.channel0.ffn.fc2.weight` (256, 688), `model.decoder.attn_layers.channel0.ffn.fc2.bias` (256,)

A width that is accepted means the model can read the W41 channels without new weights for the extra inputs being impossible to load; it does not say they help.
