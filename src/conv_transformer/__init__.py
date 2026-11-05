"""ConvTransformer: a learned multi-scale temporal convolutional stem in front of a compact transformer.

The family exists to test one mechanism against its own control: whether shared local
filters over the 5-minute grid give attention better tokens than a pointwise projection of
the same width. The design and the reading rules are in ``docs/metabonet/models/CNN_TRANSFORMER.md``.
"""
