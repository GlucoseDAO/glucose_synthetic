"""The UVA/Padova simulator on the GPU, with people who make mistakes and correct them.

- :mod:`synthetic.gpu.patient`: the UVA/Padova patient of simglucose in PyTorch, batched.
- :mod:`synthetic.gpu.generator_behaviour`: the generator's own behaviour (``generators.uva_padova``) on the GPU.
- :mod:`synthetic.gpu.life`: imperfect people on a closed loop, an open-loop pump or injections.
- :mod:`synthetic.gpu.stats`, :mod:`synthetic.gpu.check`, :mod:`synthetic.gpu.calibrate`: realism against real
  records, by delivery mode.
- :mod:`synthetic.gpu.parity`: the GPU behaviour against the generator's own CPU loop.
- :mod:`synthetic.gpu.population`: a counterfactual training population with branches, one file per person.

Every setting is in ``simulation.yaml`` beside this file; ``docs/synthetic/GPU_SIMULATOR.md`` describes it.
"""
