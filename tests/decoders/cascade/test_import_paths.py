def test_standalone_and_qldpc_bench_import_paths_match():
    import qldpc_bench.decoders.cascade as bench
    from cascade import CascadeNet as StandaloneCascadeNet
    from cascade.scaling import fit_power_law as StandaloneFitPowerLaw
    from qldpc_bench.decoders.cascade import CascadeNet as BenchCascadeNet
    from qldpc_bench.decoders.cascade.config import CascadeModelConfig
    from qldpc_bench.decoders.cascade.convs_triton import make_bb_convolution
    from qldpc_bench.decoders.cascade.scaling import fit_power_law as BenchFitPowerLaw

    assert StandaloneCascadeNet is BenchCascadeNet
    assert StandaloneFitPowerLaw is BenchFitPowerLaw
    assert CascadeModelConfig.__module__ == "cascade.config"
    assert bench.convs_triton.make_bb_convolution is make_bb_convolution
