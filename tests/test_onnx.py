import os
from pathlib import Path

import pytest

# before onnxruntime is imported: no usage telemetry to Microsoft (c/src/decode.c)
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

CKPT = Path(__file__).resolve().parents[1] / "models/v5/model.pt"


@pytest.mark.skipif(not CKPT.exists(), reason="models/v5/model.pt not present")
def test_onnx_export_matches_torch(tmp_path):
    pytest.importorskip("onnxruntime")
    import sys

    sys.path.insert(0, str(CKPT.parents[2] / "tools"))
    import export_onnx
    from ft8nn import nn_metric

    net = nn_metric.load(CKPT)
    out = tmp_path / "m.onnx"
    export_onnx.export(net, out, 17)
    diffs, agree, _ = export_onnx.verify(net, out, n=64)
    assert max(diffs) < 1e-3
    assert agree == 1.0


def test_scaled_arch_export_and_accel(tmp_path):
    pytest.importorskip("onnxruntime")
    import ctypes
    import sys

    import numpy as np
    import torch

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    import export_onnx
    from ft8nn import model

    torch.manual_seed(0)
    net = model.build({"d": 192, "layers": 6, "heads": 6, "ff": 576}).eval()
    out = tmp_path / "scaled.onnx"
    export_onnx.export(net, out, 17)
    diffs, agree, _ = export_onnx.verify(net, out, n=32)
    assert max(diffs) < 1e-3
    assert agree > 0.999

    dylib = root / "c/build/libft8nn.dylib"
    if sys.platform == "darwin" and dylib.exists():
        lib = ctypes.CDLL(str(dylib))
        lib.nn_accel_open.argtypes = [ctypes.c_char_p]
        lib.nn_accel_open.restype = ctypes.c_void_p
        lib.nn_accel_close.argtypes = [ctypes.c_void_p]
        lib.nn_accel_scratch_floats.argtypes = [ctypes.c_void_p]
        lib.nn_accel_scratch_floats.restype = ctypes.c_size_t
        lib.nn_accel_run.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
        ]
        m = lib.nn_accel_open(str(out).encode())
        assert m, "nn_accel_open failed on scaled SoftDemod ONNX"
        try:
            x = export_onnx.sample_features(16, seed=11)
            with torch.no_grad():
                ref = net(x).numpy()
            feat = np.ascontiguousarray(x.numpy(), dtype=np.float32)
            llr = np.zeros((16, 174), dtype=np.float64)
            scratch = np.zeros(lib.nn_accel_scratch_floats(m), dtype=np.float32)
            lib.nn_accel_run(
                m,
                feat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                16,
                llr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            assert np.abs(llr - ref).max() < 1e-3
        finally:
            lib.nn_accel_close(m)
