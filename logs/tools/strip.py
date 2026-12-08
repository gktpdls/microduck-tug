"""Strip a downloaded tug policy to its network: obs -> the Gemm that outputs 14 actions. Prints what it found."""
import sys
import onnx
from onnx import numpy_helper

src, dst = sys.argv[1:]
g = onnx.load(src).graph
init = {i.name: numpy_helper.to_array(i).shape for i in g.initializer}
gemms = [n for n in g.node if n.op_type == "Gemm" and len(n.input) > 1 and init.get(n.input[1], (0,))[0] == 14]
ops = sorted({n.op_type for n in g.node})
if len(gemms) != 1:
    print(f"{src}: {len(gemms)} action Gemms, ops {ops}"); sys.exit(1)
onnx.utils.extract_model(src, dst, [g.input[0].name], [gemms[0].output[0]])
print(f"{src}: nodes {len(g.node)} -> {[n.op_type for n in onnx.load(dst).graph.node]}")
