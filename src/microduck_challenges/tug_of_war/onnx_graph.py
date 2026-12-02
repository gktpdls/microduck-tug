"""P8: any leaderboard entry as a torch module, its whole ONNX graph (several networks, lookup tables, a switch
between them) run node by node, batched with torch.vmap, so the entries whose network does not strip to the plain
actor can spar on the GPU too. Only the ops the entries use; checked against onnxruntime."""
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

_DTYPES = {1: torch.float32, 6: torch.int32, 7: torch.int64, 9: torch.bool, 11: torch.float64}


class _Node:
    def __init__(self, op_type, input, output, attrs):
        self.op_type, self.input, self.output, self.attrs = op_type, input, output, attrs


def _axes(node, inputs, values, k=1):
    if len(node.input) > k and node.input[k]:
        return [int(a) for a in values[node.input[k]].reshape(-1).tolist()]
    a = node.attrs.get("axes")
    return list(a) if a is not None else None


class GraphActor(torch.nn.Module):
    """obs (B, 61) -> actions (B, 14), the entry's graph evaluated per sample as the Arena runs it (batch 1)."""

    def __init__(self, path: Path):
        super().__init__()
        graph = onnx.load(path).graph
        self.input_name, self.output_name = graph.input[0].name, graph.output[0].name
        self.consts = {}
        for i, init in enumerate(graph.initializer):
            t = torch.tensor(np.array(numpy_helper.to_array(init)))
            self.register_buffer(f"c{i}", t)
            self.consts[init.name] = f"c{i}"
        self.nodes = []
        for proto in graph.node:
            node = _Node(proto.op_type, list(proto.input), list(proto.output),
                         {a.name: helper.get_attribute_value(a) for a in proto.attribute})
            if node.op_type == "Constant":
                v = torch.tensor(np.array(numpy_helper.to_array(node.attrs["value"])))
                name = f"k{len(self.consts)}"
                self.register_buffer(name, v)
                self.consts[node.output[0]] = name
                continue
            self.nodes.append(node)

    def _one(self, obs):  # obs (61,): the graph on a batch of one
        v = {n: getattr(self, b) for n, b in self.consts.items()}
        v[self.input_name] = obs.unsqueeze(0)
        for node in self.nodes:
            x = [v[i] if i else None for i in node.input]
            op, a = node.op_type, node.attrs
            if op in ("Add", "Sub", "Mul", "Div", "Min", "Max", "Less", "Equal", "Greater"):
                f = {"Add": torch.add, "Sub": torch.sub, "Mul": torch.mul, "Div": torch.div, "Min": torch.minimum,
                     "Max": torch.maximum, "Less": torch.lt, "Equal": torch.eq, "Greater": torch.gt}[op]
                out = x[0]
                for y in x[1:]:
                    out = f(out, y)
            elif op == "Abs": out = x[0].abs()
            elif op == "Floor": out = x[0].floor()
            elif op == "Round": out = torch.round(x[0])
            elif op == "Identity": out = x[0]
            elif op == "Elu": out = torch.nn.functional.elu(x[0], a.get("alpha", 1.0))
            elif op == "Cast": out = x[0].to(_DTYPES[a["to"]])
            elif op == "Clip":
                out = x[0]
                if len(x) > 1 and x[1] is not None: out = torch.maximum(out, x[1].to(out.dtype))
                if len(x) > 2 and x[2] is not None: out = torch.minimum(out, x[2].to(out.dtype))
            elif op == "Where": out = torch.where(x[0], x[1], x[2])
            elif op == "Gemm":
                A = x[0].T if a.get("transA", 0) else x[0]
                B = x[1].T if a.get("transB", 0) else x[1]
                out = a.get("alpha", 1.0) * (A @ B)
                if len(x) > 2 and x[2] is not None: out = out + a.get("beta", 1.0) * x[2]
            elif op == "MatMul": out = x[0] @ x[1]
            elif op in ("ReduceMax", "ReduceMin", "ReduceSum"):
                axes = _axes(node, x, v)
                f = {"ReduceMax": torch.amax, "ReduceMin": torch.amin, "ReduceSum": torch.sum}[op]
                keep = bool(a.get("keepdims", 1))
                out = f(x[0], dim=axes, keepdim=keep) if axes is not None else f(x[0])
            elif op == "ArgMin":
                out = torch.argmin(x[0], dim=a.get("axis", 0), keepdim=bool(a.get("keepdims", 1)))
            elif op == "Gather": out = torch.index_select(x[0], a.get("axis", 0), x[1].reshape(-1).long()).reshape(
                    *x[0].shape[:a.get("axis", 0) % x[0].dim()], *x[1].shape, *x[0].shape[a.get("axis", 0) % x[0].dim() + 1:])
            elif op == "Unsqueeze":
                out = x[0]
                for ax in sorted(_axes(node, x, v)): out = out.unsqueeze(ax)
            elif op == "Reshape": out = x[0].reshape([int(s) for s in x[1].tolist()])
            elif op == "Concat": out = torch.cat(x, dim=a["axis"])
            elif op == "Slice":
                starts, ends = x[1].tolist(), x[2].tolist()
                axes = x[3].tolist() if len(x) > 3 and x[3] is not None else list(range(len(starts)))
                out = x[0]
                for s, e, ax in zip(starts, ends, axes):
                    out = out.narrow(ax, s, min(e, out.shape[ax]) - s)
            else:
                raise ValueError(f"GraphActor: op {op} not supported")
            v[node.output[0]] = out
        return v[self.output_name].reshape(-1).float()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.vmap(self._one)(obs)
