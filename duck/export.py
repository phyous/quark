"""ONNX export in the format the Open Duck runtime loads.

Same interface as upstream ``export_onnx``: input ``obs`` of shape (1, obs),
output ``continuous_actions`` = tanh(policy mean), observation normalisation
baked in, opset 11. The graph is written directly with ``onnx.helper``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .ppo import PPO


def export_onnx(agent: PPO, path: str | Path) -> Path:
    path = Path(path)
    mean = agent.stats_state.mean.detach().cpu().numpy().astype(np.float32)
    std = agent.stats_state.std.detach().cpu().numpy().astype(np.float32)
    layers = [
        (l.weight.detach().cpu().numpy().astype(np.float32), l.bias.detach().cpu().numpy().astype(np.float32))
        for l in agent.policy.layers
    ]
    # Only the mean half of the last layer is needed at inference time.
    w_last, b_last = layers[-1]
    layers[-1] = (w_last[: agent.act_dim], b_last[: agent.act_dim])

    inits = [numpy_helper.from_array(mean, "obs_mean"), numpy_helper.from_array(std, "obs_std")]
    nodes = [
        helper.make_node("Sub", ["obs", "obs_mean"], ["centered"]),
        helper.make_node("Div", ["centered", "obs_std"], ["h_in"]),
    ]
    x = "h_in"
    for i, (w, b) in enumerate(layers):
        inits += [numpy_helper.from_array(w, f"w{i}"), numpy_helper.from_array(b, f"b{i}")]
        nodes.append(helper.make_node("Gemm", [x, f"w{i}", f"b{i}"], [f"z{i}"], transB=1))
        if i < len(layers) - 1:
            nodes.append(helper.make_node("Sigmoid", [f"z{i}"], [f"s{i}"]))
            nodes.append(helper.make_node("Mul", [f"z{i}", f"s{i}"], [f"a{i}"]))  # swish
            x = f"a{i}"
        else:
            nodes.append(helper.make_node("Tanh", [f"z{i}"], ["continuous_actions"]))

    graph = helper.make_graph(
        nodes,
        "duck_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, mean.shape[0]])],
        [helper.make_tensor_value_info("continuous_actions", TensorProto.FLOAT, [1, agent.act_dim])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], producer_name="duck-trainer")
    model.ir_version = 7
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path
