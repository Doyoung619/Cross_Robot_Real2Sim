"""Measure cold setup against the existing Panda and GR1 task without a target rollout."""
import importlib.metadata
from pathlib import Path
import time

from vla_pilot_common import bootstrap

started = time.monotonic()
bootstrap()
from cross_robot_real2sim.benchmark import environment
from cross_robot_real2sim.benchmark.core import dump, digest
import mujoco
import torch
from vla_pilot_common import DATASET, MATERIALS, make_env
from vla_pilot_learning import load_model

assert torch.cuda.is_available()
data = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
            mujoco=mujoco.__version__, begin_seconds=round(time.monotonic()-started, 3))
clock = time.monotonic()
policy = load_model()
torch.cuda.synchronize()
data["source_policy_load_seconds"] = time.monotonic() - clock
del policy
panda = make_env()
try:
    panda.sim.render(width=256, height=256, camera_name="agentview")
    ctrl=panda.robots[0].controller
    data["panda_osc"] = {key: getattr(ctrl,key).tolist() for key in
                         ("input_min","input_max","output_min","output_max")}
finally:
    panda.close()
clock = time.monotonic()
environment.make_banks(Path.cwd(), dict(adaptation_states=1,evaluation_states=2,state_seed=3769129))
data["development_bank_prepare_seconds"] = time.monotonic() - clock
gr1 = environment.configure(Path.cwd()).make_env()
try:
    gr1.sim.render(width=256, height=256, camera_name="agentview")
    ctrl=gr1.robots[0].controller
    data["gr1_osc"] = {key: getattr(ctrl,key).tolist() for key in
                       ("input_min","input_max","output_min","output_max")}
finally:
    gr1.close()
data["source_policy_sha256"] = digest(MATERIALS/"model/model.safetensors")
data["source_hdf5_sha256"] = digest(DATASET)
data["wall_seconds"] = time.monotonic()-started
dump(Path.cwd()/"preflight.json", data)
print(data, flush=True)
