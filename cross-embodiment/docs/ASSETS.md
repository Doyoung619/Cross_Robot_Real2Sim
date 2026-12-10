# Shared storage handoff

Create one `cross-embodiment` folder on a shared data volume. The runtime and prior-reference directories should be readable by the experiment operators. Operators need write access to `runs/` for their own outputs.

```text
<shared-mount>/cross-embodiment/
  runtime/
    vla_readiness_20261113/
      assets/
      backbone/
      dataset/
      deps/
      hf_libero-0.1.3/
      model/
      sim_deps/
  prior/
    benchmark_pilot_k8_20261204T211801Z/
      protocol.json
      states/evaluation.json
      shared/checkpoints/<artifact-key>/adapter.safetensors
  runs/
```

The existing staged runtime input directories total approximately 3.5 GiB. Their physical allocations vary with the filesystem and the copy method.

| Runtime path | Purpose | Approximate allocation at the source |
| --- | --- | ---: |
| `model/` | SmolVLA LIBERO checkpoint, model config, and action/state statistics | 865 MiB |
| `backbone/` | Local VLM processor, tokenizer, and configuration | 5 MiB |
| `assets/` | LIBERO meshes and scene assets | 405 MiB |
| `dataset/` | HDF5 demonstrations, including the plate-pushing source data | 1.3 GiB |
| `deps/` | Pinned LeRobot source and Python compatibility dependencies | 395 MiB |
| `hf_libero-0.1.3/` | Pinned LIBERO source, BDDL task files, and initial states | 15 MiB |
| `sim_deps/` | robosuite compatibility snapshot and model assets used by the simulator | 590 MiB |

The bowl-on-plate program collects its Panda calibration traces directly. The plate pilot consumes `dataset/libero_goal/push_the_plate_to_the_front_of_the_stove_demo.hdf5` and the three files from the prior STRAP-DINO reference run shown above. The exact adapter path is recorded in [first-pilot.json](../first-pilot.json).

The Fourier GR1 MJCF and its relative mesh files come from the installed robosuite 1.5.2 wheel in the Python environment. A staged copy of the original asset tree can be selected with `CROSS_EMBODIMENT_GR1_XML` pointing at its `robot.xml`. The benchmark generates its fixed-body GR1 model and provenance JSON under the current run.

## Stage and verify

On a host that can read the approved source bundle, set `EXISTING_RUNTIME` to the actual `vla_readiness_20261113` directory, `SHARED` to the mounted destination project folder, and `EXISTING_PRIOR` to the reference run if the plate pilot is needed. The staged source may expose the seven inputs through symlinks. Materialize their contents so the shared copy is usable from another server.

```bash
dest="$SHARED/runtime/vla_readiness_20261113"
mkdir -p "$dest" "$SHARED/runs"
inputs=(assets backbone dataset deps hf_libero-0.1.3 model sim_deps)
for item in "${inputs[@]}"; do
  rsync -aL --dry-run -- "$EXISTING_RUNTIME/$item" "$dest/"
done
for item in "${inputs[@]}"; do
  rsync -aL -- "$EXISTING_RUNTIME/$item" "$dest/"
done
```

For the plate pilot, copy `protocol.json`, `states/evaluation.json`, and the adapter from the reference run into `prior/benchmark_pilot_k8_20261204T211801Z/` while preserving those relative paths. Keep the virtual environment with the code on the destination server and install it as described in the [runbook](RUNBOOK.md).

| File | Expected SHA-256 |
| --- | --- |
| `model/model.safetensors` | `9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8` |
| `dataset/libero_goal/push_the_plate_to_the_front_of_the_stove_demo.hdf5` | `36b4e1bced49d2f4ff6b2fce6b1596a63978e14199e2513cd0df71e127bf47a6` |
| Prior `adapter.safetensors` | `23f90a45e692379f9779d404b4d132c8f2879d2722839f0d59f185066f4b4999` |

Run `check_runtime.py --checksums` after staging. Add `--plate-prior-run "$PLATE_PRIOR"` to verify the plate-specific inputs as well. The check writes the detected package versions and file digests to `runtime_check.json`. [Pinned source checkpoint](https://huggingface.co/lerobot/smolvla_libero/tree/a24f1f380461b665158d52acd140152c79e8b36d)
