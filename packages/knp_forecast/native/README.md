# Native KNP C++ runner

`knp_native_runner.cpp` is a thin C++ adapter over the KNP 2.0 public C++ API.
It exists because the installed KNP 2.0 Python bindings:

- do not expose `SynapticResourceSTDPAltAILIFNeuron` parameters;
- cannot configure/read back trained weights from the backend;
- have no separate supervised/label-aware learning API.

The helper does **not** update weights itself. It builds/loads a KNP network,
sends host-encoded input and teacher spikes through KNP input channels, lets
the KNP single-threaded CPU backend run all neuron/projection/STDP updates, and
reads weights back through `knp::framework::synchronization::get_network_copy`.

## Build

Requires the KNP 2.0 C++ headers (source tree used for the wheel/runtime) and
Boost headers. The script defaults to the workspace paths used in this
repository; override with environment variables if needed.

```bash
KNP_SOURCE_ROOT=/path/to/knp-source \
BOOST_INCLUDE=/path/to/boost/include \
KNP_NATIVE_OUT=build/native/knp_native_runner \
packages/knp_forecast/native/build.sh
```

Relevant optional environment variables:

- `KNP_RUNTIME_LIB_DIR` (default `docker/runtime/bin`);
- `KNP_EXTRA_LIB_DIR` (optional directory with `libboost_filesystem`/Graphviz
  shared libraries);
- `SPDLOG_INCLUDE` (optional spdlog header directory).

The built binary is written under `build/native/` (ignored by git).

## Modes

```text
knp_native_runner probe <report.json> <backend.so>
knp_native_runner train-epoch <workdir> <weights_in.f32> <events.txt> <weights_out.f32> <spikes_out.u8> [teacher_enabled] [learning_enabled]
knp_native_runner eval <workdir> <weights_in.f32> <events.txt> <spikes_out.u8> [prefix_events.txt <prefix_spikes_out.u8> <reset_between>]
```

The workdir contains `config.txt`, fixed `input -> memory` arrays, optional
per-output `head_d_h.f32`, `teacher_dopa_w.f32`, `head_threshold.i32`, and an
event stream where each line is:

```text
<input spike indices...> | <teacher bit 0/1...>
```

`eval` disables teacher input and calls `stop_learning()`; `train-epoch`
enables teacher input and `start_learning()`. When
`write_memory_spikes 1` is set, eval/train also writes
`<spikes_out>.mem.u8` with the KNP memory-population spikes.

## KNP 2.0 notes and workarounds

1. **Teacher mechanism.** KNP has no separate supervised API. The helper uses
   the verified `mnist-learn` mechanism: ordinary delta projections from teacher
   lines to the plastic head with `OutputType::DOPAMINE` (positive teacher bits)
   and a teacher excitatory projection. The excitatory projection deliberately
   uses `SynapticResourceSTDPDeltaSynapse` with a narrow fixed weight band so
   KNP treats it as a non-forcing current; this lets the Hebbian eligibility and
   dopamine update run on the plastic `memory -> head` projection.
2. **Input/output channel bucket collision (KNP 2.0 issue #146).**
   `ModelLoader::init_channels` groups channels by unordered-map bucket.
   Two distinct channel UIDs can collide, silently dropping one generator.
   The helper therefore uses **one** shared input channel (input lines plus
   offset teacher lines) and **one** shared output channel (head plus memory
   populations, distinguished by message sender UID).
3. **Eligibility underflow.** KNP's `step - dopamine_plasticity_period_` is
   unsigned; the first `dopamine_plasticity_period` steps have no eligibility
   window. Full runs use period 10 and much longer streams; the 3-step stage-0
   probe uses period 2 and documents this limitation.
4. **Float weights.** KNP CPU resource STDP writes float weights and does not
   quantize inside the learning loop. The produced network is therefore a
   native CPU prototype, not an AltAI-hardware-ready export. See
   `hardware_audit.json` in the training runs for the explicit constraint audit.
