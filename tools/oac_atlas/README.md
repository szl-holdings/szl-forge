# OAC decision atlas

Build an offline sample explorer using the existing synthetic v2 artifacts.
The command creates a new file exclusively and never updates the Space.

```sh
python -I -B tools/oac_atlas/test_atlas.py
python -I -B tools/oac_atlas/build.py --output oac-decision-atlas.html
```

Open the resulting file offline. Start at 35% queue utilization and five
consecutive failures. Pin the sample and select Next change. The reference
advisory changes from abstain to alert at the nearest sampled queue value,
50%. The exact crossing can lie between grid points. The grid is an
illustration of the fixed synthetic model. Its frequencies do not estimate
field prevalence.

The builder checks all three input digests and the existing receipt.
It records the scorer's label before display rounding for every point.
No inference, server, tracking, remote libraries or live telemetry are
required in the viewer. The 2D grid, 3D view and CSV share the same samples.
A pin is temporary and can persist across scenario changes. During quilt
export, the selected and pinned samples and the camera are frozen.
The 48 perspective views use parallel cameras with a common zero-parallax
plane, in the [Looking Glass Portrait quilt layout](https://lfdocs.lookingglassfactory.com/keyconcepts/quilts).
Hardware calibration and optical quality require a real display.

## Design references

- [Embedding Orrery](https://huggingface.co/spaces/GiacomoDeLuca/orrery-demo) illustrates 2D and 3D inspection of the same samples. This plot uses physical input coordinates instead of an embedding.
- [Rerun](https://github.com/rerun-io/rerun) supports coordinated data inspection. Here a single selection connects the chart, exact score and scenario comparison.
- [gsplat.js](https://github.com/huggingface/gsplat.js) demonstrates web rendering for dense splat scenes. This small discrete grid uses procedural markers and a native canvas, with no reconstruction weights.
- [Looking Glass WebXR](https://github.com/Looking-Glass/looking-glass-webxr) supports hardware-connected rendering. This exporter only produces a quilt file.

This is an original renderer. No external viewer code, scenes or model
weights were copied. The artifact is a synthetic research aid and confers
no deployment, clinical or production authority.
