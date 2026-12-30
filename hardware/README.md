# Designing the body

Quark explores a practical question. How do balance, cost and serviceability change when a robot has to carry its own computer, sensors and batteries? Here you can change a price, inspect the mass model or reshape a bracket.

> **Simulation and CAD studies only. Keep power isolated. Head and neck assembly and repair are on hold.** The V33 clearance review found that the yaw motor blocks a straight tool path to four roll screws. In a later design study, the link hit the bracket after 1.97 mm of travel. Tool access, fastener engagement and physical fit remain unverified. No assembly, wiring or power procedure is provided.

## Reprice a design

From the repository root, use Python 3 with no extra packages.

```sh
python3 hardware/estimate.py
```

| Design | Role | Estimated parts | Estimated mass |
| --- | --- | ---: | ---: |
| V23 | Playground and introductory film | $774.90 | 2,600.6 g |
| V33 | Selected simulation design | $759.62 | 2,601.4 g |

The V57 controller study used simulated trials. A two-foot squeeze of the ball exceeded the contact limit, so V33 remained selected. None of these versions has passed physical validation.

* [bom.csv](bom.csv) lists quantities and historical US dollar prices per item or pack. The budget counts spares, consumables and whole packs, including 15 servos for 14 positions. Shipping, tax, tools, bench equipment and labor are excluded. Try changing the V33 servo price by $1 and rerun the estimate. The total moves by $15.
* [inventory.csv](inventory.csv) counts 114 modeled pieces, including 49 printed ones. A spare neck link accounts for the 50th piece in the print study. The four rows with a blank model count add 154 g of cable, wire and fastener allowances. Mass columns are **row totals**. Editing either CSV only changes this estimate.

## Change a shape

Use [Blender](https://www.blender.org/) in background mode. The generator was checked with Blender 5.1.2. It uses Blender's bundled Python and NumPy. It writes STL studies under `hardware/cad/generated/`, in millimetres with +X forward, +Y left and +Z up.

```sh
blender -b --factory-startup --python-exit-code 1 --python hardware/cad/generate.py -- tof_front_left tof_front_right body_front_slim
```

1. In [sensors.py](cad/sensors.py), change `LOOK_AHEAD` from 200 to 180 mm. This changes where each sensor aims relative to the toes.
2. Rerun the command. The bracket angle changes and the chest holes follow the mounting ears. Compare the board clearance and field of view in both designs.
3. To generate all nine studies, omit the final `--` and part names. [generate.py](cad/generate.py) also covers the back, pack holder, upper frame, foot side and two thigh covers. The head and neck are excluded.

The six base meshes are from Open Duck Mini v2 by Antoine Pirrone and contributors. See [provenance and Apache 2.0 terms](cad/upstream/README.md) before sharing derivatives.

## How geometry reaches simulation

Changing CAD does **not** update the simulator automatically. Check the mass, centre of mass and inertia tensor of each affected body before comparing controllers.

| Data | What to check |
| --- | --- |
| [inertials.json](inertials.json) | Frozen body properties in kg, m and kg·m². The two-pack training model totals 2.5628 kg. The design estimates above include later revisions. |
| [behaviour.json](behaviour.json) | Motor heating, torque limits, battery sag and cutoff assumptions, including sources and alternate profiles. The two-pack profile overrides a single pack. |
| [hip_clearance.json](hip_clearance.json) | Sampled leg-to-trunk gaps for the companion reference geometry. Its values do not certify a modified shell or a safe range of motion. |

The motor model draws on [Rhoban BAM's STS3215 identification](https://github.com/Rhoban/bam/tree/main/bam/params/feetech_sts3215_12V). The original rig measured loads up to 0.9 N·m. Torques above that involve extrapolation. Battery and thermal parameters remain estimates for this design.
