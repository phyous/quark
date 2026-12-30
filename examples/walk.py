"""Give the controller a short sequence of commands, without rendering or network services."""
import argparse

import numpy as np

from quark.body import ASSETS, Body

# Edit these tuples to choreograph your own path.
# Each row is (duration in seconds, forward m/s, lateral m/s, yaw radians/s).
ROUTE = (
    (1, 0, 0, 0),
    (3, 0.18, 0, 0),
    (2, 0, 0, 0.75),
    (2, 0, 0.10, 0),
    (2, -0.10, 0, 0),
    (1, 0, 0, 0),
)


def walk(seed=0, charge=0.90, route=ROUTE):
    body = Body(
        policy=ASSETS / "body_walk_v10.onnx", getup=ASSETS / "body_getup_v1.onnx",
        seed=seed, build="slim2p_g32", ground="lab", real_parts=True, real_stops=True,
        touch="load+head", fresh_start=True, one_switch=True, soc=charge, delay_ms=20,
    )
    body.place(0, 0, 0)
    for seconds, forward, sideways, yaw_rate in route:
        # The last four targets keep the head in its neutral pose.
        cmd = np.array([forward, sideways, yaw_rate, 0, 0, 0, 0], dtype=float)
        for _ in range(round(seconds / body.dt)):
            state = body.step(cmd)
        yield state, body.power.report(), body.falls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--charge", type=float, default=0.90, help="Initial charge from 0 to 1")
    args = parser.parse_args()
    if not 0 <= args.charge <= 1:
        parser.error("--charge must be between 0 and 1")
    print("Time     X (m)    Y (m)   Heading    Voltage    Hottest servo   Falls")
    for state, power, falls in walk(args.seed, args.charge):
        x, y = state.pos[:2]
        print(f"{state.t:4.1f}s {x:8.2f} {y:8.2f} {np.degrees(state.yaw):8.1f}°"
              f" {power['volts']:9.2f}V {power['hottest_c']:12.1f}°C {falls:7}")
        if power["dead"]:
            print("Simulated power cut", power["cut_reason"])
            break


if __name__ == "__main__":
    main()
