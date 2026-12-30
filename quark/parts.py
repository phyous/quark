"""How the bought parts behave: the battery sags and runs down, servos get hot and cut out.

The physics simulator moves ideal motors with a fixed torque limit for ever. The real robot has two
lithium cells, fourteen hobby servos with their own protection firmware, and no cooling. This module
keeps, alongside the physics, the state the real parts would have (state of charge, supply voltage,
each servo's temperature and overload timer) and feeds its consequences back: torque and stiffness
follow the supply voltage, and a servo that trips its protection goes limp until it recovers.

The numbers are those of hardware/behaviour.json, where each has its source and a confidence.
The thermal constants are the least certain thing here: nobody has published a heating test of
the 7.4 V servo, and these come from two tests of its 12 V sibling.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BEHAVIOUR = ROOT / "hardware" / "behaviour.json"


@dataclasses.dataclass
class ServoSpec:
    """Feetech STS3215, 7.4 V. Sources and confidence for every number: hardware/behaviour.json (servo.*)."""

    rated_v: float = 7.4  # datasheet
    stall_nm: float = 1.91  # at rated voltage; datasheet (19.5 kg cm). Units identified on real servos gave 3.4 to 3.8: unreconciled
    rated_nm: float = 0.49  # datasheet (5 kg cm)
    kt: float = 0.765  # N m per A at the output; datasheet (7.8 kg cm / A)
    r_ohm: float = 2.96  # rated voltage / stall current (2.5 A); derived
    overload_share: float = 0.8  # of full output; datasheet register 36
    overload_s: float = 2.0  # datasheet: time above it before the servo limits itself
    overload_limit: float = 0.2  # datasheet register 34: the share of torque it keeps once tripped
    recover_s: float = 0.5  # estimate: a new position command clears it; with commands at 50 Hz it comes back soon after the load eases
    temp_cut_c: float = 70.0  # datasheet: torque off
    temp_resume_c: float = 69.0  # estimate: stays off until the reading falls below the threshold
    r_th: float = 13.6  # K per W to still air; estimate from two published tests of the 12 V version
    c_th: float = 27.7  # J per K; same estimate (time constant about six minutes)
    ambient_c: float = 25.0
    copper_per_k: float = 0.00393  # physics: a copper winding's resistance rises 0.39% per kelvin, so a hot servo is
    # weaker (15% less torque at 70 C than at 25 C for the same voltage) and makes more heat for the same torque


WEAK_PACK_R = 0.28  # ohm: the battery path measured on someone's real duck (hardware/behaviour.json power.pack_path_resistance)


def identified_servo() -> ServoSpec:
    """The same servo as real units were measured (Rhoban's BAM identification, hardware/behaviour.json
    servo.motor_constants_identified): 1.8 times the datasheet's torque for the same current."""
    return ServoSpec(stall_nm=3.35, kt=1.1776, r_ohm=2.4787)


@dataclasses.dataclass
class BatterySpec:
    """Two Molicel P30B cells in series behind a BMS. Sources: hardware/behaviour.json (power.*)."""

    wh: float = 21.6  # datasheet: 2 x 10.8 W h
    r_int: float = 0.15  # ohm from the cells to the servo rail: the parts of this build summed (two P30B cells 0.034, holder
    # contacts 0.04, BMS 0.02, wire, connector and switch 0.03: 0.122) plus a margin. One real duck measured 0.28 at its
    # supply (7.5 V falling to 5.6 V at 6.8 A during a get-up; cells not named, servos daisy-chained): WEAK_PACK_R is that
    # case, kept as a test, because at 0.28 this robot cannot walk below two thirds of a charge. The build guide asks for
    # a lead per leg and a pack without spring contacts for this reason; measure it when the pack exists.
    # open-circuit volts of the pack against state of charge: the cell's datasheet discharge curve at 0.6 A, times two
    ocv: tuple = tuple(zip(np.linspace(0.0, 1.0, 13).round(4).tolist(),
                           [2 * v for v in (2.5, 2.91, 3.08, 3.27, 3.46, 3.56, 3.68, 3.77, 3.86, 3.97, 4.06, 4.08, 4.2)]))
    cutoff_delay_s: float = 0.11  # datasheet
    trip_a: float = 20.0  # estimate: over-current trip (it depends on the switches fitted); the board is rated 10 A continuous
    cutoff_v: float = 5.8  # datasheet: the BMS cuts at 2.9 V a cell after 110 ms and stays off until the load is removed
    electronics_w: float = 8.7  # from the pack, average; estimate (computer 4.5, camera bridge 1.2, camera 1.25, audio 1.0, rest 0.4, regulator loss)


def load_specs(profile: str = "") -> tuple[ServoSpec, BatterySpec, dict]:
    """The servo and battery of a robot. ``profile``:

    ""              the two-cell robot with the 7.4 V servo by its datasheet (the defaults above)
    "12v"           the picked build (hardware/behaviour.json "model"): the 12 V STS3215 on three cells, with the motor
                    constants identified at low torque (heat for a newton metre is low)
    "12v-cautious"  the same with the constants measured at stall (four times the heat for a newton metre): the harsh
                    reading; the truth for a knee's load is between the two and nobody has measured it
    "12v-harsh"     "12v" with the pack's own switch as it was until legs v9 were frozen (22 December 2026): it opens under 9.0 V
                    after 0.1 s, instead of 8.35 V after 0.45 s, the worst that the data sheet of the slim duck's pack allows

    "12v-2pack"     "12v" with two packs side by side, as generation 21 carries them

    A profile is asked for by name: the parts file changing must never change a robot that did not ask.
    """
    servo, battery, src = ServoSpec(), BatterySpec(), {}
    if profile.startswith("12v"):
        data = json.loads(BEHAVIOUR.read_text())["model"]
        layers = [("servo", servo, data["servo"]), ("battery", battery, data["battery_harsh" if profile == "12v-harsh" else "battery"])]
        if profile == "12v-2pack":
            layers.append(("battery", battery, data["battery_2pack"]))
        if profile == "12v-cautious":
            layers.append(("servo", servo, data["servo_cautious"]))
        for key, obj, vals in layers:
            for k, v in vals.items():
                if hasattr(obj, k) and isinstance(v, (int, float, list)):
                    setattr(obj, k, tuple(map(tuple, v)) if k == "ocv" else v)
                    src[f"{key}.{k}"] = "behaviour.json"
    elif profile:
        raise ValueError(f"unknown parts profile {profile!r}")
    return servo, battery, src


class PowerAndHeat:
    """The electrical and thermal state of one robot, stepped alongside its physics."""

    def __init__(self, n_servos: int, soc: float = 1.0, servo: ServoSpec | None = None, battery: BatterySpec | None = None,
                 damping: float = 0.56, model_stall_nm: float = 1.91, profile: str = ""):
        s, b, _ = load_specs(profile)
        self.servo, self.battery = servo or s, battery or b
        self.n = n_servos
        self.soc = float(soc)
        self.damping = damping  # the model's joint damping, read as the motor's back-EMF
        self.temp = np.full(n_servos, self.servo.ambient_c)
        self.over = np.zeros(n_servos)  # seconds spent above the overload threshold without a break
        self.off_until = np.zeros(n_servos)  # time until which a servo is limp
        self.hot = np.zeros(n_servos, dtype=bool)
        self.t = 0.0
        self.volts = self._ocv()
        self.wh_used = 0.0
        self.trips = 0  # overload cut-outs so far
        self.overheats = 0
        self.dead = False  # the BMS has switched the pack off
        self.cut_reason = ""
        self._low = 0.0
        self.peak_a = 0.0

    def _ocv(self) -> float:
        x, y = zip(*self.battery.ocv)
        return float(np.interp(self.soc, x, y))

    def _r_rise(self) -> np.ndarray:
        """Each winding's resistance now, as a multiple of its resistance at 25 C."""
        return 1.0 + self.servo.copper_per_k * (self.temp - 25.0)

    def torque_scale(self) -> np.ndarray:
        """What each servo can do now, as a share of its rated-voltage strength (0 for a servo that has cut out)."""
        s = (self.volts / self.servo.rated_v) / self._r_rise()  # less voltage, or a hotter winding: less current, less torque
        s[self.t < self.off_until] *= self.servo.overload_limit  # tripped on overload: it keeps a fifth of its torque
        s[self.hot] = 0.0  # too hot: torque off
        if self.dead:
            s[:] = 0.0
        return s

    def step(self, torque: np.ndarray, speed: np.ndarray, dt: float) -> None:
        """``torque`` (N m) each servo made over the last ``dt`` seconds and ``speed`` (rad/s) of its joint."""
        sv, b = self.servo, self.battery
        self.t += dt
        amps = np.abs(torque - self.damping * speed) / sv.kt  # the current that makes the torque the windings must make
        r = sv.r_ohm * self._r_rise()
        amps = np.minimum(amps, self.volts / r)  # a winding cannot draw more than the supply can push through it
        heat = amps**2 * r
        work = np.maximum((torque - self.damping * speed) * speed, 0.0)
        watts = float(heat.sum() + work.sum()) + b.electronics_w
        # battery
        current = watts / max(self.volts, 1.0)
        self.volts = max(self._ocv() - current * b.r_int, 0.0)
        self.wh_used += watts * dt / 3600.0
        self.soc = max(0.0, self.soc - watts * dt / 3600.0 / b.wh)
        # the BMS: under-voltage held for its delay, or a current beyond its trip, and it switches the pack off for good
        self._low = self._low + dt if self.volts <= b.cutoff_v else 0.0
        if self._low >= b.cutoff_delay_s or current >= b.trip_a or self.soc <= 0.0:
            self.dead = True
            self.cut_reason = "empty" if self.soc <= 0.0 else ("over-current" if current >= b.trip_a else "under-voltage under load")
        self.peak_a = max(self.peak_a, current)
        # each servo's temperature: heated by its windings, cooled to the air
        self.temp += dt * (heat - (self.temp - sv.ambient_c) / sv.r_th) / sv.c_th
        newly_hot = (self.temp >= sv.temp_cut_c) & ~self.hot
        self.overheats += int(newly_hot.sum())
        self.hot = (self.hot | newly_hot) & (self.temp > sv.temp_resume_c)
        # overload protection: too long near stall and the servo lets go
        limit = sv.overload_share * sv.stall_nm * self.volts / sv.rated_v
        active = self.t >= self.off_until
        self.over = np.where((np.abs(torque) > limit) & active, self.over + dt, 0.0)
        trip = self.over >= sv.overload_s
        if trip.any():
            self.trips += int(trip.sum())
            self.off_until[trip] = self.t + sv.recover_s
            self.over[trip] = 0.0

    def report(self) -> dict:
        return dict(volts=round(self.volts, 2), soc=round(self.soc, 3), wh_used=round(self.wh_used, 3), hottest_c=round(float(self.temp.max()), 1),
                    trips=self.trips, overheats=self.overheats, dead=self.dead, cut_reason=self.cut_reason, peak_a=round(self.peak_a, 1))
