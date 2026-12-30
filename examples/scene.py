"""Run an offline household scene and print the dialogue, motion and power readings."""
import argparse
import os
import tempfile
from pathlib import Path

from quark import grow, sim
from quark.scenarios.park import BY_ID
from quark.mind.brain import Context, Reply


class Doorbell:
    """A tiny scripted brain for the first scene. Quark still has to navigate the room."""
    def respond(self, context: Context) -> Reply:
        if context.reason == "sense" and "doorbell" in (context.heard or "").lower():
            return Reply(plan='tell sam "Sam, someone is at the door."; stay')
        if context.reason == "heard":
            return Reply(emote="nod")
        return Reply()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", nargs="?", default="home-door", choices=sorted(BY_ID))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, help="A copy of quark/configs/v23.json or v33.json")
    parser.add_argument("--claude", action="store_true", help="Opt in to paid Claude API calls for the simulated dialogue")
    args = parser.parse_args()
    if args.claude:
        from quark import keys
        if not keys.get("ANTHROPIC_API_KEY"):
            parser.error("--claude requires ANTHROPIC_API_KEY and the voice extra")
    g = grow.load_config(args.config) if args.config else grow.BY_GEN[23]
    scene = BY_ID[args.scene]
    print(f"{scene.id} · V{g.gen} · seed {args.seed} · {'Claude API' if args.claude else 'offline'}", flush=True)
    with tempfile.TemporaryDirectory(prefix="quark-scene-") as diary:
        os.environ["QUARK_DIARY"] = str(Path(diary) / "notes")
        duck = grow.make_quark(g, scene, args.seed, use_llm=args.claude)
        if not args.claude and scene.id == "home-door":
            duck.brain = Doorbell()
        trace = sim.run(scene, duck, seed=args.seed, **grow.run_kwargs(
            g, use_llm=args.claude, home=scene.floor is not None,
        ))
    for line in trace.transcript:
        print(f"{line['t']:6.2f}s  {line['who']}  {line['text']}")
    print(f"{len(trace.steps)} steps · {trace.falls} falls · {trace.bumps} bumps")
    if trace.power:
        print(f"Battery {trace.power['volts']:.2f} V · warmest servo {trace.power['hottest_c']:.1f} °C")


if __name__ == "__main__":
    main()
