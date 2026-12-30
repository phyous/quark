# The simulated household

Use fictional data only. [family.toml](../quark/family.toml) is the default household for the preview. [family21.toml](../quark/family21.toml) adds the household customs used by V23's character sheet. Each `[[person]]` has a unique name. `home` distinguishes residents from visitors, `child` marks children, and `called` lists nicknames.

## Preview a change

From the repository root after `uv sync --frozen`, give Rosa a new hobby in a temporary copy.

```sh
house=$(mktemp -d)/house.toml
sed 's/Knits\./Builds clocks./' quark/family21.toml > "$house"
uv run --frozen python -m quark.family "$house"
```

Find “Builds clocks” on Rosa's line. This command validates the file and prints the character sheet locally. Leave `[numbers]` empty even if the preview suggests adding phone numbers. The same preview works with `QUARK_FAMILY="$house" uv run --frozen python -m quark.family`. This setting changes the file used by compatible character sheets. Scripted scenes still refer to specific names.

## Diary and dialogue

The [diary](../quark/diary.py) can write dialogue and notes in plain text. A separate `.own.jsonl` file beside the diary directory can hold sensitive material from simulated scenes. Keep both out of version control. Enabling [paid dialogue](remix.md#optional-paid-dialogue) can send household details, dialogue and selected notes to the model provider.

## When a child tells Quark something serious

The [care simulation](../quark/matters.py) tests how Quark might limit what it repeats and help a fictional child find an adult. It can misunderstand speech or misjudge who can hear. The simulation cannot guarantee confidentiality, supervise a child or contact emergency services. Never rely on it for real care or emergencies.
