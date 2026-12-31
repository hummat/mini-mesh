"""The settings of a result as rows of the preset catalogue's flags: from the run record, or, for
a result without one, what the trainer's config.yml states."""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple, cast

from .paths import Outside, allowed
from .protocol import (
    AttemptRecord,
    Context,
    Override,
    Preset,
    RunSpec,
    SettingData,
    SettingDiff,
    Settings,
    SettingsDiff,
    SettingsState,
    SettingValue,
)
from .runs import CONTEXTS

CONFIG_LIMIT = 1 << 20  # bytes of a config.yml that are read


class Key(NamedTuple):
    """What identifies a setting, and its tooltip."""

    context: str
    flag: str
    label: str
    help: str


class Recorded(NamedTuple):
    state: SettingsState
    settings: Settings


def _field(catalogue: Sequence[Preset], name: str) -> Key:
    """The preset, model or steps, which are no overrides."""
    field = next((f for preset in catalogue for f in preset.fields if f.name == name), None)
    label, text = (field.label, field.help) if field else (name.capitalize(), "")
    return Key("train", f"--{name}", label, text)


def _key(override: Override) -> Key:
    return Key(override.context, override.flag, override.label, override.help)


def _row(
    key: Key, value: SettingData, default: SettingData, changed: bool | None = None
) -> SettingValue:
    if changed is None:
        changed = default is not None and value != default
    return SettingValue(
        context=cast(Context, key.context),
        flag=key.flag,
        label=key.label,
        help=key.help,
        value=value,
        default=default,
        changed=changed,
    )


def _preset_of(catalogue: Sequence[Preset], name: str) -> Preset | None:
    return next((preset for preset in catalogue if preset.name == name), None)


def preset_label(catalogue: Sequence[Preset], name: str) -> str:
    """What the app calls the preset NAME, which another version may have had."""
    preset = _preset_of(catalogue, name)
    return preset.label if preset else name


def _override_row(override: Override, value: SettingData, given: bool) -> SettingValue:
    return _row(_key(override), value, override.default, given and value != override.default)


def of_spec(spec: RunSpec, catalogue: Sequence[Preset]) -> list[SettingValue]:
    preset = _preset_of(catalogue, spec.preset)
    label = preset_label(catalogue, spec.preset)
    rows = [_row(_field(catalogue, "preset"), label, label)]
    steps = _field(catalogue, "steps")
    if preset is None:  # of another version: only what the spec says, under the flags known now
        if spec.steps is not None:
            rows.append(_row(steps, spec.steps, None))
        known = {(o.context, o.name): o for p in catalogue for o in p.overrides}
        for context, values in spec.overrides.items():
            for name, value in values.items():
                override = known.get((context, name))
                words = name.replace("_", " ")
                unknown = Key(context, "--" + name.replace("_", "-"), words.capitalize(), "")
                rows.append(_row(_key(override) if override else unknown, value, None))
        return rows
    rows += [
        _row(_field(catalogue, "model"), preset.model, preset.model),
        _row(steps, spec.steps or preset.steps, preset.steps),
    ]
    for override in sorted(preset.overrides, key=lambda o: CONTEXTS.index(o.context)):
        values = spec.overrides.get(override.context, {})
        given = override.name in values
        rows.append(
            _override_row(override, values[override.name] if given else override.default, given)
        )
    return rows


def of_run(spec: RunSpec, last: AttemptRecord, catalogue: Sequence[Preset]) -> Recorded:
    settings = Settings(
        preset=spec.preset,
        command=shlex.join(last.argv),
        version=last.mini_mesh,
        values=of_spec(spec, catalogue),
    )
    return Recorded("recorded", settings)


def _found(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text, re.M)
    return match[1] if match else None


def trainer_of(model: str) -> Literal["sdf", "splat", "nerf"]:
    """The trainer of the method MODEL, as `Preset.trainer` names it."""
    if "splat" in model:
        return "splat"
    return "nerf" if "nerf" in model or "ngp" in model else "sdf"


def of_config(folder: Path | None, roots: Sequence[Path], catalogue: Sequence[Preset]) -> Recorded:
    """What config.yml in FOLDER states for certain: the trainer's method, its steps and how often
    it saved. Which preset, or which flags of the other stages, it cannot tell."""
    rows: list[SettingValue] = []
    text = ""
    if folder is not None and (folder / "config.yml").is_file():
        try:
            with allowed(folder / "config.yml", roots).open("rb") as file:
                text = file.read(CONFIG_LIMIT).decode(errors="replace")
        except (Outside, OSError):
            text = ""
    model = _found(r"^method_name: *([\w.-]+) *$", text)
    steps = _found(r"^\s*max_num_iterations: *(\d{1,18}) *$", text)
    saved = _found(r"^\s*steps_per_save: *(\d{1,18}) *$", text)
    if model:
        rows.append(_row(_field(catalogue, "model"), model, None))
    if steps:
        rows.append(_row(_field(catalogue, "steps"), int(steps), None))
    if saved and model:
        for preset in catalogue:
            override = next((o for o in preset.overrides if o.name == "save_every"), None)
            if override and preset.trainer == trainer_of(model):
                rows.append(_row(_key(override), int(saved), None))
                break
    settings = Settings(preset=None, command=None, version=None, values=rows)
    return Recorded("partial" if rows else "unknown", settings)


def _catalogue_keys(catalogue: Sequence[Preset]) -> dict[tuple[str, str], Key]:
    """Every setting there is, by context and label."""
    known = [_field(catalogue, name) for name in ("preset", "model", "steps")]
    known += [_key(override) for preset in catalogue for override in preset.overrides]
    return {(key.context, key.label): key for key in reversed(known)}


def diff(a: Recorded, b: Recorded, catalogue: Sequence[Preset]) -> SettingsDiff:
    """The settings both sides know that differ, and what either side does not record. Between two
    records a setting that only one preset has counts as differing."""
    # By label, not flag: the trainers call one setting by different flags.
    sides = [{(r.context, r.label): r for r in side.settings.values} for side in (a, b)]
    keys = {
        at: Key(row.context, row.flag, row.label, row.help)
        for side in reversed(sides)
        for at, row in side.items()
    }
    if a.state != "recorded" or b.state != "recorded":
        keys = _catalogue_keys(catalogue) | keys
    unknown: list[list[str]] = [[], []]
    rows = []
    for at, key in sorted(keys.items(), key=lambda item: CONTEXTS.index(item[0][0])):
        found = [side.get(at) for side in sides]
        missing = [
            row is None and state != "recorded"
            for row, state in zip(found, (a.state, b.state), strict=True)
        ]
        for names, absent in zip(unknown, missing, strict=True):
            if absent:
                names.append(key.label)
        if any(missing):
            continue
        values = [row.value if row else None for row in found]
        if values[0] != values[1]:
            rows.append(
                SettingDiff(
                    context=cast(Context, key.context),
                    flag=key.flag,
                    label=key.label,
                    help=key.help,
                    a=values[0],
                    b=values[1],
                )
            )
    return SettingsDiff(rows=rows, unknown_a=unknown[0], unknown_b=unknown[1])
