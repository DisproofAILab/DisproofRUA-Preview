"""Materialize an episode's camera landmark estimates and source-frame history."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from disproof_rua.camera.memory import read_events, read_observation, snapshot


def _observation_status(path: Path, camera: str, sequence: int) -> str:
    try:
        actual_camera, frame = read_observation(path)
    except FileNotFoundError:
        return 'missing'
    except (OSError, ValueError):
        return 'invalid'
    return 'verified' if (actual_camera, frame['sequence']) == (camera, sequence) else 'mismatch'


def versions(events: list[dict], journal_directory: Path):
    prefix = []
    statuses: dict[int, str] = {}
    for revision, event in enumerate(events, start=1):
        prefix.append(event)
        objects = snapshot(prefix)
        if event['kind'] == 'label':
            reference = event.get('observation')
            statuses[revision] = ('unrecorded' if reference is None else _observation_status(
                journal_directory / reference, event['camera'], event['sequence']))
        for obj in objects.values():
            for landmark in obj['landmarks'].values():
                for frame in landmark['contributing_frames']:
                    frame['observation_status'] = statuses[frame['label_revision']]
        yield {"revision": revision, "source": event, "objects": objects}


def materialize(journal: Path, output: Path) -> dict:
    journal, output = journal.resolve(), output.resolve()
    state_path = output / "scene-state.json"
    history_path = output / "scene-history.jsonl"
    if journal in (state_path.resolve(), history_path.resolve()):
        raise ValueError("Audit outputs must not replace the input journal")
    if not journal.is_file():
        raise FileNotFoundError(f"No scene memory journal at {journal}")
    events = read_events(journal)
    output.mkdir(parents=True, exist_ok=True)

    latest = {"revision": 0, "source": None, "objects": {}}
    with TemporaryDirectory(dir=output, prefix=".scene-audit-") as stage:
        staged_history = Path(stage) / history_path.name
        staged_state = Path(stage) / state_path.name
        with staged_history.open("w", encoding="utf-8") as history:
            for latest in versions(events, journal.parent):
                history.write(json.dumps(latest, ensure_ascii=False, allow_nan=False) + "\n")
        staged_state.write_text(json.dumps(latest, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                encoding="utf-8")
        # Publish state last. Both files are complete and carry their revision.
        staged_history.replace(history_path)
        staged_state.replace(state_path)
    return latest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    try:
        latest = materialize(args.journal, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"scene_audit: {error}\n")
    print(f"Revision {latest['revision']} saved to {args.output_dir / 'scene-state.json'}")


if __name__ == "__main__":
    main()
