"""Opt-in visible Tk check on local reference photos; all edits are temporary."""

import argparse
import hashlib
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import ImageGrab

from towel_features import data, gui


PHOTO = Path("pics/towel_tem/20261213-221014.jpg")
NEXT = PHOTO.with_name("20261213-221041.jpg")
MODEL = Path("checkpoints/best.pt")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _capture(window, path):
    window.update()
    x, y = window.winfo_rootx(), window.winfo_rooty()
    image = ImageGrab.grab((x, y, x + window.winfo_width(), y + window.winfo_height()))
    image.save(path)


def _exercise(root, out, assisted):
    window = gui.create_window()
    editor = gui.Editor(window, root, MODEL, path=PHOTO)
    sid = editor.meta["sample_id"]
    editor.import_files(NEXT)
    editor.open(editor.ids.index(sid))
    assert editor.meta["source"] == "real" and editor.meta["review_status"] == "unlabeled"
    canvas = editor.canvas
    window.update()
    canvas.focus_force()

    def key(name):
        canvas.event_generate(f"<{name}>")
        window.update()

    def click(x, y):
        a, b = np.rint(editor.offset + editor.scale * np.array([x, y])).astype(int)
        for event in ("<ButtonPress-1>", "<ButtonRelease-1>"):
            canvas.event_generate(event, x=int(a), y=int(b))

    if assisted:
        editor.predict()
        assert editor.meta["label_source"] == "model_pseudo"
        assert editor.meta["review_status"] == "pending"
        _capture(window, out / "prelabel.png")
        key("KeyPress-5")
        editor.layer.set("全部（擦除）")
        editor.radius.set(70)
        for point in [(1195, 825), (1288, 845), (876, 694), (754, 825), (1040, 746)]:
            click(*point)
        editor.radius.set(18)
        editor.layer.set("外边缘")
    key("KeyPress-1")
    key("KeyPress-x")
    for point in [(531, 875), (784, 894), (1055, 910), (1260, 916), (1400, 925),
                  (1416, 900), (1418, 810), (1390, 685), (1379, 587), (1394, 351), (1190, 326)]:
        click(*point)
    key("Return")
    assert editor.ann["shapes"][-1]["side"] == -1
    assert editor.masks["outer"][906, 1100] and editor.masks["inner"][894, 1100]
    assert not editor.masks["outer"][918, 1100]
    key("KeyPress-2")
    click(1400, 925)
    click(1394, 351)
    assert editor.masks["corner"][925, 1400] and editor.masks["corner"][351, 1394]
    key("KeyPress-6")
    for point in [(445, 872), (510, 822), (551, 849), (531, 899), (460, 905)]:
        click(*point)
    key("Return")
    assert editor.masks["ignore"][861, 500]
    key("Control-z")
    assert editor.ann["shapes"][-1]["type"] == "corner"
    key("Control-y")
    assert editor.ann["shapes"][-1]["layer"] == "ignore"
    key("Control-s")
    assert not editor.dirty and editor.meta["review_status"] == "pending"
    if assisted:
        assert editor.meta["initial_label_source"] == "model_pseudo"
    else:
        editor.selection.current(1)
        editor.selection.event_generate("<<ComboboxSelected>>")
    _capture(window, out / ("corrected.png" if assisted else "manual.png"))
    annotation = editor.ann
    key("KeyPress-d")
    assert editor.meta["sample_id"] != sid
    key("KeyPress-a")
    assert editor.ann == annotation
    editor.review("reviewed")
    editor.close()

    window = gui.create_window()
    editor = gui.Editor(window, root, MODEL)
    editor.open(editor.ids.index(sid))
    window.update()
    assert editor.ann == annotation and editor.meta["review_status"] == "reviewed"
    try:
        editor.predict()
    except ValueError as exc:
        assert "保留" in str(exc)
    else:
        raise AssertionError("Allowed overwriting a reviewed sample")
    counts = {k: int(np.count_nonzero(v)) for k, v in editor.masks.items()}
    editor.close()
    check = subprocess.run(
        [sys.executable, "-m", "towel_features", "validate-dataset", "--root", str(root)],
        capture_output=True, text=True, check=True,
    )
    return dict(simulated_review=True, reopened=True, overwrite_blocked=True, pixels=counts,
                initial_source=editor.meta.get("initial_label_source", "none"),
                label_source=editor.meta["label_source"], validation=check.stdout.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/annotation_check"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    inputs = {str(path): _digest(path) for path in (PHOTO, NEXT, MODEL)}
    with tempfile.TemporaryDirectory() as tmp:
        manual = _exercise(Path(tmp) / "manual", out, False)
        assisted = _exercise(Path(tmp) / "assisted", out, True)
    assert all(_digest(Path(path)) == digest for path, digest in inputs.items())
    report = dict(python=platform.python_version(), platform=platform.system(), tk=gui.tk.TkVersion,
                  inputs_sha256=inputs, temporary_edits=True, human_ground_truth=False,
                  manual=manual, assisted=assisted)
    data.write_json(out / "check.json", report)
    print(report)


if __name__ == "__main__":
    main()
