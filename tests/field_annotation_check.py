"""Opt-in visible Tk check on local reference photos; all edits are temporary."""

import argparse
import hashlib
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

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


def _exercise(root, out, assisted, checkpoint):
    window = gui.create_window()
    editor = gui.Editor(window, root, checkpoint, path=PHOTO)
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

    repeated = None
    if assisted:
        button = next(child for row in editor.side.winfo_children() for child in row.winfo_children()
                      if isinstance(child, gui.ttk.Button) and child["text"] == "模型预标当前")
        button.invoke()
        assert editor.meta["label_source"] == "model_pseudo"
        assert editor.meta["review_status"] == "pending"
        first = data.load_sample(root, sid)
        assert np.array_equal(first[0], data.read_rgb(PHOTO))
        assert first[3]["prelabel"]["checkpoint"] == checkpoint.name
        assert any(first[1][k].any() for k in data.LAYERS[:3])
        _capture(window, out / "prelabel.png")
        key("KeyPress-5")
        editor.radius.set(500)
        for y in (270, 810):
            for x in (350, 750, 1140):
                click(x, y)
        key("Control-s")
        assert not any(m.any() for m in data.load_sample(root, sid)[1].values())
        _capture(window, out / "cleared.png")
        with patch.object(gui.messagebox, "askyesno", return_value=False) as confirm:
            button.invoke()
            confirm.assert_not_called()
        rgb, masks, ann, meta = data.load_sample(root, sid)
        assert np.array_equal(first[0], rgb) and ann == first[2]
        assert all(np.array_equal(masks[k], first[1][k]) for k in data.LAYERS)
        assert meta["source"] == "real" and meta["review_status"] == "pending"
        assert meta["label_source"] == "model_pseudo" and meta["initial_label_source"] == "model_pseudo"
        assert meta["prelabel"]["previous_label_source"] == "manual"
        repeated = dict(device=str(editor.predictor.device), sample_id=sid, size=meta["image_size"],
                        source=meta["source"], label_source=meta["label_source"],
                        status=meta["review_status"], prelabel=meta["prelabel"],
                        pixels={k: int(np.count_nonzero(m)) for k, m in masks.items()},
                        all_layers_cleared=True, identical_masks=True, identical_rgb=True)
        _capture(window, out / "repeated.png")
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
    if not assisted:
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
    editor = gui.Editor(window, root, checkpoint)
    editor.open(editor.ids.index(sid))
    window.update()
    assert editor.ann == annotation and editor.meta["review_status"] == "reviewed"
    with patch.object(gui.messagebox, "askyesno", return_value=False) as confirm:
        editor.predict()
        confirm.assert_called_once()
    assert editor.ann == annotation and editor.meta["review_status"] == "reviewed"
    if assisted:
        original = data.load_sample(root, sid)
        with patch.object(gui.messagebox, "askyesno", return_value=True) as confirm:
            editor.predict()
            confirm.assert_called_once()
        assert editor.meta["review_status"] == "pending"
        assert editor.meta["prelabel"]["previous_review_status"] == "reviewed"
        editor.undo()
        editor.save()
        restored = data.load_sample(root, sid)
        assert original[2:] == restored[2:]
        assert all(np.array_equal(original[1][k], restored[1][k]) for k in data.LAYERS)
    counts = {k: int(np.count_nonzero(v)) for k, v in editor.masks.items()}
    editor.close()
    check = subprocess.run(
        [sys.executable, "-m", "towel_features", "validate-dataset", "--root", str(root)],
        capture_output=True, text=True, check=True,
    )
    return dict(simulated_review=True, reopened=True, overwrite_blocked=True, pixels=counts,
                repeat_prelabel=repeated,
                reprediction_undo_checked=assisted,
                initial_source=editor.meta.get("initial_label_source", "none"),
                label_source=editor.meta["label_source"], validation=check.stdout.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/annotation_check"))
    parser.add_argument("--checkpoint", type=Path, default=MODEL)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    inputs = {str(path): _digest(path) for path in (PHOTO, NEXT, args.checkpoint)}
    with tempfile.TemporaryDirectory() as tmp:
        manual = _exercise(Path(tmp) / "manual", out, False, args.checkpoint)
        assisted = _exercise(Path(tmp) / "assisted", out, True, args.checkpoint)
    assert all(_digest(Path(path)) == digest for path, digest in inputs.items())
    report = dict(python=platform.python_version(), platform=platform.system(), tk=gui.tk.TkVersion,
                  inputs_sha256=inputs, temporary_edits=True, human_ground_truth=False,
                  manual=manual, assisted=assisted)
    data.write_json(out / "check.json", report)
    print(report)


if __name__ == "__main__":
    main()
