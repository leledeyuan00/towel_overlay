import csv
import io
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from PIL import Image

from docs.extract_mcap import CAMERAS, export


def packet_type():
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    file = descriptor_pb2.FileDescriptorProto(name="camera.proto", syntax="proto3")
    field = descriptor_pb2.FieldDescriptorProto
    header = file.message_type.add(name="Header")
    header.field.add(name="stamp", number=1, type=field.TYPE_UINT64)
    image = file.message_type.add(name="Image")
    image.field.add(name="header", number=1, type=field.TYPE_MESSAGE, type_name=".Header")
    for number, name in enumerate(("rows", "cols", "channels"), 2):
        image.field.add(name=name, number=number, type=field.TYPE_UINT32)
    image.field.add(name="encoded_format", number=5, type=field.TYPE_STRING)
    image.field.add(name="data", number=6, type=field.TYPE_BYTES)
    packet = file.message_type.add(name="RGBD")
    packet.field.add(name="rgb", number=1, type=field.TYPE_MESSAGE, type_name=".Image")
    packet.field.add(name="depth", number=2, type=field.TYPE_BYTES)
    descriptor = descriptor_pool.DescriptorPool().Add(file)
    return message_factory.GetMessageClass(descriptor.message_types_by_name["RGBD"])


@unittest.skipUnless(find_spec("mcap_protobuf"), "optional MCAP dependencies")
class TestExtractMcap(unittest.TestCase):
    def setUp(self):
        from mcap_protobuf.writer import Writer

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "source"
        self.out = Path(tmp.name) / "rgb"
        scene = self.root / "batch" / "scene_1"
        data = scene / "data"
        data.mkdir(parents=True)
        (self.root / "selection.txt").write_text("batch/scene_1\n")
        mapping = {f"CAMID_{i}": camera for i, camera in enumerate(CAMERAS)}
        (scene / "metadata.json").write_text(json.dumps({"camera_info": mapping}))
        chunks = [{"filename": name} for name in ("b.mcap", "a.mcap")]
        (data / "mcap_index.json").write_text(json.dumps(chunks))
        buf = io.BytesIO()
        Image.new("RGB", (8, 6), "red").save(buf, "JPEG")
        self.jpeg = buf.getvalue()
        packet = packet_type()(depth=b"not RGB")
        packet.rgb.rows, packet.rgb.cols, packet.rgb.channels = 6, 8, 3
        packet.rgb.encoded_format, packet.rgb.data = "jpg", self.jpeg
        times = {}
        for i, chunk in enumerate(chunks):
            with Writer(str(data / chunk["filename"])) as writer:
                for cam in range(3 - i):
                    topic = f"nmx/hal/camera/camid_{cam}/rgbd"
                    t = 1793672118949554878 + i * 10 + cam
                    times.setdefault(topic, []).append(t)
                    packet.rgb.header.stamp = t - 5
                    writer.write_message(topic, packet, log_time=t, publish_time=t - 1)
        self.timestamps = scene / "timestamps.json"
        self.timestamps.write_text(json.dumps(times))

    def test_async_cameras_across_chunks(self):
        export(self.root, self.out, 1)
        with (self.out / "frames.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows[3]["frame"], "1")
        self.assertEqual(rows[3]["stamp_ns"], "1793672118949554883")
        for row in rows:
            self.assertEqual((self.out / row["path"]).read_bytes(), self.jpeg)
        self.assertEqual(len(list(self.out.glob("samples/*/*.jpg"))), 3)
        with self.assertRaises(FileExistsError):
            export(self.root, self.out, 1)

    def test_bad_index_does_not_publish_partial_export(self):
        times = json.loads(self.timestamps.read_text())
        next(iter(times.values()))[-1] += 1
        self.timestamps.write_text(json.dumps(times))
        with self.assertRaisesRegex(ValueError, "timestamp mismatch"):
            export(self.root, self.out, 1)
        self.assertFalse(self.out.exists())
