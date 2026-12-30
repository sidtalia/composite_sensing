"""A recording of dora messages: files 0000.dora, 0001.dora, ... of records
  u32 length of the id, id, i64 arrival time (ns, host clock), u64 length of the message, message (Arrow IPC stream)
A file cut off by a crash or power loss is good up to its last whole record.

Images are packed. Gray and color: H.265 from the Jetson's encoder (lossy), in the field `h265`; the two
images of a stereo_frame are one picture, left above right. Depth: `depth_zstd`, whole millimetres, lossless."""
import heapq
import struct
from collections import deque
from pathlib import Path

import cv2
import gi
import numpy as np
import pyarrow as pa
import zstandard

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from perception_models.dora_io import encode  # noqa: E402

cv2.setNumThreads(1)  # its thread pool costs more than these small images gain
HEAD, TAIL = struct.Struct("<I"), struct.Struct("<qQ")
BITS_PER_PIXEL = 1.0  # of the video, per frame (see README). The encoder on JetPack 7 ignores its constant-quality options.
SECOND = 10**9
TO_VIDEO = np.rint(16 + np.arange(256) * 219 / 255).astype(np.uint8)  # the encoder clips luma to 16..235
FROM_VIDEO = np.clip(np.rint((np.arange(256) - 16.0) * 255 / 219), 0, 255).astype(np.uint8)
ENCODER = ("nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! nvv4l2h265enc bitrate={} iframeinterval=60 idrinterval=60 "
           "insert-sps-pps=true ! h265parse ! video/x-h265,stream-format=byte-stream,alignment=au")
DECODER = "h265parse ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=I420"


class Codec:
    """One video stream through GStreamer: push() pictures or packets, pop() the results in the same order."""

    def __init__(self, caps, elements):
        Gst.init(None)
        self.pipe = Gst.parse_launch(
            f"appsrc name=i format=time caps={caps} ! {elements} ! appsink name=o sync=false max-buffers=0")
        self.i, self.o, self.n = self.pipe.get_by_name("i"), self.pipe.get_by_name("o"), 0
        self.pipe.set_state(Gst.State.PLAYING)

    def push(self, data):
        buf = Gst.Buffer.new_wrapped(data)
        buf.pts = self.n * SECOND // 60
        self.n += 1
        self.i.emit("push-buffer", buf)

    def pop(self, wait_s):
        """None: nothing yet."""
        sample = self.o.emit("try-pull-sample", int(wait_s * SECOND))
        if sample is None:
            if (err := self.pipe.get_bus().pop_filtered(Gst.MessageType.ERROR)):
                raise RuntimeError(f"video codec: {err.parse_error()}")
            return None
        buf = sample.get_buffer()
        return buf.extract_dup(0, buf.get_size())

    def finish(self):
        """No more input: pop() returns what is left."""
        self.i.emit("end-of-stream")

    def __del__(self):
        self.pipe.set_state(Gst.State.NULL)


def fields(value):
    """The body of a message as {name: array}, and the message type."""
    body = value.field("body")
    return {f.name: body.field(i) for i, f in enumerate(body.type)}, value.field("_type")[0].as_py()


def message(type_name, cols):
    body = pa.StructArray.from_arrays(list(cols.values()), names=list(cols))
    return pa.StructArray.from_arrays([pa.array([type_name]), pa.array([1], pa.int64()), body], names=["_type", "_v", "body"])


def tree(value):
    """A Python value as a message field."""
    return encode("", {"x": value}).field("body").field("x")


def nd(col):
    """The array in a message field, without a copy."""
    shape = col.field("shape")[0].as_py()
    return np.frombuffer(col.field("data")[0].as_buffer(), np.dtype(col.field("dtype")[0].as_py())).reshape(shape)


class Writer:
    """add() is quick and may be called while another thread is in write_next()."""

    def __init__(self, directory, file_bytes=2 << 30):
        self.dir, self.file_bytes, self.f, self.n = Path(directory), file_bytes, None, 0
        self.dir.mkdir(parents=True, exist_ok=False)  # never write into an old recording
        self.todo, self.codecs, self.zstd = deque(), {}, zstandard.ZstdCompressor(level=1)
        self.bytes = {}

    def add(self, name, arrival_ns, value):
        cols, kind = fields(value)
        video = None
        if kind == "stereo_frame":
            gray = np.concatenate([nd(cols.pop("left")), nd(cols.pop("right"))])
            h, w = gray.shape
            video = cv2.LUT(gray, TO_VIDEO).tobytes() + bytes([128]) * (h * w // 2)
        elif kind == "camera_frame" and "rgb" in cols:
            rgb = nd(cols.pop("rgb"))
            h, w = rgb.shape[:2]
            video = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV_I420).tobytes()
        elif kind == "camera_frame" and "depth" in cols:
            mm = np.rint(nd(cols.pop("depth")) * 1000).astype("<u2")
            cols["depth_zstd"] = tree({"data": self.zstd.compress(mm.tobytes()), "shape": list(mm.shape)})
        if video:
            cols["size"] = tree([h, w])
            if name not in self.codecs:
                self.codecs[name] = Codec(f"video/x-raw,format=I420,width={w},height={h},framerate=60/1",
                                          ENCODER.format(int(BITS_PER_PIXEL * w * h * 60)))
            self.codecs[name].push(video)
        self.todo.append((name, arrival_ns, kind, cols, bool(video), value))

    def write_next(self, wait_s=0.1):
        """Write the oldest message. False: none, or its picture is still in the encoder."""
        if not self.todo:
            return False
        name, arrival_ns, kind, cols, video, value = self.todo[0]
        if video:
            if (packet := self.codecs[name].pop(wait_s)) is None:
                return False
            cols["h265"] = tree(packet)
        self.todo.popleft()
        if video or "depth_zstd" in cols:
            value = message(kind, cols)
        sink = pa.BufferOutputStream()
        batch = pa.record_batch([value], names=["m"])
        with pa.ipc.new_stream(sink, batch.schema) as w:
            w.write_batch(batch)
        data, key = sink.getvalue(), name.encode()
        if self.f is None or self.f.tell() > self.file_bytes:
            if self.f:
                self.f.close()
            self.f = open(self.dir / f"{self.n:04d}.dora", "wb", buffering=1 << 20)
            self.n += 1
        self.f.write(HEAD.pack(len(key)) + key + TAIL.pack(arrival_ns, data.size))
        self.f.write(data)
        self.bytes[name] = self.bytes.get(name, 0) + data.size
        return True

    def close(self):
        """Write what is left. No add() after this."""
        for c in self.codecs.values():
            c.finish()
        while self.todo:
            if not self.write_next(5.0):
                raise RuntimeError(f"the encoder gave nothing for {self.todo[0][0]}")
        if self.f:
            self.f.close()


def records(directory):
    """(id, arrival_ns, message) in the order they arrived, from all writers: each has its own folder."""
    folders = sorted({f.parent for f in Path(directory).rglob("*.dora")})
    if not folders:
        raise FileNotFoundError(f"no *.dora files in {directory}")
    yield from heapq.merge(*map(records_of_one, folders), key=lambda r: r[1])


def records_of_one(folder):
    for file in sorted(folder.glob("*.dora")):
        with open(file, "rb") as f:
            while len(h := f.read(4)) == 4:
                name = f.read(HEAD.unpack(h)[0])
                tail = f.read(TAIL.size)
                if len(tail) < TAIL.size:
                    break
                arrival, size = TAIL.unpack(tail)
                data = f.read(size)
                if len(data) < size:
                    break
                with pa.ipc.open_stream(data) as r:
                    yield name.decode(), arrival, r.read_next_batch().column(0)


def read(directory):
    """(id, arrival_ns, type, fields) in the order they arrived, images unpacked. message(type, fields) is the message."""
    todo, codecs, zstd = deque(), {}, zstandard.ZstdDecompressor()

    def unpacked(wait_s):
        name, arrival, kind, cols = todo[0]
        if "h265" in cols:
            if (yuv := codecs[name].pop(wait_s)) is None:
                return None
            h, w = value_of(cols.pop("size"))
            del cols["h265"]
            yuv = np.frombuffer(yuv, np.uint8).reshape(h * 3 // 2, w)
            if kind == "stereo_frame":
                gray = cv2.LUT(yuv[:h], FROM_VIDEO)
                cols["left"], cols["right"] = tree(gray[: h // 2]), tree(gray[h // 2:])
            else:
                cols["rgb"] = tree(cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420))
        elif "depth_zstd" in cols:
            z = cols.pop("depth_zstd")
            mm = np.frombuffer(zstd.decompress(z.field("data")[0].as_py()), "<u2")
            cols["depth"] = tree((mm.astype("<f4") * np.float32(0.001)).reshape(value_of(z.field("shape"))))
        return todo.popleft()

    for name, arrival, value in records(directory):
        cols, kind = fields(value)
        if "h265" in cols:
            if name not in codecs:
                codecs[name] = Codec("video/x-h265,stream-format=byte-stream,alignment=au", DECODER)
            codecs[name].push(cols["h265"][0].as_py())
        todo.append((name, arrival, kind, cols))
        while todo and (item := unpacked(0 if len(todo) < 1000 else 5)):
            yield item
    for c in codecs.values():
        c.finish()
    while todo:
        if (item := unpacked(5)) is None:
            raise RuntimeError(f"the decoder gave nothing for {todo[0][0]}")
        yield item


def value_of(col):
    """A list of numbers from a message field."""
    v = col[0].as_py()
    return list(v["items"].values()) if isinstance(v, dict) else v


def shift(cols, dt_ns):
    """Move stamp and stamp_ns by dt_ns, and add shift_ns = dt_ns."""
    if "stamp_ns" in cols:
        ns = cols["stamp_ns"][0].as_py() + dt_ns
        cols["stamp_ns"] = pa.array([ns], pa.int64())
        if "stamp" in cols:
            cols["stamp"] = pa.array([ns * 1e-9], pa.float64())
        cols["shift_ns"] = pa.array([dt_ns], pa.int64())
