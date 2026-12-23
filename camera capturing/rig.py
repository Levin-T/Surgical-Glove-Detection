"""Starts the GRATA cameras with the settings from capture_test.py and hands out synchronized framesets.

A pipeline fills a frameset that is missing a stream with the last frame it has of
that stream, so when a camera drops color frames, wait_for_frames keeps returning the
same color image (same timestamp) next to new depth. grab() only accepts framesets
whose color and depth are both newer than the ones it handed out before, and counts
what it had to throw away in self.stats.
"""

import time

import pyrealsense2 as rs

from capture_test import (COLOR_HEIGHT, COLOR_WIDTH, DEPTH_HEIGHT, DEPTH_WIDTH, DISPARITY_SHIFT, FPS,
                          MASTER, MAX_JITTER_MS, SERIALS, SLAVE, WARMUP_S, configure,
                          enable_advanced_mode, set_disparity_shift)

MAX_SYNC_READS = 10 * FPS  # framesets read per camera while matching before giving up


class OutOfSync(RuntimeError):
    pass


class Rig:
    def __init__(self):
        self.serials = sorted(SERIALS)  # cam<k> order: cam0 is the lowest serial
        self.pipelines = {}
        self.last = {}  # serial -> (color timestamp, depth timestamp) of the last frameset handed out
        self.last_numbers = {}  # serial -> (color frame number, depth frame number)
        self.stats = {sn: {"stale": 0, "incomplete": 0, "color_dropped": 0, "depth_dropped": 0,
                           "unmatched": 0} for sn in self.serials}

    def start(self):
        devices = enable_advanced_mode(rs.context())
        missing = [sn for sn in SERIALS if sn not in devices]
        if missing:
            raise SystemExit(f"cameras not detected: {', '.join(missing)}")
        for index, serial in enumerate(SERIALS):
            configure(devices[serial], MASTER if index == 0 else SLAVE)
            set_disparity_shift(devices[serial], DISPARITY_SHIFT)

        ctx = rs.context()
        for serial in reversed(SERIALS):  # slaves first, master last
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.depth, DEPTH_WIDTH, DEPTH_HEIGHT, rs.format.z16, FPS)
            cfg.enable_stream(rs.stream.color, COLOR_WIDTH, COLOR_HEIGHT, rs.format.bgr8, FPS)
            pipe = rs.pipeline(ctx)
            pipe.start(cfg)
            self.pipelines[serial] = pipe
        print(f"Warming up for {WARMUP_S:.0f} s")
        time.sleep(WARMUP_S)

    def cameras(self):
        """Factory color intrinsics and depth scale per camera, in cam<k> order."""
        cameras = []
        for serial in self.serials:
            profile = self.pipelines[serial].get_active_profile()
            i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            cameras.append({
                "serial": serial,
                "K": [[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]],
                "dist": list(i.coeffs),
                "depth_scale": profile.get_device().first_depth_sensor().get_depth_scale(),
            })
        return cameras

    def drop_queued(self):
        """Throws away frames that piled up while nobody was reading."""
        for pipe in self.pipelines.values():
            while pipe.poll_for_frames():
                pass

    def next_fresh(self, serial):
        """The next frameset of one camera whose color and depth are both new."""
        stats = self.stats[serial]
        while True:
            frames = self.pipelines[serial].wait_for_frames(5000)
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            if not color or not depth:
                stats["incomplete"] += 1
                continue
            last_color, last_depth = self.last.get(serial, (float("-inf"), float("-inf")))
            if color.get_timestamp() <= last_color or depth.get_timestamp() <= last_depth:
                stats["stale"] += 1
                continue
            return frames

    def accept(self, serial, frames):
        """Remembers what was handed out and counts frames the camera skipped since then."""
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        numbers = (color.get_frame_number(), depth.get_frame_number())
        if serial in self.last_numbers:
            for key, new, old in zip(("color_dropped", "depth_dropped"), numbers, self.last_numbers[serial]):
                if new > old + 1:
                    self.stats[serial][key] += new - old - 1
        self.last_numbers[serial] = numbers
        self.last[serial] = (color.get_timestamp(), depth.get_timestamp())

    def grab(self):
        """The next fresh framesets whose color timestamps agree within MAX_JITTER_MS.

        Returns ({serial: frameset}, color timestamps in cam<k> order). A camera that is
        behind is read again until it catches up, instead of throwing away all cameras.
        """
        framesets = {sn: self.next_fresh(sn) for sn in self.serials}
        for _ in range(MAX_SYNC_READS * len(self.serials)):
            times = [framesets[sn].get_color_frame().get_timestamp() for sn in self.serials]
            if max(times) - min(times) <= MAX_JITTER_MS:
                for sn in self.serials:
                    self.accept(sn, framesets[sn])
                return framesets, times
            behind = self.serials[times.index(min(times))]
            self.stats[behind]["unmatched"] += 1
            framesets[behind] = self.next_fresh(behind)
        raise OutOfSync(f"no framesets within {MAX_JITTER_MS} ms after {MAX_SYNC_READS} reads per camera, "
                        "is the sync cable connected?")

    def stop(self):
        for pipe in self.pipelines.values():
            pipe.stop()
