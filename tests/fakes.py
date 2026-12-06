"""Hardware doubles shared by collection tests."""

import time

import cv2
import numpy as np


class FakeCapture:
    def __init__(self):
        self.active = True

    def set(self, *args):
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: 64, cv2.CAP_PROP_FRAME_HEIGHT: 48, cv2.CAP_PROP_FPS: 30}.get(prop, 0)

    def grab(self):
        time.sleep(0.003)
        return self.active

    def retrieve(self):
        return True, np.full((48, 64, 3), 120, dtype=np.uint8)

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def release(self):
        self.active = False


class FakeSerial:
    def __init__(self, missing_node=False, node_count=8, node_info=None):
        self.buffer = bytearray()
        self.base = time.perf_counter_ns()
        self.sequence = 0
        self.missing_node = missing_node
        self.node_count = node_count
        # node -> NODE_HEALTH fields such as fw_build/gyro_fs_dps/accel_fs_g (V4 firmware).
        self.node_info = node_info or {}

    def stamp(self):
        return 2_000_000 + (time.perf_counter_ns() - self.base) // 1000

    @property
    def in_waiting(self):
        return len(self.buffer)

    def write(self, data):
        sequence = int(data.decode().strip().split(",")[1])
        stamp = self.stamp()
        self.buffer.extend(f"PC_SYNC_RESP,{sequence},{stamp},{stamp}\n".encode())
        return len(data)

    def read(self, size):
        if not self.buffer:
            time.sleep(0.003)
            stamp = self.stamp()
            for node in range(1, self.node_count + 1 - int(self.missing_node)):
                self.buffer.extend(f"DATA,{node},{self.sequence},{stamp},{stamp},{stamp // 25},{stamp - 1000},0,1,2,3,4,5\n".encode())
                if node in self.node_info and self.sequence % 10 == 0:
                    fields = ",".join(f"{key}={value}" for key, value in self.node_info[node].items())
                    self.buffer.extend(f"I (1) gateway: NODE_HEALTH,node={node},link=online,{fields}\n".encode())
            self.sequence += 1
        chunk = bytes(self.buffer[:size])
        del self.buffer[:size]
        return chunk

    def close(self):
        pass
