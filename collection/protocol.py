"""Gateway CSV framing and an auditable gateway -> host monotonic clock model."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
import re
import statistics


DATA_FIELDS = ("node_id", "packet_seq", "packet_tx_us", "gateway_rx_us",
               "sensor_timestamp_ticks", "sensor_gateway_us", "gyro_x", "gyro_y",
               "gyro_z", "accel_x", "accel_y", "accel_z")


class LineFramer:
    """A serial timeout may split a line; only newline terminates a record."""

    def __init__(self, limit: int = 4096):
        self.buffer = bytearray()
        self.limit = limit
        self.discarding = False
        self.oversized = 0

    def feed(self, chunk: bytes) -> list[str]:
        lines = []
        for part in chunk.splitlines(keepends=True):
            # splitlines also recognizes CR: strip CR only after a complete LF line.
            if not self.discarding:
                self.buffer.extend(part)
                if len(self.buffer) > self.limit:
                    self.buffer.clear()
                    self.discarding = True
                    self.oversized += 1
            if part.endswith(b"\n"):
                if not self.discarding:
                    lines.append(self.buffer.decode("utf-8", errors="replace").rstrip("\r\n"))
                self.buffer.clear()
                self.discarding = False
        return lines


def parse_data(line: str) -> dict[str, int]:
    values = line.split(",")
    if len(values) != len(DATA_FIELDS) + 1 or values[0] != "DATA":
        raise ValueError("DATA column count")
    if any(not v or v.strip() != v for v in values[1:]):
        raise ValueError("DATA whitespace/empty field")
    row = dict(zip(DATA_FIELDS, map(int, values[1:])))
    if not 1 <= row["node_id"] <= 8:
        raise ValueError("DATA node ID")
    for field in ("packet_seq", "sensor_timestamp_ticks"):
        if not 0 <= row[field] <= 0xFFFFFFFF:
            raise ValueError(f"DATA {field}")
    if row["packet_tx_us"] < 0 or row["gateway_rx_us"] < 0 or row["sensor_gateway_us"] < -1:
        raise ValueError("DATA timestamp")
    if any(not -32768 <= row[field] <= 32767 for field in DATA_FIELDS[6:]):
        raise ValueError("DATA raw int16")
    return row


def parse_health(line: str):
    line = re.sub(r"\x1b\[[0-9;]*m", "", line)
    for kind in ("GATEWAY_HEALTH", "NODE_HEALTH"):
        offset = line.find(kind + ",")
        if offset < 0:
            continue
        result = {}
        for token in line[offset + len(kind) + 1:].split(","):
            if "=" not in token:
                continue
            key, value = token.split("=", 1)
            try:
                result[key] = int(value)
            except ValueError:
                try:
                    number = float(value)
                    result[key] = number if math.isfinite(number) else value
                except ValueError:
                    result[key] = value
        return kind, result
    return None


@dataclass(frozen=True)
class ClockEstimate:
    model_id: int
    gateway_ref_ns: int
    host_ref_ns: int
    scale: float
    rtt_ns: int
    residual_ns: int
    points: int
    updated_host_ns: int

    def to_host(self, gateway_us: int) -> int:
        return self.host_ref_ns + round((gateway_us * 1000 - self.gateway_ref_ns) * self.scale)

    def as_dict(self):
        return asdict(self)


class ClockModel:
    """Fit centered midpoints from low-RTT exchanges; retain all raw exchanges elsewhere.

    PC p0 -> gateway g1,g2 -> PC p3. Network RTT subtracts gateway processing.
    Symmetric link delay is an assumption, not a hardware timestamp guarantee.
    """

    def __init__(self, max_rtt_ns: int):
        self.max_rtt_ns = max_rtt_ns
        self.samples = deque(maxlen=120)
        self.estimate: ClockEstimate | None = None
        self.version = 0

    def add(self, p0: int, g1_us: int, g2_us: int, p3: int) -> ClockEstimate:
        rtt = (p3 - p0) - (g2_us - g1_us) * 1000
        if p3 < p0 or g1_us < 0 or g2_us < g1_us or not 0 <= rtt <= self.max_rtt_ns:
            raise ValueError("invalid/excessive PC_SYNC RTT")
        gateway = (g1_us + g2_us) * 500
        host = (p0 + p3) // 2
        self.samples.append((gateway, host, rtt, p3))
        best_rtt = min(s[2] for s in self.samples)
        cutoff = best_rtt + max(1_000_000, best_rtt // 2)
        chosen = [s for s in self.samples if s[2] <= cutoff]
        anchor = min(chosen, key=lambda s: s[2])
        gx, hx = anchor[:2]
        scale = 1.0
        # Estimate drift only with a meaningful span. Center before float arithmetic.
        if len(chosen) >= 5 and chosen[-1][0] - chosen[0][0] >= 10_000_000_000:
            xs = [s[0] - gx for s in chosen]
            ys = [s[1] - hx for s in chosen]
            mx, my = statistics.mean(xs), statistics.mean(ys)
            variance = sum((x - mx) ** 2 for x in xs)
            candidate = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / variance
            if math.isfinite(candidate) and abs(candidate - 1.0) <= 0.002:
                scale = candidate
        offsets = [s[1] - hx - round((s[0] - gx) * scale) for s in chosen]
        correction = round(statistics.median(offsets))
        residual = max(abs(o - correction) for o in offsets)
        self.version += 1
        self.estimate = ClockEstimate(self.version, gx, hx + correction, scale, best_rtt,
                                      residual, len(self.samples), p3)
        return self.estimate
