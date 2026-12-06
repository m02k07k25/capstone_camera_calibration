"""Capture gateway/node serial logs without cameras or a GUI (requires pyserial)."""
import argparse
import concurrent.futures
import json
import re
import statistics
import time
from collections import Counter
from pathlib import Path

import serial

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def capture(port, baud, seconds, output, gateway=False, warmup=0):
    conn = serial.Serial()
    conn.port, conn.baudrate, conn.timeout = port, baud, 0.05
    conn.dtr = conn.rts = False
    conn.write_timeout = 0.5
    result = {"port": port, "baud": baud, "duration_requested_s": seconds, "warmup_s": warmup}
    counts, valid, packets = Counter(), Counter(), {}
    health, health_records, other, sync_rtt = [], [], [], []
    pending, requests = bytearray(), {}
    total_bytes = total_lines = 0
    start = time.monotonic()
    next_sync = start
    seq = 0
    measurement_requests = 0
    try:
        conn.open()
        start = time.monotonic()
        with (output / f"serial_{port}.log").open("wb") as raw:
            while time.monotonic() - start < seconds + warmup:
                now = time.monotonic()
                measuring = now - start >= warmup
                if gateway and now >= next_sync:
                    requests[seq] = time.monotonic_ns()
                    conn.write(f"PC_SYNC_REQ,{seq}\n".encode())
                    seq += 1
                    measurement_requests += int(measuring)
                    next_sync = now + 1
                chunk = conn.read(min(65536, max(1, conn.in_waiting)))
                if not chunk:
                    continue
                raw.write(chunk)
                if measuring:
                    total_bytes += len(chunk)
                pending.extend(chunk)
                if len(pending) > 65536 and b"\n" not in pending:
                    raise RuntimeError("No serial line terminators; verify the gateway console baud rate")
                while b"\n" in pending:
                    line, _, rest = pending.partition(b"\n")
                    pending = bytearray(rest)
                    text = ANSI.sub("", line.decode("utf-8", errors="replace")).strip()
                    if measuring:
                        total_lines += 1
                    if text.startswith("DATA,"):
                        fields = text.split(",")
                        try:
                            if len(fields) != 13:
                                raise ValueError("unexpected DATA fields")
                            node, packet_seq = int(fields[1]), int(fields[2])
                            if not measuring:
                                continue
                            counts[node] += 1
                            valid[node] += int(int(fields[6]) >= 0)
                            packets.setdefault(node, set()).add(packet_seq)
                        except ValueError:
                            other.append(text)
                    elif text.startswith("PC_SYNC_RESP,"):
                        fields = text.split(",")
                        try:
                            sent = requests.pop(int(fields[1]), None)
                            if sent is not None and measuring:
                                sync_rtt.append((time.monotonic_ns() - sent) / 1e6)
                        except (ValueError, IndexError):
                            other.append(text)
                    elif "HEALTH," in text or "IMU_RATE " in text or "TX_SUMMARY," in text:
                        health.append(text)
                        matches = list(re.finditer(r"(GATEWAY_HEALTH|NODE_TEST_HEALTH|NODE_HEALTH|TX_SUMMARY),", text))
                        if matches:
                            match = matches[-1]
                            record = {"kind": match.group(1), "host_elapsed_s": now - start,
                                      "in_measurement": measuring}
                            for field in text[match.end():].split(","):
                                if "=" in field:
                                    key, value = field.split("=", 1)
                                    try:
                                        value = float(value) if "." in value else int(value)
                                    except ValueError:
                                        pass
                                    record[key] = value
                            health_records.append(record)
                    elif text:
                        other.append(text)
            elapsed = time.monotonic() - start - warmup
        result.update(
            duration_s=elapsed, bytes=total_bytes, bytes_per_s=total_bytes / elapsed,
            lines=total_lines, samples=sum(counts.values()),
            samples_per_s=sum(counts.values()) / elapsed,
            nodes={str(n): {"samples": c, "samples_per_s": c / elapsed,
                            "clock_valid_samples": valid[n],
                            "distinct_packets_with_samples": len(packets[n])}
                   for n, c in sorted(counts.items())},
            pc_sync_requests=measurement_requests, pc_sync_responses=len(sync_rtt),
            pc_sync_roundtrip_ms=({"median": statistics.median(sync_rtt),
                                   "max": max(sync_rtt)} if sync_rtt else None),
            health=health, health_records=health_records, other_lines=other[-100:],
        )
    except (serial.SerialException, OSError, RuntimeError) as exc:
        result["error"] = str(exc)
    finally:
        conn.close()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gateway", default="COM3")
    parser.add_argument("--node", default="COM13")
    parser.add_argument("--baud", type=int, default=921600)
    parser.add_argument("--seconds", type=float, default=45)
    parser.add_argument("--warmup", type=float, default=0, help="Read logs before the measurement window")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seconds <= 0 or args.warmup < 0 or args.gateway == args.node:
        parser.error("duration must be positive and ports must differ")
    args.output.mkdir(parents=True, exist_ok=True)
    ports = [(args.gateway, True)] + ([(args.node, False)] if args.node else [])
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ports)) as pool:
        futures = [pool.submit(capture, port, args.baud, args.seconds, args.output, gateway, args.warmup)
                   for port, gateway in ports]
        results = [future.result() for future in futures]
    (args.output / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    for result in results:
        print(json.dumps({k: v for k, v in result.items() if k not in {"health", "health_records", "other_lines"}}, ensure_ascii=True))
        for line in result.get("health", [])[-10:]:
            print(line)
        for line in result.get("other_lines", [])[-5:]:
            print(line)
    if any("error" in result for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
