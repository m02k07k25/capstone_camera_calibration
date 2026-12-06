"""Compile and exercise the actual gateway C code with SDK I/O stubbed out."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which('gcc'), 'Native gcc is required for firmware regression tests')
class GatewayFirmwareTests(unittest.TestCase):
    def test_full_node_queue_discards_oldest_without_blocking(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / 'freertos').mkdir()
            (directory / 'freertos/queue.h').write_text('', encoding='utf8')
            binary = directory / 'node_queue.exe'
            result = subprocess.run([shutil.which('gcc'), '-std=c11', '-Wall', '-Wextra', '-Werror',
                                     '-I', str(directory), str(ROOT / 'tests/firmware_node_queue.c'),
                                     '-o', str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_restart_recovers_without_breaking_reordering_or_wrap(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            firmware = ROOT / 'boards/esp32/main/espnow_gateway.c'
            # SDK headers all share the host substitutes; project headers stay real.
            for name in re.findall(r'^#include "([^"]+)"', firmware.read_text(encoding='utf8'), re.M):
                if name.startswith('espnow_'):
                    continue
                header = directory / name
                header.parent.mkdir(parents=True, exist_ok=True)
                header.write_text('#include "firmware_gateway_stubs.h"\n', encoding='utf8')
            binary = directory / 'gateway_recovery.exe'
            compiled = subprocess.run([
                shutil.which('gcc'), '-std=c11', '-w', '-ffunction-sections', '-fdata-sections',
                '-I', str(directory), '-I', str(ROOT / 'tests'),
                str(ROOT / 'tests/firmware_gateway_recovery.c'), '-Wl,--gc-sections', '-o', str(binary),
            ], capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            result = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
