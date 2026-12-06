from datetime import datetime,timedelta,timezone
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import time
import unittest


class OvernightQueueTests(unittest.TestCase):
    def test_finalization_stops_only_its_running_job_and_runs_finalizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);marker=folder/'final.txt';now=datetime.now(timezone.utc)
            plan={'not_before':(now-timedelta(seconds=1)).isoformat(),
                'finalize_after':(now+timedelta(seconds=1)).isoformat(),
                'deadline':(now+timedelta(seconds=2.5)).isoformat(),'poll_seconds':.05,
                'jobs':[{'id':'long','argv':[sys.executable,'-c','import time; time.sleep(20)'],'cwd':str(folder)}],
                'final_jobs':[{'id':'final','argv':[sys.executable,'-c',
                    f'from pathlib import Path; Path({str(marker)!r}).write_text("done")'],'cwd':str(folder)}]}
            path=folder/'queue.json';path.write_text(json.dumps(plan))
            script=Path(__file__).resolve().parents[1]/'tools/overnight_queue.py'
            child=subprocess.Popen([sys.executable,str(script),str(path)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            try:
                out,err=child.communicate(timeout=8)
                self.assertEqual(child.returncode,0,out.decode()+err.decode())
                self.assertTrue(marker.exists())
                state=json.loads((folder/'queue_state.json').read_text())
                self.assertTrue(state['finished']['long']['stopped_for_finalization'])
                self.assertEqual(state['finished']['final']['returncode'],0)
            finally:
                if child.poll() is None:child.kill();child.wait()

    def test_queued_process_cannot_start_before_reserved_slot(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);marker=folder/'ran.txt';now=datetime.now(timezone.utc)
            plan={'not_before':(now+timedelta(seconds=1.5)).isoformat(),
                  'deadline':(now+timedelta(seconds=3.5)).isoformat(),'poll_seconds':.05,
                  'jobs':[{'id':'toy','argv':[sys.executable,'-c',
                       f'from pathlib import Path; Path({str(marker)!r}).write_text("ran")'], 'cwd':str(folder)}]}
            path=folder/'queue.json';path.write_text(json.dumps(plan))
            script=Path(__file__).resolve().parents[1]/'tools/overnight_queue.py'
            child=subprocess.Popen([sys.executable,str(script),str(path)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            try:
                time.sleep(.8);self.assertFalse(marker.exists())
                stdout,stderr=child.communicate(timeout=7)
                self.assertEqual(child.returncode,0,stdout.decode()+stderr.decode())
                self.assertTrue(marker.exists())
                state=json.loads((folder/'queue_state.json').read_text())
                self.assertEqual(state['finished']['toy']['returncode'],0)
            finally:
                if child.poll() is None:child.kill();child.wait()


if __name__=='__main__':unittest.main()
