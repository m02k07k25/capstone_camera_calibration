"""Run explicitly queued local GPU commands after the user's reserved research slot.

The queue is JSON, commands are argv arrays (no shell), and only this runner's
own process group is stopped at the deadline. Existing research processes are
never signalled. Jobs can be appended while the runner is waiting/running.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import signal
import subprocess
import sys
import time


def now():return datetime.now(timezone.utc)


def timestamp(value):return datetime.fromisoformat(value).astimezone(timezone.utc)


def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def stop_own_child(child):
    if child.poll() is not None:return
    try:os.killpg(child.pid,signal.SIGINT)
    except ProcessLookupError:return
    try:child.wait(timeout=45)
    except subprocess.TimeoutExpired:
        try:os.killpg(child.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        child.wait(timeout=15)


def main():
    def terminate(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,terminate)
    plan_path=Path(sys.argv[1]).resolve();folder=plan_path.parent
    state_path=folder/'queue_state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {'finished':{},'started_utc':now().isoformat()}
    child=None;log=None;current=None;plan=None;child_phase=None
    try:
        while True:
            try:plan=json.loads(plan_path.read_text())
            except (FileNotFoundError,json.JSONDecodeError):
                if plan is None:raise
            begin=timestamp(plan['not_before']);deadline=timestamp(plan['deadline'])
            finalizing=bool(plan.get('finalize_after') and now()>=timestamp(plan['finalize_after']))
            if child is not None and finalizing and child_phase!='final' and child.poll() is None:
                stop_own_child(child)
                state['finished'][current['id']]={'returncode':child.returncode,'stopped_for_finalization':True,'finished_utc':now().isoformat()}
                log.close();child=None;log=None;current=None
                state.pop('current_job',None);state.pop('child_pid',None)
            if child is not None and child.poll() is not None:
                state['finished'][current['id']]={'returncode':child.returncode,'finished_utc':now().isoformat()}
                log.close();child=None;log=None;current=None
                state.pop('current_job',None);state.pop('child_pid',None)
            if now()>=deadline:
                state['status']='deadline_reached'
                if child is not None:
                    stop_own_child(child)
                    state['finished'][current['id']]={'returncode':child.returncode,'stopped_at_deadline':True}
                save(state_path,state);return
            if now()<begin:
                state['status']='waiting_for_0300_kst';state['not_before']=plan['not_before']
            elif child is None:
                running_reserved=[]
                for pid in plan.get('wait_for_pids',[]):
                    try:os.kill(pid,0);running_reserved.append(pid)
                    except ProcessLookupError:pass
                if running_reserved:
                    state['status']='waiting_for_existing_research';state['reserved_pids']=running_reserved
                else:
                    available=plan.get('final_jobs',[]) if finalizing else plan.get('jobs',[])
                    ready=[job for job in available if job['id'] not in state['finished']
                           and all(state['finished'].get(dep,{}).get('returncode')==0 for dep in job.get('depends_on',[]))]
                    if not ready:state['status']='waiting_for_queued_work'
                    else:
                        current=ready[0];env=os.environ.copy();env.update(current.get('env',{}))
                        log_path=folder/(current['id']+'.log');log=log_path.open('a',buffering=1)
                        log.write('\nSTART '+now().isoformat()+'\n')
                        child=subprocess.Popen(current['argv'],cwd=current['cwd'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                        child_phase='final' if finalizing else 'regular'
                        state.update(status='running',current_job=current['id'],child_pid=child.pid,job_started_utc=now().isoformat())
            else:state['status']='running'
            state['updated_utc']=now().isoformat();state['phase']='final' if finalizing else 'regular'
            save(state_path,state);time.sleep(float(plan.get('poll_seconds',15)))
    finally:
        if child is not None and child.poll() is None:
            stop_own_child(child)
        if log is not None:log.close()


if __name__=='__main__':main()
