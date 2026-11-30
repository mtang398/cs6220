from pathlib import Path
import json,subprocess,time
HERE=Path(__file__).resolve().parent
STATE=HERE/'state.json'
ROOT=HERE.parents[3]
while Path('/proc/187121').exists():
    if not Path('/proc/187121/cmdline').read_bytes(): break
    time.sleep(10)
prior=json.loads((ROOT/'results/iterativecur/paper/g7jac200-five-queue.json').read_text())
state=json.loads(STATE.read_text())
if prior['status']!='completed':
    state['status']='baseline_queue_requires_review';STATE.write_text(json.dumps(state,indent=2)+'\n');raise SystemExit(1)
with (HERE/'launcher.log').open('wb') as log:
    process=subprocess.Popen(state['command'],cwd=HERE/'build',stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    state.update(status='running',matlab_pid=process.pid);STATE.write_text(json.dumps(state,indent=2)+'\n')
    code=process.wait()
state.update(status='passed' if code==0 else 'failed',exit_code=code);STATE.write_text(json.dumps(state,indent=2)+'\n')
