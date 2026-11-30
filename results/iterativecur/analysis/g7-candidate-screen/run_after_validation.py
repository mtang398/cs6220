from pathlib import Path
import json,subprocess,sys,time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
STATE=HERE/'queue-state.json'
validation=json.loads((ROOT/'results/iterativecur/analysis/new-cur-validation/state.json').read_text())
state=json.loads(STATE.read_text())
if validation['status']!='passed':
    state['status']='validation_requires_review';STATE.write_text(json.dumps(state,indent=2)+'\n');raise SystemExit(1)
state['status']='running';state['completed_tasks']=[];STATE.write_text(json.dumps(state,indent=2)+'\n')
for task in state['tasks']:
    command=[sys.executable,'scripts/run_iterativecur_tasks.py','--task',task,
             '--output',str(HERE/task),'--matlab','/mnt/c/Program Files/MATLAB/R2023b/bin/matlab.exe','--execute']
    process=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL)
    state.update(current_task=task,runner_pid=process.pid);STATE.write_text(json.dumps(state,indent=2)+'\n')
    code=process.wait()
    state['completed_tasks'].append({'task':task,'exit_code':code})
    STATE.write_text(json.dumps(state,indent=2)+'\n')
state['status']='finished';STATE.write_text(json.dumps(state,indent=2)+'\n')
