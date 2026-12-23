"""Complete and independently verify files after native Kit exits."""
import json
from pathlib import Path
from icl001_finalize import finalize
from validate_output import validate

def complete_episode(output):
    output=Path(output);p=output/'result.json';result=json.loads(p.read_text())
    if result.get('status')!='completed' or not result.get('robot_task_success'):
        raise ValueError('Cannot finalize an unsuccessful physical episode')
    result['video_alignment']=finalize(output,result['frames'])
    p.write_text(json.dumps(result,indent=2)+'\n')
    from icl001_t32_json import align_episode
    align_episode(output)
    result=json.loads(p.read_text())
    validation=validate(output)
    result.update(output_complete=bool(validation['passed']),accepted=bool(validation['passed']))
    p.write_text(json.dumps(result,indent=2)+'\n')
    (output/'ICL001_episode_000.json').write_text(json.dumps(result,indent=2)+'\n')
    if not validation['passed']:raise ValueError('Output validation failed')
    return result
if __name__=='__main__':
    import sys
    result=complete_episode(sys.argv[1]);print(json.dumps({'accepted':result['accepted'],'frames':result['frames']}))
