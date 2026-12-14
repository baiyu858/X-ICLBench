"""Remove the recorder's unpaired warmup frame, then validate all modalities."""
import json,subprocess
from pathlib import Path
from icl061_modalities import VIDEO_FILES

def finalize(out,expected_frames):
    out=Path(out);changes=[]
    prior=json.loads((out/'video_alignment.json').read_text()) if (out/'video_alignment.json').exists() else None
    for filename in VIDEO_FILES.values():
        video=out/filename
        count=int(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames','-of','csv=p=0',str(video)],text=True).strip())
        if count==expected_frames:
            continue
        if count!=expected_frames+1:
            raise ValueError(f'{filename}: unexpected {count} frames, expected {expected_frames}+one warmup')
        aligned=out/('aligned_'+filename)
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(video),'-vf','trim=start_frame=1,setpts=PTS-STARTPTS','-an','-c:v','libx264','-preset','fast','-crf','0',str(aligned)],check=True)
        raw=out/'warmup_video';raw.mkdir(exist_ok=True)
        video.rename(raw/filename);aligned.rename(video)
        changes.append({'file':filename,'removed':'first warmup frame','original_frames':count,'aligned_frames':expected_frames,'original':str(Path('warmup_video')/filename)})
    record=prior if not changes and prior else {'operation':'remove_unpaired_recorder_warmup','lossless_reencode':True,'changes':changes}
    (out/'video_alignment.json').write_text(json.dumps(record,indent=2)+'\n')
    return record

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('output',type=Path);args=parser.parse_args()
    result=json.loads((args.output/'result.json').read_text())
    print(json.dumps(finalize(args.output,result['frames']),indent=2))
