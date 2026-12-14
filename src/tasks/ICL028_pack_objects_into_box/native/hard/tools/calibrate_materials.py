"""One fixed first-pass material calibration, preserving shared room and lights."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[3]

def linear(a):
    a=np.asarray(a,float);return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)

def srgb(a):
    a=np.asarray(a,float);return np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055)

def main():
    measurements=json.loads((ROOT/'reports/material_color_measurement.json').read_text())
    path=ROOT/'configs/task_spec.json';spec=json.loads(path.read_text())
    for item in spec['objects']:
        m=measurements[item['label']]
        human=linear(np.array(m['human_rgb'])/255);simulation=linear(np.array(m['simulation_rgb'])/255)
        color=srgb(np.clip(linear(item['color_srgb'])*human/np.maximum(simulation,.001),0,1))
        item['material_color_srgb']=np.round(color,6).tolist()
    spec['material_calibration']='First-pass linear-light radiometric ratio from fixed-lighting simulation to human015 surface medians; pending rendered verification'
    path.write_text(json.dumps(spec,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({o['label']:o['material_color_srgb'] for o in spec['objects']},indent=2))

if __name__=='__main__':main()
