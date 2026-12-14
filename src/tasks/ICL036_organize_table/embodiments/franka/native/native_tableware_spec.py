"""Native desktop task, replacing alarm with bowl and figurine with cup.

Legacy labels remain stable for native reward/parser compatibility. All scene
changes occur in a local layout copy before initialization; no runtime attachment.
"""
import copy
import json
from pathlib import Path
import numpy as np
from franka_config import table_top_z

INSTRUCTION = ('Place the mouse on the mouse pad, push the keyboard into the frame, '
               'place the cup on the stand, place the bowl on top of the drawer cabinet, '
               'then return both arms to their initial poses.')



def place_bowl_in_front_region(layout,common,assets,region):
    """Constrain the complete bowl footprint in world XY before physics starts."""
    from scipy.spatial.transform import Rotation
    def vertices(kind,item):
        folder=assets/f'Object/RoboDojo/{kind}/{item["category"]}/{item["category_idx"]:05d}'
        cloud=np.asarray(json.loads((folder/'metadata.json').read_text())['geometry']['aligned_bbox']['vertices'])*item['scale']
        return Rotation.from_quat(np.roll(item['default_ori'],-1)).apply(cloud)
    cabinet=layout['Geometry'][region['support']][0]
    bounds=vertices('Geometry',cabinet)+cabinet['default_pos'];low=bounds.min(0);high=bounds.max(0)
    bowl=layout['Rigid']['bowl'][0];footprint=vertices('Rigid',bowl)
    f0,f1=region['lateral_fraction'];g0,g1=region['front_edge_clearance_m']
    u,v=region['selected_uv']
    if not (0<=f0<=f1<=1 and 0<g0<=g1 and 0<=u<=1 and 0<=v<=1):raise ValueError('Invalid bowl front region')
    x=low[0]+(high[0]-low[0])*(f0+(f1-f0)*u)
    y=low[1]-(g0+(g1-g0)*v)-footprint[:,1].max()
    bowl['default_pos'][:2]=[float(x),float(y)]
    lo=footprint.min(0)[:2]+[x,y];hi=footprint.max(0)[:2]+[x,y]
    if lo[0]<low[0] or hi[0]>high[0]:raise ValueError('Bowl outside cabinet front width')
    table=np.asarray(common['table']['center_m']);half=np.asarray(common['table']['size_m'])/2
    if np.any(lo<(table-half)[:2]) or np.any(hi>(table+half)[:2]):raise ValueError('Bowl footprint outside table')
    for side,arm in common['robot']['arms'].items():
        base=np.asarray(arm['base_pos'][:2]);distance=np.linalg.norm(base-np.clip(base,lo,hi))
        if distance<region['minimum_footprint_to_arm_base_xy_m']:raise ValueError(f'Bowl too close to {side} arm base')


def prepare_layout(source, common, repo):
    from shared_runtime.asset_paths import asset_root
    assets=asset_root(repo)
    layout=copy.deepcopy(source)
    old_top=layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2
    dz=table_top_z(common)-old_top
    for kind in ('Rigid','Geometry'):
        for instances in layout[kind].values():
            for item in instances:item['default_pos'][2]+=dz
    layout['Table'].update(scale=common['table']['size_m'],default_pos=common['table']['center_m'])
    for label,category,width in [('alarm','bowl',.094),('garage','cup',.064)]:
        item=layout['Rigid'][label][0]
        vertices=np.asarray(json.loads((assets/f'Object/RoboDojo/Rigid/{category}/00001/metadata.json').read_text())['geometry']['aligned_bbox']['vertices'])
        scale=float(width/np.ptp(vertices[:,0]))
        item.update(category=category,category_idx=1,scale=[scale]*3,default_ori=[1.,0.,0.,0.],qpos=[1.,0.,0.,0.],rotate_rand=False,rotate_deg=0,place_tag=None)
        item['default_pos'][2]=table_top_z(common)-float(vertices[:,2].min())*scale+.002
        item['physics'].update(mass=.055,static_friction=1.,dynamic_friction=.8)
    layout['Rigid']['bowl']=layout['Rigid'].pop('alarm')
    layout['Rigid']['cup']=layout['Rigid'].pop('garage')
    settings=json.loads(Path(__file__).with_name('configs').joinpath('native_initial_layout.json').read_text())
    for category,xy in settings['positions_xy_m'].items():
        layout['Rigid'][category][0]['default_pos'][:2]=xy
    for category,offset in settings.get('fixture_offsets_xy_m',{}).items():
        for item in layout['Geometry'][category]:
            for axis in (0,1):item['default_pos'][axis]+=offset[axis]
    if settings.get('bowl_front_region'):
        place_bowl_in_front_region(layout,common,assets,settings['bowl_front_region'])
    for kind in ('Rigid','Geometry'):
        for category,instances in layout[kind].items():
            for item in instances:
                folder=assets/f'Object/RoboDojo/{kind}/{category}/{item["category_idx"]:05d}'
                if not (folder/'metadata.json').is_file():raise FileNotFoundError(folder/'metadata.json')
    return json.loads(json.dumps(layout))


def task_factory(native_task):
    class NativeTablewareTask(native_task):
        def gen_instruction(self,env_idx):return [INSTRUCTION]
        def run_reward(self):
            self.reward_manager.check([*self._combined_item_score_options(4)[0],self.reward_manager.all_robot_back_to_origin()])
        def _support_checks(self,label,support):
            rm=self.reward_manager
            return [rm.is_not_moved(label=label,dis_threshold=.002,update=True),
                    rm.is_A_in_B(label_A=label,label_B=support),
                    rm.is_axis_up(label=label,axis=[0,0,1])]
        def _garage_checks(self):return self._support_checks('garage','cube_cushion')
        def _alarm_checks(self):return self._support_checks('alarm','drawer')
    return NativeTablewareTask
