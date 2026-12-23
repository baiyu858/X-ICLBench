"""T32 public modality layout adapted to seven-joint Franka arms; CPU-only."""
import pyarrow as pa

SCHEMA_VERSION='franka_shared_synchronized_v2'

def standard_table(table,name):
    if name not in ('joint','ee_pose','ee_delta','ee_delta_pose6','action'):return table
    names=['frame_idx','timestamp']
    if name=='joint':
        names += [f'{side}_{kind}_{i}' for kind,n in [('arm_joint_states',7),('ee_joint_states',2)] for side in ['left','right'] for i in range(n)]
    else:
        prefix,n={'ee_pose':('arm_joint_state_ee_pose_absolute',7),'ee_delta':('arm_joint_state_ee_delta_cartesian',3),'ee_delta_pose6':('arm_joint_state_ee_delta_cartesian',6),'action':('joint_target',9)}[name]
        names += [f'{side}_{prefix}_{i}' for side in ['left','right'] for i in range(n)]
    return pa.Table.from_arrays([table[c].cast(pa.int64() if c=='frame_idx' else pa.float64() if c=='timestamp' else pa.float32()) for c in names],names=names)

def metadata_contract(common,frames,cameras,counts,fps):
    r=common['robot'];joint_names={s:r['arm_joint_names']+r['finger_joint_names'] for s in ['left','right']}
    return dict(format='project_shared_lerobot_modalities',dataset_schema_version=SCHEMA_VERSION,
        robot='franka',fps=fps,frames=frames,cameras=cameras,parquet_rows=counts,
        joint_names=joint_names,arm_dof_per_side=7,finger_dof_per_side=2,action_dof_per_side=9,
        ee_point='panda_hand world pose + rotation @ [0,0,tcp_offset_m]',tcp_offset_m=[0.,0.,r['tcp_offset_m']],
        ee_pose='world xyz metres + quaternion wxyz',
        ee_delta='world XYZ current minus previous observation; first frame zeros; not action',
        ee_delta_pose6='optional world XYZ and relative rotation-vector radians; first frame zeros',
        joint_units='arm radians; finger metres',action='absolute joint position targets held during the sampled step',
        depth=dict(dtype='uint16_le',scale_m=.001,invalid_value=0,meaning='distance_to_image_plane',alignment='same render product as RGB'),
        camera_pose='measured panda_hand pose @ fixed hand_to_camera for wrists; USD world pose for fixed cameras; row-major 4x4, USD -Z forward +Y up',
        synchronization='frame_idx shared across all tables and videos; timestamp is actual recording physics step * physics_dt_s',
        timeline_origin='recording step 0 after warmup; actual recording steps saved in video_frames.jsonl',
        physics_dt_s=common['physics']['dt_s'],sampling='T32 nearest physics tick to frame/fps',
        state_scalar_dtype='float32',reference='T32 shared synchronized schema; Franka DOF/TCP adapted; T32 X5-only validator is not applicable')
