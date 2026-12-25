"""Check that five synchronized videos start from the recorded clean scene."""
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation


START_PROTOCOL = 'fresh_scene_published_physx_final'
CAMERA_NAMES = ('cam_head','cam_left_wrist','cam_right_wrist','cam_left_front','cam_right_front')
SAMPLE_FRAMES = tuple(range(9))


def check_head_layout(frame,result):
    profile = result['visuals']['camera_profile']
    width,height = profile['resolution']
    rotation = Rotation.from_quat(np.roll(profile['quaternion_wxyz'],-1))
    camera = np.asarray(profile['position'])
    fx = width*profile['focal_length_mm']/profile['horizontal_aperture_mm']
    fy = height*profile['focal_length_mm']/profile['vertical_aperture_mm']
    counts = {}
    for name in ('cube_red','cube_yellow','cube_teal'):
        position = np.asarray(result['initial_state']['objects'][name]['position'])
        x,y,z = rotation.inv().apply(position-camera)
        if z >= 0:
            raise ValueError(f'Initial {name} is behind the recorded head camera')
        col,row = np.rint((width/2+fx*x/-z,height/2-fy*y/-z)).astype(int)
        if not (0<=col<width and 0<=row<height):
            raise ValueError(f'Initial {name} is outside the recorded head camera')
        patch = frame[max(0,row-9):row+10,max(0,col-9):col+10].astype(np.int16)
        red,green,blue = np.moveaxis(patch,-1,0)
        if result.get('hard_scene',{}).get('green_block') == name:
            mask = (green-red>18)&(green-blue>17)
        elif name == 'cube_red':
            mask = (red-green>45)&(red-blue>12)
        elif name == 'cube_yellow':
            mask = (red-blue>65)&(green-blue>55)&(np.abs(red-green)<50)
        else:
            mask = (green-red>30)&(blue-red>22)
        counts[name] = int(mask.sum())
    if min(counts.values()) < 18:
        raise ValueError(f'Head frame zero shows the wrong block layout: {counts}')
    return counts


def check_initial_frames(directory,result,camera_files,av,*,protocol=START_PROTOCOL):
    if result.get('capture_start_protocol') != protocol:
        raise ValueError('Capture predates synchronized publication of the initial scene')
    if av is None:
        raise RuntimeError('PyAV is required to verify the initial frames')
    shape = (480,640)
    rgb_change = {}
    block_pixels = None
    for name,filename in zip(CAMERA_NAMES,camera_files):
        initial = None
        differences = []
        with av.open(str(directory/filename),mode='r') as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            for index,frame in enumerate(container.decode(stream)):
                if index not in SAMPLE_FRAMES:
                    continue
                pixels = frame.to_ndarray(format='rgb24').astype(np.int16)
                if initial is None:
                    if pixels.shape[:2] != shape:
                        raise ValueError(f'Invalid initial RGB size for {name}')
                    initial = pixels
                    if name == 'cam_head':
                        block_pixels = check_head_layout(initial,result)
                else:
                    differences.append(float((np.max(np.abs(pixels-initial),axis=2)>35).mean()))
                if index == SAMPLE_FRAMES[-1]:
                    break
        if len(differences) != len(SAMPLE_FRAMES)-1 or max(differences) > .018:
            raise ValueError(f'RGB jump before robot motion in {name}: {differences}')
        rgb_change[name] = max(differences)

    depths = {}
    table = pq.ParquetFile(directory/'depth.parquet')
    for batch in table.iter_batches(batch_size=5,columns=['frame_idx','cam_name','depth_data']):
        for item in batch.to_pylist():
            index,name = item['frame_idx'],item['cam_name']
            if index in SAMPLE_FRAMES:
                depths[name,index] = np.frombuffer(item['depth_data'],dtype='<u2').reshape(shape)
        if len(depths) == len(CAMERA_NAMES)*len(SAMPLE_FRAMES):
            break
    if len(depths) != len(CAMERA_NAMES)*len(SAMPLE_FRAMES):
        raise ValueError('Initial five-camera depth frames are incomplete')
    depth_change = {}
    for name in CAMERA_NAMES:
        first = depths[name,0].astype(np.int32)
        fractions = []
        for index in SAMPLE_FRAMES[1:]:
            current = depths[name,index]
            support = (first>0)|(current>0)
            if not support.any():
                raise ValueError(f'Initial depth is empty in {name}')
            fractions.append(float((np.abs(first[support]-current[support])>15).mean()))
        if max(fractions) > .023:
            raise ValueError(f'Depth jump before robot motion in {name}: {fractions}')
        depth_change[name] = max(fractions)
    return dict(protocol=protocol,head_block_pixel_counts=block_pixels,
                max_rgb_change_fraction=rgb_change,max_depth_change_fraction=depth_change)
