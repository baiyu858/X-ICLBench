"""Reject frozen recordings using frame pairs with measured robot motion."""
import json
import math
import subprocess

WIDTH, HEIGHT, STRIDE = 160, 120, 5


def motion_intervals(directory):
    with (directory / "video_frames.jsonl").open() as stream:
        samples = [json.loads(line)["step"] for index, line in enumerate(stream)
                   if index % STRIDE == 0]
    poses = {}
    wanted = set(samples)
    with (directory / "trajectory.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["step"] in wanted:
                poses[row["step"]] = {
                    robot["arm"]: (robot["ee_pose_world_xyz_wxyz"][:3],
                                   robot["positions"][:6], robot["positions"][6:])
                    for robot in row["robots"]}
    moving = []
    for first, last in zip(samples, samples[1:]):
        moving.append(any(math.dist(x[0], y[0]) >= .012
                          or math.dist(x[1], y[1]) >= .09
                          or math.dist(x[2], y[2]) >= .010
                          for side, x in poses[first].items()
                          for y in (poses[last][side],)))
    return moving


def validate_render(directory, videos):
    moving = motion_intervals(directory)
    if sum(moving) < 8:
        raise ValueError("Too few camera intervals with measured robot motion")
    report = {}
    frame_size = WIDTH * HEIGHT
    filters = rf"select=not(mod(n\,{STRIDE})),scale={WIDTH}:{HEIGHT},format=gray"
    for camera, metadata in videos.items():
        command = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1",
                   "-i", str(directory / metadata["file"]), "-filter_threads", "1",
                   "-vf", filters, "-vsync", "0", "-f", "rawvideo", "pipe:1"]
        frames = subprocess.run(command, stdout=subprocess.PIPE, check=True, timeout=120).stdout
        if len(frames) != (len(moving) + 1) * frame_size:
            raise ValueError(f"{camera}: decoded sample count disagrees with video timeline")
        changed = 0
        for index, active in enumerate(moving):
            if not active:
                continue
            offset = index * frame_size
            first = frames[offset:offset + frame_size]
            last = frames[offset + frame_size:offset + 2 * frame_size]
            if sum(abs(x - y) >= 16 for x, y in zip(first, last)) >= frame_size * .005:
                changed += 1
        report[camera] = changed
    frozen = [camera for camera, count in report.items() if count < 5]
    if frozen:
        raise ValueError(f"Frozen video during measured motion: {', '.join(frozen)} ({report})")
    return {"moving_intervals": sum(moving), "changed_intervals_by_camera": report}
