"""Encode and validate closed RGB spools without keeping a Kit process open."""
import fcntl
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from shared_runtime.five_camera_dataset import validate_dataset
from shared_runtime import multi_camera_capture
from video_spool import encode_camera, spool_path

ROOT = Path(__file__).resolve().parents[2]


def validate_decoded_cameras(directory,result,expected_frames,fps=30,include_third_person=False):
    files = dict(multi_camera_capture.CAMERA_FILES)
    if include_third_person:
        files.update(multi_camera_capture.THIRD_PERSON_CAMERA_FILES)
    counts = {}
    for name, filename in files.items():
        declared = result["camera_videos"][name]
        if declared["file"] != filename or declared["frames"] != expected_frames:
            raise ValueError(f"{name}: capture metadata does not match the timeline")
        try:
            import av
        except ModuleNotFoundError:
            av = None
        if av is not None:
            with av.open(str(Path(directory)/filename),mode="r") as container:
                stream, = container.streams.video
                stream.codec_context.thread_count = 1
                if (stream.width,stream.height) != (640,480) or stream.average_rate != fps:
                    raise ValueError(f"{name}: video dimensions or rate differ")
                count = sum(1 for _ in container.decode(video=0))
                if count != expected_frames:
                    raise ValueError(f"{name}: decoded {count}/{expected_frames} frames")
            counts[name] = count
            continue
        command = ["/usr/bin/ffprobe","-v","error","-threads","1","-count_frames",
                   "-select_streams","v:0","-show_entries",
                   "stream=width,height,nb_read_frames,avg_frame_rate,r_frame_rate","-of","json",
                   str(Path(directory)/filename)]
        scan = subprocess.run(command,capture_output=True,text=True)
        if scan.returncode or scan.stderr.strip():
            raise ValueError(f"{name}: decoding failed ({scan.returncode}): {scan.stderr}")
        stream, = json.loads(scan.stdout)["streams"]
        if (int(stream["nb_read_frames"]) != expected_frames or
                Fraction(stream["avg_frame_rate"]) != fps or Fraction(stream["r_frame_rate"]) != fps or
                (stream["width"],stream["height"]) != (640,480)):
            raise ValueError(f"{name}: decoded frame count, dimensions or rate differ: {stream}")
        counts[name] = expected_frames
    return counts


def finalize_recording(directory, result):
    lock_root = ROOT/"cache/encode_locks"
    lock_root.mkdir(exist_ok=True)
    lock_name = hashlib.sha256(str(Path(directory).resolve()).encode()).hexdigest()
    with (lock_root/lock_name).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return finalize_locked(directory,result)


def finalize_locked(directory, result):
    cameras = [directory / item["file"] for item in result["camera_videos"].values()]
    if result.get("capture_pending_encoding"):
        for camera in cameras:
            encode_camera(camera)
    with patch.object(multi_camera_capture,"validate_camera_videos",validate_decoded_cameras):
        report = validate_dataset(directory,result,result["frames"],result["physics_steps"])
    result.update(capture_pending_encoding=False,dataset_validation=report)
    staged = directory/"result.encoding.tmp"
    staged.write_text(json.dumps(result,indent=2)+"\n")
    staged.replace(directory/"result.json")
    for camera in cameras:
        spool_path(camera).unlink(missing_ok=True)
    return report


def main(argv):
    jobs = json.loads(Path(argv[1]).read_text()) if argv[:1] == ["--batch"] else [argv]
    failed = False
    for job in jobs:
        directory = Path(job[job.index("--output")+1]).resolve()
        directory.relative_to(ROOT)
        target = directory/"result.json"
        if not target.is_file():
            continue
        result = json.loads(target.read_text())
        if result.get("passed") and result.get("capture_pending_encoding"):
            try:
                finalize_recording(directory,result)
            except (OSError,RuntimeError,ValueError) as error:
                failed = True
                print(f"{directory.name}: {error}",file=sys.stderr,flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
