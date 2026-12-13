"""Export the paper's exact snapshot frames from the archived prediction videos.

This does not rerun MuJoCo or infer new states. The video's frame index is the
rollout step, including frame zero. Install imageio-ffmpeg, put ffmpeg on PATH,
or set FFMPEG_BINARY to an explicit executable.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess

REPO = Path(__file__).resolve().parent.parent
FRAMES = {"hopper": 137, "halfcheetah": 112, "walker2d": 125}


def export_all():
    executable = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not executable:
        import imageio_ffmpeg
        executable = imageio_ffmpeg.get_ffmpeg_exe()
    provenance = []
    for system, frame in FRAMES.items():
        source = REPO / "demo" / f"{system}_s0_pred.mp4"
        target = REPO / "figures" / f"snap_{system}.png"
        subprocess.run([executable, "-v", "error", "-y", "-i", str(source),
                        "-vf", f"select=eq(n\\,{frame})", "-frames:v", "1",
                        "-update", "1", str(target)], check=True)
        if not target.is_file():
            raise RuntimeError(f"Video did not contain frame {frame}: {source}")
        provenance.append({"figure": str(target.relative_to(REPO)).replace("\\", "/"),
                           "source": str(source.relative_to(REPO)).replace("\\", "/"),
                           "frame": frame})
    return provenance


if __name__ == "__main__":
    print(json.dumps(export_all(), indent=2))
