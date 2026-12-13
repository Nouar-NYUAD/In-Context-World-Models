"""Regenerate the systems table from archived protocols and simulator metadata."""
import json
from pathlib import Path
import tarfile

import pilot

ROOT = Path(__file__).resolve().parent.parent

# Fixed observation/action spaces of the D4RL medium-v2 benchmarks.
ROBOT_SPACES = {"hopper": (11, 3), "halfcheetah": (17, 6), "walker2d": (17, 6)}


def generate():
    sources = {
        "lorenz": "sync/gp/gpg_full_lorenz_n0.05_s0.json",
        "pendulum": "sync/abl2/abl_dist_pendulum_raw_s0.json",
        "lorenz96": "sync/gp/gpg_full_l96d10_s0.json",
        "hopper": "sync/abl2/abl_dist_hopper_raw_s0.json",
        "halfcheetah": "sync/cheetah/cf2_halfcheetah_ex0.05_s0.json",
        "walker2d": "sync/cheetah/cf2_walker2d_ex0.05_s0.json",
        "camels": "sync/camels2/sim_camels_s0.json",
        "cartpole": "sync/plan/plan_cartpole_hybrid_s2.json",
        "acrobot": "sync/plan/plan_acrobot_hybrid_s0.json",
    }
    with tarfile.open(ROOT / "results/results_jsons.tar.gz") as archive:
        args = {k: json.load(archive.extractfile(v))["args"] for k, v in sources.items()}
        dimensions = sorted({r["l96_dim"]
            for m in archive.getmembers() if m.isfile() and m.name.startswith("sync/gp/gpg_full_l96d")
            for r in json.load(archive.extractfile(m)).get("results", [])
            if r.get("system") == "lorenz96"})
    for name, values in args.items():
        assert values.get("system", values.get("task")) == name
    robot_counts = {args[k]["n_train"] for k in ROBOT_SPACES}
    assert len(robot_counts) == 1
    assert args["camels"]["camels_features"] == "ext"

    def training(name):
        a = args[name]
        return f'{a["n_train"]} trajectories of {a["T_train"]} steps'

    rows = [
        (r"Lorenz-63~\citep{lorenz1963deterministic}", "chaotic ODE",
         str(pilot.SYSTEMS["lorenz"]["d"]), str(pilot.SYSTEMS["lorenz"]["a"]),
         training("lorenz") + r"; 0 or 5\% noise"),
        ("Forced pendulum", "forced ODE", str(pilot.SYSTEMS["pendulum"]["d"]),
         str(pilot.SYSTEMS["pendulum"]["a"]),
         training("pendulum") + r", random forcing; 0 or 5\% noise"),
        (r"Lorenz-96~\citep{lorenz1996predictability}", "chaotic ODE",
         ", ".join(map(str, dimensions)), "0", training("lorenz96")),
        ("Hopper, HalfCheetah, Walker2d", "locomotion",
         ", ".join(str(v[0]) for v in ROBOT_SPACES.values()),
         ", ".join(str(v[1]) for v in ROBOT_SPACES.values()),
         str(next(iter(robot_counts))) + r" D4RL \texttt{medium-v2} episodes~\citep{fu2020d4rl}"),
        (r"CAMELS~\citep{newman2015camels,addor2017camels}", "river basin",
         f'1 ({args["camels"]["lags"]} lags)', "11",
         "daily flow and weather of one basin, water years 1981--2005 (simulated: 2006--2014)"),
        (r"Cart-pole dynamics~\citep{barto1983neuronlike}, swing-up task", "planning", "4", "1",
         training("cartpole").replace(" trajectories", " random-action trajectories")),
        (r"Acrobot swing-up~\citep{sutton1996generalization}", "planning", "4", "1",
         training("acrobot").replace(" trajectories", " random-action trajectories")),
    ]
    lines = [r"\begin{tabular}{llccp{4.7cm}}", r"\toprule",
             r"System & Type & $d$ & $u$ & Data per seed \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    target = ROOT / "tables/systems.tex"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Generated {target.name} from {len(sources)} archived protocols and simulator metadata")


if __name__ == "__main__":
    generate()
