"""The recipe's smoke gate: the job's own arguments with 2 environments and 1 iteration, through the same `train` and the same collecting as recipe/train.py. It writes smoke.json in
`--out` and nothing else there; the trainer service reads its exit code and that file, and starts the training only when it passes. It also fills Warp's kernel cache for the training."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as recipe  # noqa: E402

OBS, ACTIONS = 1343, 3


def main(argv=None) -> int:
    a = recipe.options(argv)
    a.num_envs, a.iterations, a.ckpt_every = 2, 1, 1
    t0, error, checks = time.monotonic(), None, {}
    try:
        log_dir, stopped = recipe.run(a)
        if stopped:
            raise recipe.Failed("the smoke was stopped before it ended")
        with tempfile.TemporaryDirectory(dir=Path.home()) as d:
            name = recipe.publish(log_dir, Path(d))
            import numpy as np
            import onnxruntime as ort

            session = ort.InferenceSession(str(Path(d) / name), providers=["CPUExecutionProvider"])
            y = session.run(None, {session.get_inputs()[0].name: np.zeros((1, OBS), dtype=np.float32)})[0]
            checks = {"trains_and_saves": True, "model_shape": y.shape == (1, ACTIONS), "model_finite": bool(np.isfinite(y).all())}
    except Exception as e:  # a gate says why it failed, whatever failed
        error = f"{type(e).__name__}: {e}"
        checks = {"trains_and_saves": False}
    ok = all(checks.values())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "smoke.json").write_text(json.dumps({"checks": checks, "error": error, "pins": {"python": sys.version.split()[0]}, "durations": {"seconds": round(time.monotonic() - t0, 1)}}))
    print("SMOKE PASS" if ok else f"SMOKE FAIL {error or checks}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
