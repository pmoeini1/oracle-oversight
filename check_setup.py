"""Check the GPU, package versions and results storage. Run: modal run check_setup.py"""

import json
from pathlib import Path

from common import GPU, PACKAGES, RESULTS_DIR, VOLUMES, app, results_volume

OUTPUT = "setup_check.json"


@app.function(gpu=GPU, volumes=VOLUMES, timeout=300)
def check_gpu():
    from importlib.metadata import version

    import torch

    assert torch.cuda.is_available(), "No GPU visible"
    x = torch.randn(1000, 1000, device="cuda", dtype=torch.bfloat16)
    assert torch.isfinite(x @ x).all(), "GPU matrix multiply failed"

    versions = {name: version(name) for name in PACKAGES}
    assert versions == PACKAGES, f"Unexpected versions: {versions}"

    info = {
        "gpu": torch.cuda.get_device_name(),
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
        "versions": versions,
    }
    Path(RESULTS_DIR, OUTPUT).write_text(json.dumps(info, indent=2))
    results_volume.commit()
    return info


@app.local_entrypoint()
def main():
    info = check_gpu.remote()
    # Read back from this computer, to prove results outlive the GPU job.
    stored = json.loads(b"".join(results_volume.read_file(OUTPUT)))
    assert stored == info, "Stored result does not match"
    print(json.dumps(info, indent=2))
    print("Setup OK")
