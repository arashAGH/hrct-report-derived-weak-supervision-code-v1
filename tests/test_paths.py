import os
import tempfile
from pathlib import Path

from hrct_public.paths import project_root, phase2_root, phase3_root, phase4_root

with tempfile.TemporaryDirectory() as temporary:
    os.environ["HRCT_PROJECT_ROOT"] = temporary
    root = Path(temporary).resolve()
    assert project_root() == root
    assert phase2_root() == root / "phaze2"
    assert phase3_root() == root / "phaze3"
    assert phase4_root() == root / "phaze4"
print("PATH_HELPER_TEST_PASSED")
