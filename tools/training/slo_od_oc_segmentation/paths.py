import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..')))
import os
import sys

HARNESS_ROOT = _os.path.expandvars("${EYEAI_ROOT}/tools/training/retsam_evaluation")
RETSAM_REPO = _os.path.expandvars("${EYEAI_ROOT}/upstream/RetSAM")
TOOL_ROOT = os.path.dirname(os.path.abspath(__file__))

PUBLIC_CKPT = _os.path.expandvars("${EYEAI_ROOT}/upstream/RetSAM/ckpt/retsam_v1_for_public.ckpt")
MASTER_CSV = _os.path.expandvars("${EYEAI_DATA}/datasets/segmentation_datasets/FairDomain_SLO/samples.csv")
OUTPUT_CHANNELS = [2, 3, 2, 4, 5]
HEAD_ODOC = 1

DATA_DIR = os.path.join(TOOL_ROOT, "data")
TRAIN_CSV = os.path.join(DATA_DIR, "samples_train.csv")
VAL_CSV = os.path.join(DATA_DIR, "samples_val.csv")
TEST_CSV = os.path.join(DATA_DIR, "samples_test.csv")

for _p in (RETSAM_REPO, HARNESS_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
