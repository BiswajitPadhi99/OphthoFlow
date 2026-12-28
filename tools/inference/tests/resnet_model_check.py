import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from resnet.model import build_resnet50

def test_build_binary_shapes():
    m = build_resnet50(in_channels=1, num_classes=1)
    m.eval()
    assert m.conv1.in_channels == 1
    assert m.fc.out_features == 1
    with torch.no_grad():
        y = m(torch.zeros(1, 1, 200, 200))
    assert tuple(y.shape) == (1, 1)

def test_build_multiclass():
    m = build_resnet50(in_channels=1, num_classes=3)
    assert m.fc.out_features == 3
    with torch.no_grad():
        y = m(torch.zeros(2, 1, 200, 200))
    assert tuple(y.shape) == (2, 3)

if __name__ == "__main__":
    test_build_binary_shapes(); test_build_multiclass(); print("ALL PASS")
