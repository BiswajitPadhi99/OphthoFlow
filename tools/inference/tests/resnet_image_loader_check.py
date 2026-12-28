import sys, os, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch
from PIL import Image
from resnet.image_loader import load_rgb_imagenet

def test_shape_and_norm():
    arr = (np.random.RandomState(0).rand(300, 320, 3) * 255).astype(np.uint8)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.png"); Image.fromarray(arr).save(p)
        x = load_rgb_imagenet(p, img_size=224)
    assert x.shape == (1, 3, 224, 224)
    assert x.dtype == torch.float32
    assert float(x.min()) < -0.5 and float(x.max()) > 0.5

def test_grayscale_coerced_to_rgb():
    arr = (np.random.RandomState(1).rand(256, 256) * 255).astype(np.uint8)
    x = load_rgb_imagenet(arr, img_size=224)
    assert x.shape == (1, 3, 224, 224)

if __name__ == "__main__":
    test_shape_and_norm(); test_grayscale_coerced_to_rgb(); print("ALL PASS")
