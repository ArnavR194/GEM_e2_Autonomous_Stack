import torch
import numpy as np
import cv2
from .simple_enet import SimpleENet

# network input size (W, H); both must be divisible by 8
MODEL_INPUT_SIZE = (640, 384)


def preprocess(image: np.ndarray, in_channels: int) -> np.ndarray:
    """
    BGR camera image -> float32 array in [0, 1], shape (in_channels, H, W).
    Shared by inference() and the training dataset so they can never disagree.
    """
    resized = cv2.resize(image, MODEL_INPUT_SIZE)
    if in_channels == 1:
        x = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)[None, ...]
    else:
        x = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    return x.astype(np.float32) / 255.0


# load your best model
def load_model(path: str, in_channels: int = 1) -> SimpleENet:
    """
    in_channels: 1 for the MP1 sim-trained grayscale weights, 3 for RGB weights retrained on
    the real track
    """
    model = SimpleENet(in_channels=in_channels)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def inference(model: SimpleENet, image: np.ndarray, device) -> np.ndarray:
    """
    The main image processing pipeline for your model

    :param model: pytorch model (already on `device`, in eval mode)
    :param image: a BGR image taken from the GEM's camera
    :param device: the device on which the model should run on ("cpu" or "cuda")
    :return: binary lane-segmented image, class labels {0, 1}, same size as `image`
    """
    org_height, org_width = image.shape[:2]

    x = torch.from_numpy(preprocess(image, model.in_channels)).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(x)

    # two channel output: 0 = background, 1 = lane
    pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    return cv2.resize(pred, (org_width, org_height), interpolation=cv2.INTER_NEAREST)
