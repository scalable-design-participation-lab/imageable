# imageable/models/materials/rmsnet_wrapper.py
from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from huggingface_hub import hf_hub_download, try_to_load_from_cache
from PIL import Image

from imageable._models.base import BaseModelWrapper
from imageable._models.materials.rmsnet import RMSNet


class RMSNetSegmentationWrapper(BaseModelWrapper):
    """
    Segment the materials in an image with the RMSNet model. Each pixel is labeled with its material.

    Parameters
    ----------
    weights_path
        Path to the weights of RMSNet. If weights_path or model_path is None, both files are downloaded from
        Hugging Face.
    model_path
        Path to the weights of the backbone. If weights_path or model_path is None, both files are downloaded from
        Hugging Face.
    backbone
        Name of the SegFormer encoder that RMSNet uses, from mit_b1 to mit_b5. The default is mit_b2.
    num_classes
        Number of materials that the model can identify. The default is 20.
    device
        Device where the model runs (e.g. cpu). If None, cuda is used if it is available, cpu is used otherwise.
    tile_size
        Side, in pixels, of the square to which the image is resized before the prediction.
    verbose
        Whether to print the paths of the weights.
    normalize_mean
        Mean of each RGB channel, used to normalize the image. The default is the mean of ImageNet.
    normalize_std
        Standard deviation of each RGB channel, used to normalize the image. The default is that of ImageNet.
    sync_bn
        Whether to synchronize the batch normalization across GPUs. Only used during training.
    """

    MODEL_REPO = "urilp4669/Material_Segmentation_Models"
    RMSN_WEIGHTS_FILENAME = "rmsnet_split2 (1).pth"
    BACKBONE_FILENAME = "mit_b2.pth"
    def __init__(
        self,
        weights_path: str | Path | None = None,
        model_path: str | None = None,
        backbone: str = "mit_b2",
        num_classes: int = 20,
        device: str | None = None,
        tile_size: int = 640,
        verbose: bool = False,
        normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        sync_bn: bool = False
    ) -> None:
        self.backbone = backbone
        self.num_classes = num_classes
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sync_bn = sync_bn
        self.weights_path = Path(weights_path) if weights_path else None
        self.tile_size = tile_size
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std

        self.model: torch.nn.Module | None = None
        self._transform = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=self.normalize_mean, std=self.normalize_std),
            ]
        )
        self._last_size: tuple[int, int] | None = None
        self.model_path: str | Path | None = model_path
        self.verbose = verbose

        if(model_path is None or weights_path is None):
            #Download weights from huggingface
            weights_path, model_path = self._download_weights()
            self.model_path = Path(model_path)
            self.weights_path = Path(weights_path)


    def _download_weights(self) -> tuple[str, str]:
        # Try to load from cache first
        rms_cached = try_to_load_from_cache(
            repo_id=self.MODEL_REPO,
            filename=self.RMSN_WEIGHTS_FILENAME,
        )
        backbone_cached = try_to_load_from_cache(
            repo_id=self.MODEL_REPO,
            filename=self.BACKBONE_FILENAME,
        )

        if self.verbose:
            print(f"RMSNet cache: {rms_cached}")  # noqa: T201
            print(f"Backbone cache: {backbone_cached}")  # noqa: T201

        # If either is missing, download it
        rms_weights_path = rms_cached or hf_hub_download(
            repo_id=self.MODEL_REPO,
            filename=self.RMSN_WEIGHTS_FILENAME,
        )
        model_path = backbone_cached or hf_hub_download(
            repo_id=self.MODEL_REPO,
            filename=self.BACKBONE_FILENAME,
        )

        if self.verbose:
            print(f"RMSNet weights available at: {rms_weights_path}")  # noqa: T201
            print(f"Backbone model available at: {model_path}")  # noqa: T201

        return rms_weights_path, model_path

    def load_model(self) -> None:
        """Load the RMSNet model with the weights from weights_path and model_path, unless it is already loaded."""
        if self.model is not None:
            return
        model = RMSNet(
            num_classes=self.num_classes, backbone=self.backbone, sync_bn=self.sync_bn, model_path=self.model_path
        )
        if self.weights_path is not None:
            state = torch.load(str(self.weights_path), map_location=self.device)
            model.load_state_dict(state)
        model.to(self.device).eval()
        self.model = model

    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self.model is not None

    def preprocess(self, inputs: Any) -> torch.Tensor:
        """
        Resize and normalize an image, and convert it to the tensor that RMSNet reads.

        Parameters
        ----------
        inputs
            RGB image, as a NumPy array with values from 0 to 255 or as a PIL image.

        Returns
        -------
        tensor
            Normalized image, with shape (1, 3, tile_size, tile_size).
        """
        if not self.is_loaded():
            self.load_model()

        if isinstance(inputs, np.ndarray):
            img = Image.fromarray(inputs.astype(np.uint8))
        elif isinstance(inputs, Image.Image):
            img = inputs
        else:
            msg = "inputs must be np.ndarray or PIL.Image"
            raise TypeError(msg)

        if img.size != (self.tile_size, self.tile_size):
            img = img.resize((self.tile_size, self.tile_size), Image.Resampling.BILINEAR)

        self._last_size = (img.height, img.width)
        tensor = self._transform(img).unsqueeze(0).to(self.device)  # [1,C,H,W]
        return cast("torch.Tensor", tensor)

    def predict(self, inputs: Any) -> Any:
        """
        Compute the score of each material (related to probability by a logit function) at each pixel of an image.
        If the model is not loaded, it is loaded first.

        Parameters
        ----------
        inputs
            RGB image, as a NumPy array with values from 0 to 255 or as a PIL image.

        Returns
        -------
        logits
            Scores of the materials, with shape (1, num_classes, tile_size, tile_size). The material of a pixel is
            the one with the highest score.
        """
        if not self.is_loaded():
            self.load_model()
        x = self.preprocess(inputs)
        assert self.model is not None
        with torch.no_grad():
            logits = self.model(x)  # [1,C,H,W]
        return logits

    def postprocess(self, outputs: Any) -> dict[str, Any]:
        logits: torch.Tensor = outputs
        if self._last_size and logits.shape[-2:] != self._last_size:
            logits = F.interpolate(logits, size=self._last_size, mode="bilinear", align_corners=False)
        mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        return {"mask": mask, "logits": logits.squeeze(0).cpu().numpy()}
