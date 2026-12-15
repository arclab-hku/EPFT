import torch
from enum import Enum
from torch import Tensor
from numpy import ndarray
from types import ModuleType
from typing import List, Optional, Tuple, Union, Sequence, Any

from .datapoint import Datapoint


class BoundingBoxFormat(Enum):
    """Coordinate format of a bounding box.
    
    Available formats are:
    
    * XYXY: (x1, y1, x2, y2) coordinates in the image.
    * XYWH: (x1, y1, w, h) coordinates in the image.
    * CXCYWH: (cx, cy, w, h) coordinates in the image.
    * XYXY_NORM: (x1, y1, x2, y2) normalized coordinates in the image.
    * XYWH_NORM: (x1, y1, w, h) normalized coordinates in the image.
    * CXCYWH_NORM: (cx, cy, w, h) normalized coordinates in the image.
    """
    
    XYXY = "XYXY"
    XYWH = "XYWH"
    CXCYWH = "CXCYWH"
    XYXY_NORM = "XYXY_NORM"
    XYWH_NORM = "XYWH_NORM"
    CXCYWH_NORM = "CXCYWH_NORM"


class BoundingBox(Datapoint):
    """
    Args:
        data (Tensor): The bounding box data.
        format (BoundingBoxFormat, str): Format of the bounding box.
        spatial_size (Tuple[int, int]): Height and width of the corresponding image or video.
    """
    
    __F: Optional[ModuleType] = None
    
    def __init__(self, data: Union[list, ndarray, Tensor], format: BoundingBoxFormat, spatial_size: Tuple[int, int]):
        if not isinstance(data, Tensor):
            data = torch.tensor(data)
        self.data = data
        if isinstance(format, str):
            format = BoundingBoxFormat[format.upper()]
        self.format = format
        self.spatial_size = spatial_size
    
    @classmethod
    def wrap_like(
        cls, 
        other, 
        tensor: torch.Tensor, 
        *, 
        format: Optional[BoundingBoxFormat] = None, 
        spatial_size: Optional[Tuple[int, int]] = None, 
    ):
        if isinstance(format, str):
            format = BoundingBoxFormat[format.upper()]

        return BoundingBox(
            tensor, 
            format=format if format is not None else other.format,
            spatial_size=spatial_size if spatial_size is not None else other.spatial_size,
        )
    
    def __repr__(self, *, tensor_contents: Any = None) -> str:
        return self._make_repr(format=self.format, spatial_size=self.spatial_size)
    
    @property
    def _F(self):
        if BoundingBox.__F is None:
            from data_utils.transforms import functional

            BoundingBox.__F = functional
        return BoundingBox.__F
    
    def convert_to(self, format: Union[BoundingBoxFormat, str]):
        # Transformations between different coordinate formats.
        output = self._F.convert_format_bounding_box(
            self.data, 
            spatial_size=self.spatial_size, 
            old_format=self.format, 
            new_format=format, 
        )
        return BoundingBox.wrap_like(self, output, format=format)
    
    def clamp_bbox(self):
        output = self._F.clamp_bounding_box(
            self.data, 
            format=self.format, 
            spatial_size=self.spatial_size, 
        )
        return BoundingBox.wrap_like(self, output)
    
    def is_valid(self):
        """The bbox's height and width should be positive."""
        valid = self._F.is_valid_bounding_box(
            self.data, 
            spatial_size=self.spatial_size, 
            format=self.format, 
        )
        return valid
        
    
    def is_visible(self):
        """The bbox should partially be within the image. 
        
        Returns:
            torch.Tensor(dtype=torch.bool): A boolean tensor indicating if the bbox is partially within the image.
        """
        visible = self._F.is_visible_bounding_box(
            self.data, 
            spatial_size=self.spatial_size, 
            format=self.format, 
        )
        return visible
    
    ################################################
    # Geometric transformations
    ################################################
    def horizontal_flip(self):
        output = self._F.horizontal_flip_bounding_box(
            self.data, 
            format=self.format, 
            spatial_size=self.spatial_size, 
        )
        return BoundingBox.wrap_like(self, output)
    
    def vertical_flip(self):
        output = self._F.vertical_flip_bounding_box(
            self.data, 
            format=self.format, 
            spatial_size=self.spatial_size, 
        )
        return BoundingBox.wrap_like(self, output)
    
    def resize(self, size: List[int]):
        output, spatial_size = self._F.resize_bounding_box(
            self.data, 
            spatial_size=self.spatial_size, 
            size=size, 
        )
        return BoundingBox.wrap_like(self, output, spatial_size=spatial_size)
    
    def crop(self, top: int, left: int, height: int, width: int):
        output, spatial_size = self._F.crop_bounding_box(
            self.data, 
            format=self.format, 
            spatial_size=self.spatial_size, 
            top=top, 
            left=left, 
            height=height, 
            width=width, 
        )
        return BoundingBox.wrap_like(self, output, spatial_size=spatial_size)
    
    def pad(self, padding: Union[int, Sequence[int]]):
        output, spatial_size = self._F.pad_bounding_box(
            self.data, 
            format=self.format,
            spatial_size=self.spatial_size,
            padding=padding,
        )
        return BoundingBox.wrap_like(self, output, spatial_size=spatial_size)
    
    def jitter(
        self,
        center_jitter_factor: float, 
        scale_jitter_factor: float,
    ):
        output = self._F.jitter_bounding_box(
            self.data, 
            format=self.format,
            spatial_size=self.spatial_size,
            center_jitter_factor=center_jitter_factor,
            scale_jitter_factor=scale_jitter_factor,
        )
        return BoundingBox.wrap_like(self, output)
