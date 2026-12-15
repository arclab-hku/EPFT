import PIL.Image
import torchvision.transforms.functional as tvf
from types import ModuleType
from typing import List, Optional, Union, Any

from .datapoint import Datapoint


class Image(Datapoint):
    """
    Args:
        data (Tensor): The image data.
    """
    
    __F: Optional[ModuleType] = None
    
    def __init__(self, data: Any):
        if isinstance(data, PIL.Image.Image):
            data = tvf.pil_to_tensor(data)
        
        if data.ndim < 2:
            raise ValueError
        elif data.ndim == 2:
            data = data.unsqueeze(0)
        
        self.data = data
        
    @property
    def spatial_size(self):
        return self.data.size(-2), self.data.size(-1)  # (H,W)
    
    def __repr__(self, *, tensor_contents: Any = None) -> str:
        return self._make_repr()
    
    @property
    def _F(self):
        if Image.__F is None:
            from data_utils.transforms import functional

            Image.__F = functional
        return Image.__F
    
    
    ################################################
    # Geometric transformations
    ################################################
    def horizontal_flip(self):
        output = self._F.horizontal_flip_image_tensor(self.data)
        return Image(output)
    
    def vertical_flip(self):
        output = self._F.horizontal_flip_image_tensor(self.data)
        return Image(output)
    
    def resize(self, size: List[int]):
        output = self._F.resize_image_tensor(self.data, size)
        return Image(output)
    
    def crop(self, top: int, left: int, height: int, width: int):
        output = self._F.crop_image_tensor(self.data, top, left, height, width)
        return Image(output)
    
    def pad(
        self, 
        padding: List[int], 
        fill: Optional[Union[int, float, List[float]]] = None, 
        padding_mode: str = "constant"
    ):
        output = self._F.pad_image_tensor(self.data, padding, fill, padding_mode)
        return Image(output)
