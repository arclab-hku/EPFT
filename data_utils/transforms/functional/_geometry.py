"""
Mimics the style of `torchvision.transforms.v2.functional` by Fuling Lin in HKU.
"""
import torch
import torchvision.transforms.functional as tvf
from typing import List, Optional, Tuple, Union
from torchvision.transforms import InterpolationMode
from data_utils.datapoints import Datapoint, Image, BoundingBoxFormat, Event

from ._meta import convert_format_bounding_box


def horizontal_flip_image_tensor(image: torch.Tensor):
    return tvf.hflip(image)


def horizontal_flip_bounding_box(
    bounding_box: torch.Tensor, format: BoundingBoxFormat, spatial_size: Tuple[int, int]
):
    bounding_box = bounding_box.clone()
    
    if format == BoundingBoxFormat.XYXY:
        bounding_box[..., [2, 0]] = bounding_box[..., [0, 2]].sub_(spatial_size[1]).neg_()
    elif format == BoundingBoxFormat.XYXY_NORM:
        bounding_box[..., [2, 0]] = bounding_box[..., [0, 2]].sub_(1).neg_()
    elif format == BoundingBoxFormat.XYWH:
        bounding_box[..., 0].add_(bounding_box[..., 2]).sub_(spatial_size[1]).neg_()
    elif format == BoundingBoxFormat.XYWH_NORM:
        bounding_box[..., 0].add_(bounding_box[..., 2]).sub_(1).neg_()
    elif format == BoundingBoxFormat.CXCYWH:
        bounding_box[..., 0].sub_(spatial_size[1]).neg_()
    elif format == BoundingBoxFormat.CXCYWH_NORM:
        bounding_box[..., 0].sub_(1).neg_()
        
    return bounding_box


def horizontal_flip_event(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int], 
):
    event = event.clone()
    event[:, -4] = spatial_size[1] - 1 - event[:, -4]
    
    return event


def horizontal_flip(inpt):
    if isinstance(inpt, Datapoint):
        return inpt.horizontal_flip()
    else:
        raise TypeError(f"Input should be be any Datapoint, but got {type(inpt)} instead.")


def vertical_flip_image_tensor(image: torch.Tensor):
    return tvf.vflip(image)


def vertical_flip_bounding_box(
    bounding_box: torch.Tensor, format: BoundingBoxFormat, spatial_size: Tuple[int, int]
):
    bounding_box = bounding_box.clone()
    
    if format == BoundingBoxFormat.XYXY:
        bounding_box[..., [1, 3]] = bounding_box[..., [3, 1]].sub_(spatial_size[0]).neg_()
    elif format == BoundingBoxFormat.XYXY_NORM:
        bounding_box[..., [1, 3]] = bounding_box[..., [3, 1]].sub_(1).neg_()
    elif format == BoundingBoxFormat.XYWH:
        bounding_box[..., 1].add_(bounding_box[..., 3]).sub_(spatial_size[0]).neg_()
    elif format == BoundingBoxFormat.XYWH_NORM:
        bounding_box[..., 1].add_(bounding_box[..., 3]).sub_(1).neg_()
    elif format == BoundingBoxFormat.CXCYWH:
        bounding_box[..., 1].sub_(spatial_size[0]).neg_()
    elif format == BoundingBoxFormat.CXCYWH_NORM:
        bounding_box[..., 1].sub_(1).neg_()
        
    return bounding_box


def vertical_flip_event(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int], 
):
    event = event.clone()
    event[:, -3] = spatial_size[0] - 1 - event[:, -3]
    
    return event


def vertical_flip(inpt):
    if isinstance(inpt, Datapoint):
        return inpt.vertical_flip()
    else:
        raise TypeError(f"Input should be be any Datapoint, but got {type(inpt)} instead.")


def resize_image_tensor(image: torch.Tensor, size: List[int]):
    shape = image.shape
    image = tvf.resize(image.view(-1, *shape[-3:]), size=size, interpolation=InterpolationMode.BILINEAR, antialias=True)
    image = image.view(*shape[:-3], *image.shape[-3:])
    return image


def resize_bounding_box(
    bounding_box: torch.Tensor, 
    spatial_size: Tuple[int, int], 
    size: List[int], 
):
    dtype = bounding_box.dtype
    bounding_box = bounding_box.clone()
    old_height, old_width = spatial_size
    new_height, new_width = size[0], size[1]
    w_ratio = new_width / old_width
    h_ratio = new_height / old_height
    ratios = torch.tensor([w_ratio, h_ratio, w_ratio, h_ratio], device=bounding_box.device)
    return (
        bounding_box.mul(ratios).to(dtype),
        (new_height, new_width),
    )


def lazily_resize_event(size: List[int]):
    """Lazily resize.
    
    `event` will somehow be resized to the given `target_size` in the model module.
    
    Therefore, only the target_size is recorded here.
    """
    new_height, new_width = size[0], size[1]
    target_size = (new_height, new_width)
    
    return target_size


def resize_event(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int], 
    size: List[int], 
):
    dtype = event.dtype
    old_height, old_width = spatial_size
    new_height, new_width = size[0], size[1]
    w_ratio = new_width / old_width
    h_ratio = new_height / old_height
    
    output = event.clone()
    # simply resize the x, y coordinates
    output[:, -4] = (output[:, -4] * w_ratio).int()
    output[:, -3] = (output[:, -3] * h_ratio).int()

    return output.to(dtype), (new_height, new_width)


def resize(
    inpt,
    size: List[int],
    lazily_resize_event: bool = False,
):
    if isinstance(inpt, Event):
        if lazily_resize_event:
            return inpt.lazily_resize(size)
        else:
            return inpt.resize(size)
    elif isinstance(inpt, Datapoint):
        return inpt.resize(size)
    else:
        raise TypeError(f"Input should be be any Datapoint, but got {type(inpt)} instead.")


def crop_image_tensor(image: torch.Tensor, top: int, left: int, height: int, width: int):
    return tvf.crop(image, top, left, height, width)


def crop_bounding_box(
    bounding_box: torch.Tensor, 
    format: BoundingBoxFormat, 
    spatial_size: Tuple[int, int], 
    top: int, 
    left: int, 
    height: int, 
    width: int, 
):
    # Crop or implicit pad if left and/or top have negative values
    normed = True if "NORM" in format.name else False
    if normed:
        if format == BoundingBoxFormat.XYXY_NORM:
            sub = [left / spatial_size[1], top / spatial_size[0], 
                   left / spatial_size[1], top / spatial_size[0]]
        else:
            sub = [left, top, 0, 0]
    else:
        if format == BoundingBoxFormat.XYXY:
            sub = [left, top, left, top]
        else:
            sub = [left, top, 0, 0]
    
    bounding_box = bounding_box - torch.tensor(sub, dtype=bounding_box.dtype, device=bounding_box.device)
    spatial_size = (height, width)
    
    # Let users decide externally whether to clamp
    # bounding_box = clamp_bounding_box(bounding_box, format=format, spatial_size=spatial_size)
    
    return bounding_box, spatial_size


def crop_event(
    event: torch.Tensor, 
    top: int, 
    left: int, 
    height: int, 
    width: int, 
):
    right = left + width
    bottom = top + height
    event = event[
        (event[:, -4] >= left) & (event[:, -4] < right) & 
        (event[:, -3] >= top) & (event[:, -3] < bottom)
    ]
    event[:, [-4, -3]] -= torch.tensor([left, top], dtype=event.dtype, device=event.device)
    spatial_size = (height, width)
    
    return event, spatial_size


def crop(inpt, top: int, left: int, height: int, width: int):
    if isinstance(inpt, Datapoint):
        return inpt.crop(top, left, height, width)
    else:
        raise TypeError(f"Input should be be any Datapoint, but got {type(inpt)} instead.")


def pad_image_tensor(
    image: torch.Tensor, 
    padding: List[int], 
    fill: Optional[Union[int, float, List[float]]] = None, 
    padding_mode: str = "constant", 
):
    return tvf.pad(image, padding, fill=fill, padding_mode=padding_mode)


def _parse_pad_padding(padding: Union[int, List[int]]):
    if isinstance(padding, int):
        pad_left = pad_right = pad_top = pad_bottom = padding
    elif isinstance(padding, (tuple, list)):
        if len(padding) == 1:
            pad_left = pad_right = pad_top = pad_bottom = padding[0]
        elif len(padding) == 2:
            pad_left = pad_right = padding[0]
            pad_top = pad_bottom = padding[1]
        elif len(padding) == 4:
            pad_left = padding[0]
            pad_top = padding[1]
            pad_right = padding[2]
            pad_bottom = padding[3]
        else:
            raise ValueError(
                f"Padding must be an int or a 1, 2, or 4 element tuple, not a {len(padding)} element tuple"
            )
    else:
        raise TypeError(f"`padding` should be an integer or tuple or list of integers, but got {padding}")

    return [pad_left, pad_right, pad_top, pad_bottom]


def pad_bounding_box(
    bounding_box: torch.Tensor,
    format: BoundingBoxFormat,
    spatial_size: Tuple[int, int],
    padding: List[int],
):
    left, right, top, bottom = _parse_pad_padding(padding)

    xywh_boxes = convert_format_bounding_box(
        bounding_box, 
        spatial_size=spatial_size, 
        old_format=format, 
        new_format=BoundingBoxFormat.XYWH, 
    )
    pad = [left, top, 0, 0]
    xywh_boxes = xywh_boxes + torch.tensor(pad, dtype=bounding_box.dtype, device=bounding_box.device)
    bounding_box = convert_format_bounding_box(
        xywh_boxes, 
        spatial_size=spatial_size, 
        old_format=BoundingBoxFormat.XYWH, 
        new_format=format, 
    )

    height, width = spatial_size
    height += top + bottom
    width += left + right
    spatial_size = (height, width)

    return bounding_box, spatial_size


def pad_event(
    event: torch.Tensor, 
    spatial_size: Tuple[int, int],
    padding: List[int], 
):
    left, right, top, bottom = _parse_pad_padding(padding)
    event = event.clone()
    event[:, [-4, -3]] += torch.tensor([left, top], dtype=event.dtype, device=event.device)
    height, width = spatial_size
    height += top + bottom
    width += left + right
    spatial_size = (height, width)
    
    return event, spatial_size


def pad(
    inpt,
    padding: List[int],
    fill: Optional[Union[int, float, List[float]]] = None,
    padding_mode: str = "constant",
):
    if isinstance(inpt, Image):
        return inpt.pad(padding, fill=fill, padding_mode=padding_mode)
    elif isinstance(inpt, Datapoint):
        return inpt.pad(padding)
    else:
        raise TypeError(f"Input should be be any Datapoint, but got {type(inpt)} instead.")


def jitter_bounding_box(
    bounding_box: torch.Tensor, 
    format: BoundingBoxFormat, 
    spatial_size: Tuple[int, int], 
    center_jitter_factor: float, 
    scale_jitter_factor: float, 
):
    
    cxcywh_boxes = convert_format_bounding_box(
        bounding_box, 
        spatial_size=spatial_size, 
        old_format=format, 
        new_format=BoundingBoxFormat.CXCYWH, 
    )
    
    offset_cxcy = (torch.rand(2) - 0.5) * center_jitter_factor * cxcywh_boxes[..., 2:4]
    jitter_wh = torch.exp(torch.randn(2) * scale_jitter_factor) * cxcywh_boxes[..., 2:4]
    
    cxcywh_boxes = torch.cat([cxcywh_boxes[..., :2] + offset_cxcy, jitter_wh], dim=-1)
    
    bounding_box = convert_format_bounding_box(
        cxcywh_boxes, 
        spatial_size=spatial_size, 
        old_format=BoundingBoxFormat.CXCYWH, 
        new_format=format, 
    )
    
    return bounding_box
