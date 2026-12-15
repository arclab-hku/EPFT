
import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from typing import Any, cast, Dict, List, Literal, Optional, Sequence, Tuple, Type, Union


from . import functional as F
from ._transform import Transform, _RandomApplyTransform
from data_utils.datapoints import BoundingBox, BoundingBoxFormat, Event


class RandomHorizontalFlip(_RandomApplyTransform):
    """Horizontally flip the input with a given probability.

    Args:
        p (float, optional): probability of the input being flipped. Default value is 0.5
    """
    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        return F.horizontal_flip(inpt)


class RandomVerticalFlip(_RandomApplyTransform):
    """Vertically flip the input with a given probability.
    
    Args:
        p (float, optional): probability of the input being flipped. Default value is 0.5
    """
    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        return F.vertical_flip(inpt)


class Resize(Transform):
    """Resize the input to the given size.
    """
    def __init__(
        self,
        size: Union[int, Sequence[int]],
        lazily_resize_event: bool = False, 
    ) -> None:
        super().__init__()

        if isinstance(size, int):
            size = [size, size]
        elif isinstance(size, (list, tuple)) and len(size) in {1, 2}:
            size = list(size)
        else:
            raise ValueError(
                f"size can either be an integer or a list or tuple of one or two integers, " f"but got {size} instead."
            )
        self.size = size
        self.lazily_resize_event = lazily_resize_event

    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        return F.resize(
            inpt,
            self.size,
            lazily_resize_event=self.lazily_resize_event,
        )


class PosScaleJitteredCrop(Transform):
    """Jitter the groundtruth bbox and extract a square patch centered at the jittered bbox
        of area `crop_ratio^2` times the jittered bbox area.

    Args:
        center_jitter_factor (float): Center jitter factor, e.g., the jitter distance
            `max_offset_xy = r0 * center_jitter_factor * length` where:
                - `r0`: a rand parameters in [-0.5, 0.5)
                - `length`: the side length of a square region.
        scale_jitter_factor (float): Scale jitter standard deviation, e.g., the jitterred width 
            and height `jittered_wh = exp(r1 * scale_jitter_factor) * bbox_wh` where:
                - `r1` is a rand parameters following N~(0,1).
        crop_ratio (float): The ratio between the side length of the crop region 
            compared to the one of the base region.
        fill (number or tuple or dict, optional): Pixel fill value used when the  ``padding_mode`` is constant.
            Default is 0. If a tuple of length 3, it is used to fill R, G, B channels respectively.
            Fill value can be also a dictionary mapping data type to the fill value, e.g.
            ``fill={datapoints.Image: 127, datapoints.Mask: 0}`` where ``Image`` will be filled with 127 and
            ``Mask`` will be filled with 0.
        padding_mode (str, optional): Type of padding. Should be: constant, edge, reflect or symmetric.
            Default is constant.

            - constant: pads with a constant value, this value is specified with fill

            - edge: pads with the last value at the edge of the image.

            - reflect: pads with reflection of image without repeating the last value on the edge.
              For example, padding [1, 2, 3, 4] with 2 elements on both sides in reflect mode
              will result in [3, 2, 1, 2, 3, 4, 3, 2]

            - symmetric: pads with reflection of image repeating the last value on the edge.
              For example, padding [1, 2, 3, 4] with 2 elements on both sides in symmetric mode
              will result in [2, 1, 1, 2, 3, 4, 4, 3]
        negative_crop (bool): If True, the cropped region will not contain the target bbox.
        neg_iou_threshold (float): The threshold of the intersection over the target bbox area (IoT). 
            If negative_crop and the IoT is larger than the threshold, the cropped region will be resampled.
            If the resample times exceed the max_tries, the final cropped region will be used and marked as positive.
    """
    def __init__(
        self,
        center_jitter_factor: float,
        scale_jitter_factor: float,
        crop_ratio: float,
        fill = 0,
        padding_mode: Literal["constant", "edge", "reflect", "symmetric"] = "constant",
        negative_crop: bool = False,
        neg_inter_threshold: float = 0.3,
    ) -> None:
        super().__init__()

        self.center_jitter_factor = center_jitter_factor
        self.scale_jitter_factor = scale_jitter_factor
        self.crop_ratio = crop_ratio
        self.fill = fill
        self.padding_mode = padding_mode
        self.negative_crop = negative_crop
        self.neg_inter_threshold = neg_inter_threshold
        
    def _get_params(self, flat_inputs: List[Any]) -> Dict[str, Any]:
        self.meet_neg_threshold = self.negative_crop  # indicate whether the current crop is negative
        height, width = F.query_spatial_size(flat_inputs)
        pad_left = pad_right = pad_top = pad_bottom = 0

        # get the bbox
        bbox_idx = [i for i, x in enumerate(flat_inputs) if isinstance(x, BoundingBox)]
        # ! Note: use the first bbox if there are multiple bboxes
        bbox: BoundingBox = flat_inputs[bbox_idx[0]]
        bbox = BoundingBox.wrap_like(bbox, bbox.data.squeeze())
        assert bbox.data.dim() == 1, "Only need one bbox for cropping."
        bbox = bbox.convert_to(BoundingBoxFormat.XYWH)
        
        is_valid = bbox.is_valid()
        if not is_valid:
            bbox.data[..., 0:2] = torch.tensor([width, height]) / 2
            bbox.data[..., 2:4] = torch.max(bbox.data[..., 2:4], torch.tensor([2, 2], device=bbox.device, dtype=bbox.dtype))
        
        # jitter the bbox to get the cropped center and size
        jittered_wh = torch.exp(torch.randn(2).to(device=bbox.device) * self.scale_jitter_factor) * bbox.data[2:4]
        sz = jittered_wh.prod().sqrt()
        max_offset_xy = (torch.rand(2).to(device=bbox.device) - 0.5) * self.center_jitter_factor * sz
        cropped_center = bbox.data[0:2] + 0.5 * bbox.data[2:4] + max_offset_xy
        cropped_height = cropped_width = round(float(sz * self.crop_ratio))
        if self.negative_crop:
            if not is_valid:
                # crop center region
                cropped_center = torch.tensor([width, height]) / 2
                ratio = 1 / 8
                cropped_height = round(bbox.spatial_size[0] * ratio)
                cropped_width = round(bbox.spatial_size[1] * ratio)
            else:
                bbox_xyxy = bbox.convert_to(BoundingBoxFormat.XYXY)
                stop_random_crop = False
                max_tries = 2
                tries = 0
                while not stop_random_crop:
                    cropped_center = torch.rand(2) * torch.tensor([width, height])
                    cropped_height = cropped_width = round(float(bbox.data[2:4].prod().sqrt() * self.crop_ratio))
                    cropped_region_xyxy = torch.tensor([cropped_center[0] - 0.5 * cropped_width, 
                                                        cropped_center[1] - 0.5 * cropped_height, 
                                                        cropped_center[0] + 0.5 * cropped_width, 
                                                        cropped_center[1] + 0.5 * cropped_height])
                    intersection = torch.tensor([max(0, min(bbox_xyxy.data[2], cropped_region_xyxy.data[2]) - max(bbox_xyxy.data[0], cropped_region_xyxy[0])), 
                                                max(0, min(bbox_xyxy.data[3], cropped_region_xyxy[3]) - max(bbox_xyxy.data[1], cropped_region_xyxy[1]))])
                    iot = intersection.prod() / bbox.data[2:].prod()
                    if iot <= self.neg_inter_threshold:
                        stop_random_crop = True
                    else:
                        tries += 1
                        if tries >= max_tries:
                            # if exceeds the max_tries, then use the final cropped_center
                            stop_random_crop = True
                            self.meet_neg_threshold = False
        
        # padding
        xs_min = round(float(cropped_center[0]) - 0.5 * cropped_width)
        ys_min = round(float(cropped_center[1]) - 0.5 * cropped_height)
        xs_max = round(float(cropped_center[0]) + 0.5 * cropped_width)
        ys_max = round(float(cropped_center[1]) + 0.5 * cropped_height)
        pad_left = 0 if xs_min >= 0 else abs(xs_min)
        pad_top = 0 if ys_min >= 0 else abs(ys_min)
        pad_right = 0 if xs_max <= width else xs_max - width
        pad_bottom = 0 if ys_max <= height else ys_max - height
        padding = [pad_left, pad_top, pad_right, pad_bottom]  # this padding will be parsed in `F.pad`
        needs_pad = any(padding)

        # top-left corner of the crop region
        top = max(0, ys_min)
        left = max(0, xs_min)

        params = dict(
            top=top,
            left=left,
            height=cropped_height,
            width=cropped_width,
            needs_pad=needs_pad,
            padding=padding,
        )

        return params
    
    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        if params["needs_pad"]:
            inpt = F.pad(inpt, padding=params["padding"], fill=self.fill, padding_mode=self.padding_mode)

        inpt = F.crop(inpt, top=params["top"], left=params["left"], height=params["height"], width=params["width"])

        return inpt


class JitterPreviousBoundingBox(Transform):
    def __init__(self, center_jitter_factor: float, scale_jitter_factor: float) -> None:
        super().__init__()
        self.center_jitter_factor = center_jitter_factor
        self.scale_jitter_factor = scale_jitter_factor
        
    def _transform(self, inpt: Any, params: Dict[str, Any]) -> Any:
        if isinstance(inpt, BoundingBox):
            return inpt.jitter(self.center_jitter_factor, self.scale_jitter_factor)
        else:
            return inpt
        
    def forward(self, *inputs: Any) -> Any:
        """Override the forward method.
        
        Only class BoundingBox with keyword 'last_bbox' needs to be jittered.
        """
        flat_inputs, spec = tree_flatten(inputs if len(inputs) > 1 else inputs[0])
        self._check_inputs(flat_inputs)
        
        # Recursively check if the input needs to be transformed
        needs_transform_list_bbox = [False,] * len(flat_inputs)
        start = 0
        end = 0
        for context, child_spec in zip(spec.context, spec.children_specs):
            end += child_spec.num_leaves
            if 'last_bbox' in context:
                needs_transform_list_bbox[start:end] = [True,] * child_spec.num_leaves
            start = end

        needs_transform_list_origin = self._needs_transform_list(flat_inputs)
        
        needs_transform_list = [
            needs_transform_bbox and needs_transform_origin
            for needs_transform_bbox, needs_transform_origin in zip(needs_transform_list_bbox, needs_transform_list_origin)
        ]
        
        params = self._get_params(
            [inpt for (inpt, needs_transform) in zip(flat_inputs, needs_transform_list) if needs_transform]
        )

        flat_outputs = [
            self._transform(inpt, params) if needs_transform else inpt
            for (inpt, needs_transform) in zip(flat_inputs, needs_transform_list)
        ]

        return tree_unflatten(flat_outputs, spec)
