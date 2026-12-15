import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms.functional as tvf
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks

from data_utils.datapoints import BoundingBox


class ImageViewer:
    def __init__(self):        
        self.window_name = 'Image Viewer'
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        
        self.font = cv2.FONT_HERSHEY_COMPLEX_SMALL
        self.font_scale = 1
        self.font_thickness = 1
        
    def show(self, images):
        """
        Args:
            images (list[dict]): A list with different views of a frame. Each dict 
                contains the `img` and `bbox` (list) info.
        """
        combined_image = None
        for image_bbox_dict in images:
            img = image_bbox_dict.get('img', None)
            if img is None:
                continue
            elif isinstance(img, torch.Tensor):
                img = tvf.to_pil_image(img)
                img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            bboxes = image_bbox_dict.get('bbox', None)
            fid = image_bbox_dict.get('fid', None)
            if fid is not None:
                cv2.putText(img, '#{}'.format(fid), 
                            (20, 20), self.font, 
                            self.font_scale, (0, 255, 255), self.font_thickness)
            iou = image_bbox_dict.get('iou', None)
            if iou is not None:
                cv2.putText(img, 'IoU: {:.2f}'.format(iou), 
                            (20, 20), self.font, 
                            self.font_scale, (0, 0, 0), self.font_thickness)
            conf_score = image_bbox_dict.get('conf_score', None)
            if conf_score is not None:
                cv2.putText(img, 'Conf: {:.2f}'.format(conf_score), 
                            (20, 40), self.font, 
                            self.font_scale, (0, 0, 0), self.font_thickness)
            if bboxes is not None:
                for i, box in enumerate(bboxes):
                    # the first box is the gt_box
                    x, y, w, h = box
                    cv2.rectangle(img, 
                                  (int(x), int(y)), 
                                  (int(x+w), int(y+h)), 
                                  (0, 255, 0) if i == 0 else (0, 0, 255), 
                                  2)
                
            if combined_image is None:
                combined_image = img
            else:
                combined_image = cv2.hconcat([combined_image, img])
            
        cv2.imshow(self.window_name, combined_image)
        
        key = cv2.waitKey(1)
        if key == ord('q'):
            cv2.destroyAllWindows()
            return False
        elif key == ord('p'):
            while True:
                key = cv2.waitKey(1)
                if key == ord('p'):
                    return True
        
        return True


def plot(imgs, row_title=None, show=True, save_path=None, **imshow_kwargs):
    if not isinstance(imgs[0], list):
        # Make a 2d grid even if there's just 1 row
        imgs = [imgs]

    num_rows = len(imgs)
    num_cols = len(imgs[0])
    _, axs = plt.subplots(nrows=num_rows, ncols=num_cols, squeeze=False)
    for row_idx, row in enumerate(imgs):
        for col_idx, img in enumerate(row):
            boxes = None
            masks = None
            if isinstance(img, tuple):
                img, target = img
                if isinstance(target, dict):
                    boxes = target.get("boxes")
                    masks = target.get("masks")
                elif isinstance(target, BoundingBox):
                    boxes = target.convert_to('XYXY').reshape(-1, 4)
                elif isinstance(target, torch.Tensor):
                    boxes = target.reshape(-1, 4)
                else:
                    raise ValueError(f"Unexpected target type: {type(target)}")
            if img.ndim == 2:
                img = img.unsqueeze(0)
            if img.dtype.is_floating_point and img.min() < 0:
                # Poor man's re-normalization for the colors to be OK-ish. This
                # is useful for images coming out of Normalize()
                img -= img.min()
                img /= img.max()

            img = tvf.convert_image_dtype(img, torch.uint8)
            if boxes is not None:
                img = draw_bounding_boxes(img, boxes, colors="yellow", width=3)
            if masks is not None:
                img = draw_segmentation_masks(img, masks.to(torch.bool), colors=["green"] * masks.shape[0], alpha=.65)

            ax = axs[row_idx, col_idx]
            ax.imshow(img.permute(1, 2, 0).numpy(), **imshow_kwargs)
            ax.set(xticklabels=[], yticklabels=[], xticks=[], yticks=[])

    if row_title is not None:
        for row_idx in range(num_rows):
            axs[row_idx, 0].set(ylabel=row_title[row_idx])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    
    if show:
        plt.show()
