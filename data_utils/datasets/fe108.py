import os

from .sequence import Sequence, SequenceList
from .vision import SeqDataset


class FE108(SeqDataset):
    """
    [FE108 dataset](https://zhangjiqing.com/dataset/).
    
    FE108:
      |
      ---- seq_1
             |
             +--- img    # 000x.jpg (start from 1)
             +--- event_[split_mode]  # 000x.h5, xytp format with t_range
             ---- groundtruth_rect.txt
    """
    SPLIT_FILE = {'train': 'fe108_train.txt',
                  'test': 'fe108_test.txt'}
    
    def __init__(
        self, 
        root: str, 
        split: str = 'train',   # train, test, all
        event_split: str = 'eoe',  # eoe (fp), soe (bp), tf_fp, tf_bp, be
    ) -> None:
        super().__init__(root=root, split=split, event_split=event_split)
    
    @property
    def resolution(self):
        return (260, 346)  # (H,W)
    
    def loadseqs(self):
        if self.split == 'all':
            split_list = ['train', 'test']
        elif self.split in ['train', 'test']:
            split_list = [self.split]
        else:
            raise ValueError(f"Unknown split name '{self.split}'")
        
        seq_list = []
        fps_info = {}
        for _split in split_list:
            # read split file
            with open(os.path.join(self.data_specs_dir, FE108.SPLIT_FILE[_split])) as f:
                seq_list += [line.strip() for line in f.readlines()]
        
        # read fps info file
        with open(os.path.join(self.data_specs_dir, 'fe108_fps.txt'), 'r') as f:
            for line in f.readlines():
                sequence_name, fps = line.split(",")
                if sequence_name in seq_list:
                    fps_info[sequence_name] = int(fps)
        
        seqs = SequenceList()
        for seq_name in seq_list:
            _seq = Sequence(
                dataset=self.__class__.__name__ , 
                name=seq_name, 
                frame_dir=os.path.join(self.root, seq_name, 'img'), 
                frame_ext='jpg', 
                event_file=os.path.join(self.root, seq_name, 'events.h5'), 
                event_split=self.event_split, 
                bbox_file=os.path.join(self.root, seq_name, 'groundtruth_rect.txt'), 
                resolution=self.resolution, 
                fps=fps_info[seq_name], 
            )
            seqs.append(_seq)
        return seqs
