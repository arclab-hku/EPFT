import os

from .sequence import Sequence, SequenceList
from .vision import SeqDataset


class VisEvent(SeqDataset):
    """[VisEvent dataset](https://github.com/wangxiao5791509/VisEvent_SOT_Benchmark).

    VisEvent:
        |
        ---- test_subset
                  |
                  ---- seq_1
                         +--- vis_imgs  # (rename to img), frame000x.bmp  (start from 0)
                         +--- event_[split_mode]  # frame000x.h5, xytp format with t_range
                         ---- absent_label.txt
                         ---- groundtruth.txt
        +--- train_subset
    """
    SPLIT_DIR = {'train': 'train_subset', 
                 'test': 'test_subset'}
    FPS_FILE = {'train': 'visevent_train_subset_fps.txt', 
                'test': 'visevent_test_subset_fps.txt'}
    SPLIT_FILE = {
        'train': 'visevent_train_subset_valid.txt',
        'test': 'visevent_aedat4HARDVS_list.txt',  # 'visevent_test_subset_valid'
    }
    
    def __init__(
        self, 
        root: str, 
        split: str = 'train',  # train, test, all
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
        
        seq_list = {}
        fps_info = {}
        for _split in split_list:
            # read split file
            if _split == 'train':
                with open(os.path.join(self.data_specs_dir, VisEvent.SPLIT_FILE['train'])) as f:
                    seq_list[_split] = [line.strip() for line in f.readlines()]
            elif _split == 'test':
                with open(os.path.join(self.data_specs_dir, VisEvent.SPLIT_FILE['test'])) as f:
                    seq_list[_split] = [line.strip() for line in f.readlines()]
            
            # read fps info file
            with open(os.path.join(self.data_specs_dir, VisEvent.FPS_FILE[_split]), 'r') as f:
                for line in f.readlines():
                    sequence_name, fps = line.split(",")
                    if sequence_name in seq_list[_split]:
                        fps_info[sequence_name] = int(fps)
        
        seqs = SequenceList()
        for _split in split_list:
            for seq_name in seq_list[_split]:
                _seq = Sequence(
                    dataset=self.__class__.__name__ , 
                    name=seq_name, 
                    frame_dir=os.path.join(self.root, VisEvent.SPLIT_DIR[_split], seq_name, 'vis_imgs'), 
                    frame_ext='bmp', 
                    event_file=os.path.join(self.root, VisEvent.SPLIT_DIR[_split], seq_name, 'events.h5'), 
                    event_split=self.event_split, 
                    bbox_file=os.path.join(self.root, VisEvent.SPLIT_DIR[_split], seq_name, 'groundtruth.txt'), 
                    visible_file=os.path.join(self.root, VisEvent.SPLIT_DIR[_split], seq_name, 'absent_label.txt'),
                    resolution=self.resolution, 
                    fps=fps_info[seq_name], 
                )
                seqs.append(_seq)
        return seqs
