import os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__))).replace('\\', '/')
os.environ['PROJECT_ROOT'] = PROJECT_ROOT
import sys
sys.path.append(PROJECT_ROOT)

import hydra
import logging
from omegaconf import DictConfig, OmegaConf

from data_utils import names2datasets
from lib.core.tracker import TrackerWrapper
from data_utils.datasets.sequence import SequenceList

from lib.utils.misc import init_seeds, prune_name
OmegaConf.register_new_resolver("prune_name", lambda x: prune_name(x))
OmegaConf.register_new_resolver("eval", eval)
log = logging.getLogger(__name__)


def run_tracker(cfg, run_id):
    visualization = cfg.params.TEST.get('VISUALIZATION', False)
    tracker = TrackerWrapper(cfg, run_id, visualization=visualization)

    processes = cfg.params.TEST.get('PROCESSES', 0)
    num_gpus = cfg.params.TEST.get('NUM_GPUS', None)
    if num_gpus is None:
        if os.environ.get('CUDA_VISIBLE_DEVICES', None) is None:
            num_gpus = 0
        else:
            num_gpus = len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))

    datasets = names2datasets(cfg, cfg.params.TEST.DATASETS_NAME, cfg.params.DATA.EVENT_SPLIT_MODE).datasets
    sequence = cfg.params.TEST.get('SEQ_NAME', None)
    if sequence is not None:
        seq_list = SequenceList()
        for dataset in datasets:
            seq_list += dataset.seqs
        seq_list = SequenceList([seq_list[sequence]])
        tracker.run_dataset(seq_list, processes=processes, num_gpus=num_gpus)
    else:
        for dataset in datasets:
            tracker.run_dataset(dataset.seqs, processes=processes, num_gpus=num_gpus)


@hydra.main(version_base="1.3", config_path="configs", config_name="debug")
def main(cfg: DictConfig):
    init_seeds(413)
    
    OmegaConf.set_struct(cfg, False)

    run_id = cfg.params.TEST.get('RUN_ID', None)
    run_tracker(cfg, run_id)


if __name__ == '__main__':
    main()
