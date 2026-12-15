from torch.utils.data import ConcatDataset

from data_utils.datasets import FE108, VisEvent, COESOT


def names2datasets(cfg, name_list, event_split):
    all_name_dict = {
        'fe108_train_e': {'class': FE108, 'path': cfg.env.dataset.fe108, 'split': 'train'},
        'fe108_test_e':  {'class': FE108, 'path': cfg.env.dataset.fe108, 'split': 'test'},
        'fe108_track':  {'class': FE108, 'path': cfg.env.dataset.fe108, 'split': 'test'},
        
        'visevent_train_e': {'class': VisEvent, 'path': cfg.env.dataset.visevent, 'split': 'train'},
        'visevent_test_e':  {'class': VisEvent, 'path': cfg.env.dataset.visevent, 'split': 'test'},
        'visevent_track':  {'class': VisEvent, 'path': cfg.env.dataset.visevent, 'split': 'test'},
        
        'coesot_train_e': {'class': COESOT, 'path': cfg.env.dataset.coesot, 'split': 'train'},
        'coesot_test_e':  {'class': COESOT, 'path': cfg.env.dataset.coesot, 'split': 'test'},
        'coesot_track':  {'class': COESOT, 'path': cfg.env.dataset.coesot, 'split': 'test'},
    }
    
    datasets = []
    for i, name in enumerate(name_list):
        name = name.lower()
        # FE108
        tmp_dict = all_name_dict[name]
        datasets.append(
            tmp_dict['class'](root=tmp_dict['path'], split=tmp_dict['split'], event_split=event_split)
        )
    
    return ConcatDataset(datasets)
