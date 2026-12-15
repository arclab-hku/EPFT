from .misc import num2str


class StatValue:
    def __init__(self):
        self.clear()

    def reset(self):
        self.val = 0

    def clear(self):
        self.reset()
        self.history = []

    def update(self, val):
        self.val = val
        self.history.append(self.val)
        
    def __repr__(self):
        return num2str(self.val)


class AverageMeter(object):
    """Computes and stores the average and current value."""
    def __init__(self):
        self.clear()
        self.has_new_data = False

    def reset(self):
        self.val = 0
        self.sum = 0
        self.count = 0
        self.avg = 0

    def clear(self):
        self.reset()
        self.history = []

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def new_epoch(self):
        if self.count > 0:
            self.history.append(self.avg)  # epoch history
            self.reset()
            self.has_new_data = True
        else:
            self.has_new_data = False
            
    def __repr__(self):
        return num2str(self.avg)
