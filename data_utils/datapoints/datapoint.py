from torch import Tensor
from typing import Optional, Any


class Datapoint:
    
    def to(self, *args, **kwargs):
        self.data: Tensor = self.data.to(*args, **kwargs)
        return self
    
    @property
    def shape(self):
        return self.data.shape
    
    def size(self, dim: Optional[int] = None):
        return self.data.size(dim)
    
    @property
    def dtype(self):
        return self.data.dtype
    
    @property
    def device(self):
        return self.data.device
    
    def _make_repr(self, **kwargs: Any) -> str:
        if len(kwargs) == 0:
            return f"{self.__class__.__name__.lower()}_{self.data.__repr__()}"
        else:
            extra_repr = ", ".join(f"{key}={value}" for key, value in kwargs.items())
            return f"{self.__class__.__name__.lower()}_{self.data.__repr__()[:-1]}, {extra_repr})"
