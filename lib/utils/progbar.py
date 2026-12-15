import os
import sys
import time
import numpy as np

from .io_utils import print_msg
from .misc import num2str


class Progbar:
    def __init__(self, name=None, epoch=None, max_epoch=None, target=None, width=20,
                 visible_fields=None):
        """
        Args:
            target (int): Total number of steps (batches) expected, None if unknown.
            width (int): Progress bar width on screen.
        """
        self.target = target
        self.width = width
        self.visible_fields = visible_fields
        
        if max_epoch:
            numdigits = int(np.log10(max_epoch)) + 1
            self.prefix = f'{name} Epoch {epoch:{numdigits}d}/{max_epoch}'
        else:
            self.prefix = ''
        
        self._dynamic_display = (
            (hasattr(sys.stdout, "isatty") and sys.stdout.isatty())
            or "ipykernel" in sys.modules
            or "posix" in sys.modules
            or "PYCHARM_HOSTED" in os.environ
        )
        
        self._total_width = 0
        self._prev_total_width = 0
        self._start = time.time()
        self._time_after_first_step = None
        
    def update(self, current, stats=None):
        """
        Args:
            stats (Dict[str, Any]): Metrics in this dict will be displayed as-is.
        """
        now = time.time()
        
        self._clear_stdout()  # Clear the content in the stdout.
        if self.target is None:
            finalize = False  # Since `target` is unknown, the end is also unknown.
        else:
            finalize = current >= self.target
        
        bar = 'Batch ' if self.prefix == '' else self.prefix + ' - Batch '
        if self.target is not None:
            bar += self._make_progbar(current)
        else:
            bar += f'{current:7d}/Unknown'
            
        # time of processing a batch
        time_per_unit = self._estimate_step_duration(current, now)
        
        info = f" - {self._format_time(now - self._start)}"  # Total elapsed time
        if self.target is None or finalize:
            speed_info = self._format_time(time_per_unit, 'batch')
            info += ' {}'.format(speed_info)
        else:
            eta = time_per_unit * (self.target - current)  # Estimated time of arrival
            eta_format = self._format_time(eta)
            info = ' - ETA: {:s}'.format(eta_format)
        
        # statistics information
        info += self._stats_info(stats, self.visible_fields)
        
        message = bar + info
        self._total_width = len(message)
        if self._prev_total_width > self._total_width:
            message += ' ' * (self._prev_total_width - self._total_width)
        if finalize:
            message += '\n'
        self._prev_total_width = self._total_width
        print_msg(message)
    
    def _clear_stdout(self):
        if self._dynamic_display:
            sys.stdout.write('\b' * self._prev_total_width)
            sys.stdout.write('\r')
        else:
            sys.stdout.write('\n')
    
    def _make_progbar(self, current):
        # make the progress bar
        numdigits = int(np.log10(self.target)) + 1
        bar = f'{current:{numdigits}d}/{self.target} ['
        prog = float(current) / self.target
        prog_width = int(self.width * prog)
        if prog_width > 0:
            bar += '=' * (prog_width - 1)
            if current < self.target:
                bar += '>'
            else:
                bar += '='
        bar += '.' * (self.width - prog_width)
        bar += ']'
        return bar
    
    def _estimate_step_duration(self, current, now):
        if current:
            if self._time_after_first_step is not None and current > 1:
                time_per_unit = (now - self._time_after_first_step) / (current - 1)
            else:
                time_per_unit = (now - self._start) / current
                
            if current == 1:
                self._time_after_first_step = now
            return time_per_unit
        else:
            return 0
    
    def _format_time(self, time_sec, unit_name=None):
        formatted = ""
        if time_sec >= 3600:
            hour = time_sec // 3600
            minute = time_sec % 3600 // 60
            second = round(time_sec % 60)
            if second == 60:
                second = 0
                minute += 1
                if minute == 60:
                    minute = 0
                    hour += 1
            formatted += '{:.0f}:{:2.0f}:{:2.0f}'.format(hour, minute, second)
            
        elif time_sec >= 60:
            minute = time_sec // 60
            second = round(time_sec % 60)
            if second == 60:
                second = 0
                minute += 1
            if minute == 60:
                minute = 0
                formatted += '{:.0f}:{:2.0f}:{:2.0f}'.format(1, minute, second)
            else:
                formatted += '{:.0f}:{:2.0f}'.format(minute, second)
                
        elif time_sec >= 1 or time_sec == 0:
            formatted += '{:.0f}s'.format(time_sec)
        
        elif time_sec >= 1e-3:
            out = time_sec * 1e3
            if round(out) == 1000:
                formatted += '{:.0f}s'.format(1)
            else:
                formatted += '{:.0f}ms'.format(out)
        
        else:
            out = time_sec * 1e6
            if round(out) == 1000:
                formatted += '{:.0f}ms'.format(1)
            else:
                formatted += '{:.0f}us'.format(out)

        if unit_name:
            formatted += ('/' + unit_name)
        return formatted
    
    def _stats_info(self, stats, visible_fields):
        stats_info = ''
        if stats is not None and stats != {}:
            for k, v in stats.items():
                if visible_fields and k in visible_fields:
                    stats_info += ' - {}: {}'.format(k, v)
        return stats_info
