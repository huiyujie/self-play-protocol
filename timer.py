import time

class TimerError(Exception):
    """A custom exception used to report errors in use of Timer class"""

class Timer:
    def __init__(self, name=None):
        self._start_time = None
        self.total_time = 0

        if name:
            self.name = name
        else:
            self.name = "UNKNOW"

    def start(self, verbose=False):
        """Start a new timer"""
        if self._start_time is not None:
            raise TimerError(f"Timer is running. Use .stop() to stop it")

        if verbose:
            print(f"[{self.name.upper()}] starts")
        self._start_time = time.perf_counter()

    def stop(self, verbose=False):
        """Stop the timer, and report the elapsed time"""
        if self._start_time is None:
            raise TimerError(f"Timer is not running. Use .start() to start it")

        elapsed_time = time.perf_counter() - self._start_time
        self._start_time = None
        self.total_time += elapsed_time
        if verbose:
            print(f"[{self.name.upper()}] stops, elapse {elapsed_time:.2f} secs and {self.total_time/60:.2f} mintues in total")

    def get_time(self):
        return self.total_time

    def reset_timer(self):
        self.total_time = 0