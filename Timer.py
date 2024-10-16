import time

"""
A simple non-nested timer. 
"""


class Timer:
    def __init__(self):
        self.start_time = None
        self.end_time = None

    def start(self):
        if self.start_time is not None:
            raise RuntimeError("Timer is already running")
        self.start_time = time.time()
        self.end_time = None

    def stop(self):
        if self.start_time is None:
            raise RuntimeError("Timer is not running")
        self.end_time = time.time()

    def elapsed_time(self):
        if self.start_time is None:
            raise RuntimeError("Timer has not been started")
        if self.end_time is None:
            raise RuntimeError("Timer has not been stopped")
        elapse = self.end_time - self.start_time
        self.start_time = None
        return elapse
