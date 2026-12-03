"""Select the dataset's incoming queue when constructing the frozen dataset."""

from contextlib import contextmanager
from multiprocessing.queues import Queue as MultiprocessingQueue
import os
from queue import Queue
from unittest.mock import patch

import spf.dataset.spf_dataset as dataset_module


class InProcessQueue(Queue):
    def __init__(self):
        super().__init__()
        self.owner_pid = os.getpid()

    def _check_owner(self):
        if os.getpid() != self.owner_pid:
            raise RuntimeError("Dataset's thread queue may only be used within its owner process")

    def put(self, item, block=True, timeout=None):
        self._check_owner()
        return super().put(item, block=block, timeout=timeout)

    def get(self, block=True, timeout=None):
        self._check_owner()
        return super().get(block=block, timeout=timeout)


class MultiprocessingProxy:
    Queue = InProcessQueue

    def __init__(self, original):
        self.original = original

    def __getattr__(self, name):
        return getattr(self.original, name)


QUEUE_CLASSES = {"mp": MultiprocessingQueue, "thread": InProcessQueue}


def queue_details(dataset, transport):
    incoming = dataset.incoming_queue
    cls = type(incoming)
    if cls is not QUEUE_CLASSES[transport] or not dataset.reader_thread.is_alive():
        raise RuntimeError(f"Unexpected queue class or inactive reader for {transport}: {cls!r}")
    owner = getattr(incoming, "owner_pid", None)
    if transport == "thread" and owner != os.getpid():
        raise RuntimeError("Unexpected queue owner")
    return {
        "transport": transport,
        "class": f"{cls.__module__}.{cls.__qualname__}",
        "implementation": "queue.Queue" if transport == "thread" else "multiprocessing.Queue",
        "process_id": os.getpid(),
        "queue_owner_pid": owner,
    }


@contextmanager
def open_dataset(transport, **kwargs):
    original = dataset_module.multiprocessing
    if transport == "thread":
        with patch.object(dataset_module, "multiprocessing", MultiprocessingProxy(original)):
            dataset = dataset_module.v5inferencedataset(**kwargs)
    elif transport == "mp":
        dataset = dataset_module.v5inferencedataset(**kwargs)
    else:
        raise ValueError(f"Unknown queue transport: {transport}")
    try:
        with dataset:
            queue_details(dataset, transport)
            yield dataset
    finally:
        if dataset.reader_thread.is_alive():
            raise RuntimeError("The dataset reader did not stop within its shutdown timeout")
