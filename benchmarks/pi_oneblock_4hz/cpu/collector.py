"""Use owned IQ in the stock synchronous renderer with recording disabled."""

from dataclasses import asdict, replace
from functools import wraps
from unittest.mock import patch

import numpy as np

from spf.dataset.spf_dataset import v5inferencedataset


def owned_iq_collector_type(stock_collector, dataset):
    if (type(dataset) is not v5inferencedataset or "signal_matrix" not in dataset.skip_fields
            or getattr(dataset.write_to_idx, "__func__", None) is not v5inferencedataset.write_to_idx
            or getattr(dataset.render_session, "__func__", None) is not v5inferencedataset.render_session):
        raise ValueError("Owned IQ requires the stock synchronous renderer with IQ excluded from the queue")

    class OwnedIqCollector(stock_collector):
        def write_to_record_matrix(self, thread_idx, record_idx, data):
            if self.data_filename is not None:
                raise ValueError("Owned IQ collector requires recording to be disabled")
            matrix = data.signal_matrix
            if (type(matrix) is not np.ndarray or matrix.base is not None or not matrix.flags.owndata
                    or not matrix.flags.c_contiguous or matrix.dtype != np.complex64
                    or matrix.ndim != 2 or matrix.shape[0] != 2):
                raise RuntimeError("Owned IQ collector expected an independent contiguous complex64 block")

            # Let the stock writer assign pose with both output sinks disabled.
            # The two radio workers each get a private writer for this call.
            pose_writer = stock_collector.__new__(stock_collector)
            pose_writer.position_controller = self.position_controller
            pose_writer.yaml_config = self.yaml_config
            pose_writer.realtime_v5inf = None
            pose_writer.data_filename = None
            pose_writer.write_to_record_matrix(thread_idx, record_idx, data)

            payload = asdict(replace(data, signal_matrix=None))
            payload["signal_matrix"] = matrix.reshape(1, 1, *matrix.shape)
            # write_to_idx renders synchronously and removes signal_matrix before
            # queuing features. The promoted DSP reads IQ and owns its output.
            self.realtime_v5inf.write_to_idx(record_idx, thread_idx, payload)

    return OwnedIqCollector


def with_owned_iq_collector(runner, benchmark):
    @wraps(benchmark)
    def run(args, config, dataset, wrapper, receivers):
        if args.record:
            raise ValueError("Owned IQ collector requires recording to be disabled")
        collector = owned_iq_collector_type(runner.DroneDataCollectorRawV7, dataset)
        with patch.object(runner, "DroneDataCollectorRawV7", collector):
            return benchmark(args, config, dataset, wrapper, receivers)

    return run
