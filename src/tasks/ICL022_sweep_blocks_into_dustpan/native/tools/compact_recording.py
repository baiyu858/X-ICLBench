"""Reuse the shared synchronized writer with bounded zstd depth buffers."""
import pyarrow as pa
import pyarrow.parquet as pq

from shared_runtime.synchronized_parquet import SynchronizedParquet


class CompactDepthRecording(SynchronizedParquet):
    def flush(self):
        depth = self.rows['depth']
        if depth:
            table = pa.Table.from_pylist(depth)
            if 'depth' not in self.writers:
                self.writers['depth'] = pq.ParquetWriter(
                    self.output/'depth.parquet',table.schema,compression='zstd',
                    compression_level=12,
                    use_dictionary=[name for name in table.schema.names if name!='depth_data'])
            self.writers['depth'].write_table(table)
            depth.clear()
        super().flush()
