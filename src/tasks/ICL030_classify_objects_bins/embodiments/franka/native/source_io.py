"""Read frozen raw JSON or its byte-preserving gzip storage representation."""
from pathlib import Path
import gzip,json
def read_json(path):
 p=Path(path);return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())
