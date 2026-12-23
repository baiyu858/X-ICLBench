"""Scene switches use the same atomic three-mount reservation as startup."""
from sample_admission import gate as shared_gate
def gate(renew=True):
 return shared_gate(renew=renew)
