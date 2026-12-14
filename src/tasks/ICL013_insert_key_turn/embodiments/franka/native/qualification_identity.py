"""Bind one visual-only retry to unchanged qualified robot-control logic."""
import ast,hashlib
from pathlib import Path
def motion_sha(path):
 tree=ast.parse(Path(path).read_text());parts=[]
 # Python3.12 adds empty type_params fields absent from Python3.11 AST.
 for node in ast.walk(tree):
  if 'type_params' in node._fields:node._fields=tuple(k for k in node._fields if k!='type_params')
 for node in tree.body:
  if isinstance(node,ast.FunctionDef):parts.append(ast.dump(node,include_attributes=False))
  if isinstance(node,ast.ClassDef) and node.name=='KeyControl':
   parts.extend(ast.dump(method,include_attributes=False) for method in node.body if isinstance(method,ast.FunctionDef) and method.name not in ['begin_recording','finish_recording'])
 return hashlib.sha256('\n'.join(parts).encode()).hexdigest()
