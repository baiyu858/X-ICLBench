"""Reuse approved read-only SFTP protocol through the established verified NAS tunnel."""
import sys,subprocess
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_sim_readonly import ReadOnlySFTP,u32
class NASRead(ReadOnlySFTP):
 def __enter__(self):
  cmd=['ssh','-F','/dev/null','-T','-p','2222','-i','/root/.ssh/id_ed25519_196_transfer','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-o','HostKeyAlias=zyserver-nas','-s','ouziyi@127.0.0.1','sftp']
  self.process=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE);self.sequence=0
  try:
   self.send(1,u32(3));kind,packet=self.receive();assert kind==2 and packet.number()==3
   self.canonical_root=self.realpath(self.root);return self
  except BaseException:
   self.__exit__(None,None,None);raise
