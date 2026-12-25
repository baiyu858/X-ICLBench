from pathlib import Path
import cv2
from PIL import Image,ImageDraw
B=Path('/autodl-fs/data/kangning/icl040_firstframe47_random28_safe_v2_20261116/review/clean_pilot_side_005')
times=[5.7,6.0,6.2,6.4,6.6,6.9]
sheet=Image.new('RGB',(640*3,500*4),'white');draw=ImageDraw.Draw(sheet)
for c,camera in enumerate(('cam_left_front','cam_right_front')):
 cap=cv2.VideoCapture(str(B/(camera+'.mp4')))
 for i,t in enumerate(times):
  cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,frame=cap.read()
  if not ok:continue
  im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).resize((640,480))
  x=(i%3)*640;y=(c*2+i//3)*500
  sheet.paste(im,(x,y+20));draw.text((x+5,y+2),camera+' '+str(t)+' s',fill='black')
 cap.release()
sheet.save(B/'release_contactsheet.jpg')
