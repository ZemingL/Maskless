from sample import *
from mask import track
import json
results={}
for q in clips:
 frames=[np.asarray(Image.open(it).convert('RGB').resize((214,120),Image.Resampling.BOX),np.float32) for it in sorted((data/q/'JPEGImages').glob('*.jpg'))]
 seg=[np.asarray(Image.open(it).resize((214,120),Image.Resampling.NEAREST)) for it in sorted((data/q/'Annotations').glob('*.png'))]
 results[q]={}
 for obj in np.unique(seg[0])[1:]:
  results[q][str(obj)]={}
  for edge in [False,True]:
   pred=np.array(list(track(frames,seg[0]==obj,edge)))
   truth=np.array(seg[1:])==obj
   valid=np.array(seg[1:])!=255
   scores=((pred&truth&valid).sum((1,2))/np.maximum(1,((pred|truth)&valid).sum((1,2))))[:-1]
   results[q][str(obj)][str(edge)]=scores.tolist()
   np.save(data/(q+str(obj)+str(edge)+'.npy'),pred)
   print(q,obj,edge,round(scores.mean(),3),scores[::12].round(2),flush=True)
json.dump(results,open('scores.json','w'))
