import cv2 as c
import numpy as n
def track(frames,a,size=480,preset=2):
    h,w=a.shape
    z=size,round(h*size/w)
    g=n.indices(z[::-1],n.float32)[::-1].transpose(1,2,0)
    f=c.DISOpticalFlow_create(preset)
    m=n.eye(a.max()+1,dtype='f')[c.resize(a,z,interpolation=0)]
    old=None
    for x in frames:
        x=c.resize(x,z,interpolation=3)
        y=c.cvtColor(x,6)
        if old is not None:
            m=c.remap(m,g+f.calc(y,old,None),None,1)
            yield c.resize(m,(w,h)).argmax(2).astype('B')
        old=y
