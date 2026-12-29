import cv2 as c
from numpy import *
def track(F,a):
 z=480,270
 g=indices(z[::-1],'f')[::-1].transpose(1,2,0)
 m=r=eye(a.max()+1,dtype='f')[c.resize(a,z,None,0,0,0)]
 s=lambda x:x.sum((0,1))
 n=lambda x:x/(x.sum(2)[:,:,None]+1e-15)
 b=lambda x,d:c.blur(x,(d,d))
 h=lambda k:(array([bincount(k.ravel(),u.ravel(),4096)for u in moveaxis(m,2,0)],'f').T+.03)/(s(m)+100)**.8
 p=lambda x,k:(x/x.sum(1)[:,None])[k]+.01
 t=s(m)
 f=c.DISOpticalFlow_create(2)
 for i,x in enumerate(F):
  x=c.resize(x,z,None,0,0,3)
  y=c.cvtColor(x,6)
  k=x//16@[1,16,256]
  d=b(x,5)
  j=d//32@[1,8,64]+512*minimum(b(c.absdiff(y,c.cvtColor(d,6)),5)//4,7).astype(int)
  if i:
   q=.8*c.remap(m,g+f.calc(y,o,None),None,1,borderMode=1)+.2*m
   l=maximum(b(q,29),.25*b(r,29))
   u=maximum(b((2*l+q)*p(2*A+H,k)*sqrt(p(D,j)),3),0)**1.6
   u=n(u*clip((.85*s(m)+.15*t)/(s(n(u))+.1),.2,6))
   m=.8*u+.2*q
   r=maximum(m,.82*r)
   H=.9*H+.1*h(k)
   yield c.resize(m,a.shape[::-1]).argmax(2).astype('B')
  else:A=H=h(k);D=h(j)
  o=y
