import cv2 as c
from numpy import *
def track(F,a):
 w=512
 z=w,int(w*a.shape[0]/a.shape[1]+.5)
 g=indices(z[::-1],'f')[::-1].transpose(1,2,0)
 m=r=eye(a.max()+1,dtype='f')[c.resize(a,z,interpolation=0)]
 s=lambda x:x.sum((0,1))
 n=lambda x:x/(x.sum(2,keepdims=True)+1e-12)
 b=lambda x,d:c.blur(x,(d,d))
 h=lambda k:(array([bincount(k.ravel(),u.ravel(),4096) for u in moveaxis(m,2,0)],'f').T+.03)/(s(m)+100)**.8
 p=lambda x,k:(x/x.sum(1,keepdims=True))[k]+.01
 t=s(m)
 f=c.DISOpticalFlow_create(2)
 for i,x in enumerate(F):
  x=c.resize(x,z,interpolation=3)
  y=c.cvtColor(x,6)
  k=(x//16)@[1,16,256]
  d=c.GaussianBlur(x,(9,9),2)
  j=(d//32)@[1,8,64]+512*minimum(b(c.absdiff(y,c.GaussianBlur(y,(9,9),2)),5)//4,7).astype(int)
  if i:
   q=.82*c.remap(m,g+f.calc(y,o,None),None,1,borderMode=1)+.18*m
   l=maximum(b(q,31),.25*b(r,31))
   v=.66*l+.22*q+.12*b(q,5)+.001
   e=p(.45*A+.55*H,k)**.67*p(D+E,j)**.33+.01
   u=maximum(b(v*e**1.6*clip(l*1000,0,1),3),0)**1.6
   u=n(u*clip((.85*s(m)+.15*t)/(s(n(u))+.1),.2,6)**.85)
   m=.8*n(u*(.3+b(u,5))**.65)+.2*q
   r=maximum(m,.82*r)
   H=.82*H+.18*h(k)
   E=.85*E+.15*h(j)
   yield c.resize(m,a.shape[::-1]).argmax(2).astype('B')
  else:A=H=h(k);D=E=h(j)
  o=y
