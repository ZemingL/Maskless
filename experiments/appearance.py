import cv2 as c
from numpy import*
def track(F,a):
 R=c.resize;z=480,270
 m=r=eye(a.max()+1,dtype='f')[R(a,z,None,0,0,0)]
 s=lambda x:x.sum((0,1))
 n=lambda x:x/(x.sum(-1)[...,None]+1e-9)
 b=lambda x,d:c.blur(x,(d,d))
 h=lambda k:(float32([bincount(k.T.flat,v.flat,4096)for v in m.T]).T+.03)/(s(m)+100)**.8
 p=lambda x,k:n(x)[k]+.01
 t=s(m)
 for i,x in enumerate(F):
  x=R(x,z,None,0,0,3)
  y=c.cvtColor(x,6)
  k=x//16@[1,16,256]
  j=b(x,5)//32@[1,8,64]+512*int32(minimum(b(c.absdiff(y,b(y,5)),5)//4,7))
  if i:
   S=.85*s(m)+.15*t
   u=maximum(b((maximum(2*b(m,37),.5*b(r,59))+.4*m)*p(A+H,k)*sqrt(p(D+E,j)),3),0)**1.5
   u=n(u*clip(S/(s(n(u))+.1),.2,6))
   m=.93*n(u*(.4+b(u,5))**.5)+.07*m
   r=maximum(m,.82*r);H=.8*H+.2*h(k);E=.8*E+.2*h(j)
   yield R(m,a.shape[::-1]).argmax(2).astype('B')
  else:A=H=h(k);D=E=h(j)
