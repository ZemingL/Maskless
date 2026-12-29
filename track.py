import cv2 as c
from numpy import*
def track(F,a):
 R=c.resize;z=480,270
 g=indices(z[::-1],'f')[::-1].transpose(1,2,0)
 m=r=eye(a.max()+1,dtype='f')[R(a,z,None,0,0,0)]
 s=lambda x:x.sum((0,1))
 n=lambda x:x/(x.sum(2)[:,:,None]+1e-12)
 b=lambda x,d:c.blur(x,(d,d))
 h=lambda k:(array([bincount(k.T.flat,v.flat,4096)for v in m.T],'f').T+.03)/(s(m)+100)**.8
 p=lambda x,k:(x/x.sum(1)[:,None])[k]+.01
 t=s(m)
 f=c.DISOpticalFlow_create(2)
 for i,x in enumerate(F):
  x=R(x,z,None,0,0,3)
  y=c.cvtColor(x,6)
  k=x//16@[1,16,256]
  d=b(x,5)
  j=d//32@[1,8,64]+512*minimum(b(c.absdiff(y,c.cvtColor(d,6)),5)//4,7).astype('i')
  if i:
   q=.8*c.remap(m,g+f.calc(y,o,None),None,1,None,1)+.2*m
   l=maximum(b(q,23),.19*b(r,39))
   u=maximum(b((l+q)*p(A+H,k)*sqrt(p(D+E,j)),3),0)**1.5
   u=n(u*clip((.85*s(m)+.15*t)/(s(n(u))+.1),.2,6))
   m=.85*n(u*(.4+b(u,5))**.5)+.15*q
   r=maximum(m,.82*r)
   H=.8*H+.2*h(k)
   E=.8*E+.2*h(j)
   yield R(m,a.shape[::-1]).argmax(2).astype('B')
  else:A=H=h(k);D=E=h(j)
  o=y
