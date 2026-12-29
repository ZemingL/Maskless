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
  y=c.cvtColor(x,6);k=x//16@[1,16,256]
  j=b(x,5)//32@[1,8,64]+512*int32(minimum(b(c.absdiff(y,b(y,5)),5)//4,7))
  Y=R(y,(128,72),None,0,0,3)
  if i:
   S=.85*s(m)+.15*t;M=R(b(m,5),(128,72))
   W,V=[c.copyMakeBorder(X,6,6,6,6,1)for X in(O,M)]
   B=[];C=[]
   X=0,3,5,6,7,9,12
   for d in X:
    for e in X:
     Q=lambda v:v[d:d+72,e:e+128]
     B+=[float32(b(c.absdiff(Y,Q(W)),5))*1.1+((d-6)**2+(e-6)**2)/15]
     C+=[Q(V)]
   B=array(B);B=exp(B.min(0)-B);B/=B.sum(0)
   Z=B[...,None]*C;G=n(Z.sum((1,2))/(s(M)+5)**.8)
   L=R(einsum('ihw,ik->hwk',B,G),z)+.01
   m=.85*R(Z.sum(0),z)+.15*m
   u=maximum(b((maximum(b(m,23),.2*b(r,39))+m)*p(A+H,k)*sqrt(p(D+E,j))*L**.6,3),0)**1.5
   u=n(u*clip(S/(s(n(u))+.1),.2,6))
   m=.85*n(u*(.4+b(u,5))**.5)+.15*m
   r=maximum(m,.82*r);H=.8*H+.2*h(k);E=.8*E+.2*h(j)
   yield R(m,a.shape[::-1]).argmax(2).astype('B')
  else:A=H=h(k);D=E=h(j)
  O=Y
