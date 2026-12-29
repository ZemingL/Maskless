from numpy import*
from scipy.ndimage import uniform_filter as f
from PIL import Image as I
def track(F,a):
 z=480,270;w=160,90
 R=lambda x,d,k=2:asarray(I.fromarray(x).resize(d,k))
 U=lambda x,d:array([R(v,d)for v in x])
 m=r=float32(R(a,z,0)==arange(a.max()+1)[:,None,None])
 s=lambda x:x.sum((1,2),keepdims=True)
 n=lambda x:x/(x.sum(0)+1e-10)
 b=lambda x,d:f(x,d,axes=(-2,-1))
 h=lambda k:(float32([bincount(k.flat,(v*v).flat,4096)for v in m])+.03)/(s(m*m)[:,0]+100)**.8
 p=lambda x,k:n(x)[:,k]+.01
 t=s(m)
 for i,x in enumerate(F):
  X=float32(I.fromarray(x[:,:,::-1]).convert("L"))
  x=R(x,z)
  y=float32(I.fromarray(x[:,:,::-1]).convert('L'))
  k=x//16@[1,16,256]
  j=moveaxis(int32(b(float32(moveaxis(x,2,0)),5)),0,2)//32@[1,8,64]+512*int32(minimum(b(abs(y-b(y,5)),5)//4,7))
  Y=R(y,w)
  if i:
   S=.85*s(m)+.15*t;M=U(m,w)
   V=pad(M,((0,0),(8,8),(8,8)),'edge')
   B=[];C=[];D=0,4,5,6,7,8,9,10,11,12,16
   for d in D:
    for e in D:
     B+=[b(abs(Y-O[d:d+90,e:e+160]),5)*.8+((d-8)**2+(e-8)**2)/28]
     C+=[V[:,d:d+90,e:e+160]]
   B=array(B);B=n(exp(B.min(0)-B));B=n(B*(b(B,7)+.005)**.6)
   C=moveaxis(array(C),0,1);Z=C*B
   G=n(Z.sum((2,3))/(s(M)[:,0]+5)**.8)
   L=U(einsum('dhw,kd->khw',B,G),z)+.01
   K=Z.sum((2,3))
   m=.7*U(Z.sum(1),z)+.2*U(einsum('kdhw,kd->khw',C,n(K.T).T),z)+.1*m
   u=maximum(b((maximum(1.25*b(m,23),.2*b(r,39))+m)*p(A+H,k)*sqrt(p(T+E,j))*L**.75,3),0)**1.5
   u=n(u*clip(S/(s(n(u))+.1),.2,6))
   m=.85*n(u*(.4+b(u,5))**.5)+.15*m
   q=b(y,11);m=n(clip(m+(y-q)*(b(y*m,11)-q*b(m,11))/(b(y*y,11)-q*q+36),0,1))
   r=maximum(m,.82*r);H=.8*H+.2*h(k);E=.8*E+.2*h(j)
   Q=float32(U(m,a.shape[::-1]).argmax(0)==arange(len(m))[:,None,None])
   g=lambda x:b(x,len(a)//64*2+1)
   P=g(X)
   yield (Q+5*(X-P)*(g(X*Q)-P*g(Q))/(g(X*X)-P*P+36)).argmax(0).astype('B')
  else:A=H=h(k);T=E=h(j)
  O=pad(Y,8,'edge')
