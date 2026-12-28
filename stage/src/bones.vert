#version 300 es
precision highp float;precision highp sampler2D;
layout(location=0)in vec4 p;layout(location=1)in vec4 n4;layout(location=2)in vec4 c4;layout(location=4)in vec4 pk;
layout(location=5)in uvec4 id;layout(location=6)in vec4 wt;layout(location=7)in vec4 p7;layout(location=8)in vec4 n8;layout(location=9)in vec4 c9;
uniform mat4 VP;uniform float line,shut,pvy,tip,tuck,pat;uniform vec4 life;uniform vec3 pm;uniform sampler2D M;
out vec3 oP,oN,oT,oQ;out vec2 oL;
const vec2 L=vec2(-45,45);
float h3(vec3 p){p=fract(p*.3183099+.1);p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
float ns(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);return mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x),mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x),f.y),mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x),mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x),f.y),f.z);}
void row(float x,out vec4 a,out float b){
 float f=clamp(x,0.,115.);int i=int(f),j=min(i+1,115);float t=f-float(i);
 a=mix(texelFetch(M,ivec2(i*2,0),0),texelFetch(M,ivec2(j*2,0),0),t);b=mix(texelFetch(M,ivec2(i*2+1,0),0).x,texelFetch(M,ivec2(j*2+1,0),0).x,t);}
mat2 turn(float a){float c=cos(a),s=sin(a);return mat2(c,s,-s,c);}
vec2 arc(float a,float l){return a<1e-3?vec2(0,l):l*vec2(1.-cos(a),sin(a))/a;}
void main(){
 vec3 n=n4.xyz,cb=c4.xyz,q=line>.5?p.xyz:mix(L.xxx,L.yyy,p.xyz),N;float len,go=0.;
 vec3 s=mat3(.36,.48,-.8,-.8,.6,0.,.48,.64,.6)*q*9.5;oQ=s+1.1*vec3(ns(s*.21),ns(s*.21+17.),ns(s*.21+41.));
 vec3 lid=shut*1.2*vec3(n4.w,c4.w,(pk.w*255.-128.)/127.);float kind=pk.y*255.;
 if(line<.5&&kind<.5)q+=lid;
 float hw=line>.5?1.:0.,br=0.;vec2 ed=vec2(0);
 if(line<.5){
  if(kind>.5&&kind<1.5){float sd=sign(q.x),e=max(0.,q.z-32.5);ed=vec2(sd,.5)*e*(sd>0.?life.z:life.w);q.xy+=ed;}
  if(kind<.5&&pk.x<.002){br=life.y*exp(-pow((q.y+2.)/8.,2.))*smoothstep(12.,17.,q.z);q.x*=1.+br;}
  float nk=pk.x>.002?0.:smoothstep(0.,1.,dot(vec2(q.y+13.,q.z-22.5),vec2(-.67,.74))/9.);
  for(int k=0;k<4;k++)hw+=wt[k]*(id[k]==1u?1.:id[k]==0u?nk:0.);}
 vec4 A=vec4(0);float X=0.;
 if(line>.5)row(1.,A,X);
 else for(int k=0;k<4;k++){
  if(wt[k]<.002)continue;
  float x=float(id[k]);if(id[k]==0u)x=pk.x>.002?84.+pk.x*31.:20.+clamp((q.y+34.)/74.,0.,1.)*63.;
  vec4 a;float b;row(x,a,b);A+=a*wt[k];X+=b*wt[k];}
 float h=length(A.xy);vec2 r=A.xy/h;vec3 c=cb*1.2;len=length(c);
 vec3 o=vec3(q.x+X,A.x*q.y-A.y*q.z+A.z,A.y*q.y+A.x*q.z+A.w),t=vec3(c.x,r.x*c.y-r.y*c.z,r.y*c.y+r.x*c.z);N=vec3(n.x,r.x*n.y-r.y*n.z,r.y*n.y+r.x*n.z);
 float ya=life.x*hw,yc=cos(ya),ys=sin(ya);mat2 Y=mat2(yc,ys,-ys,yc);
 o.xy=Y*(o.xy-vec2(0.,-14.))+vec2(0.,-14.);t.xy=Y*t.xy;N.xy=Y*N.xy;
 if(pm.x>0.){
  float l=pm.y<.9?max(0.,q.y+18.3):0.,far=.11*l,by=far*pm.x;mat2 back=turn(far),on=turn(-by);vec2 c0=vec2(0,-18.3),c1=vec2(-9,2.3); // asleep: what lies behind her neck goes round in a bend, not straight through itself
  vec3 g=line>.5?p7.xyz:mix(L.xxx,L.yyy,p7.xyz);
  if(line<.5){
   if(kind<.5)g+=vec3(lid.x,pm.y*lid.y-pm.z*lid.z,pm.z*lid.y+pm.y*lid.z);
   vec3 gt=c9.xyz*1.2,gn=n8.xyz;gt.xy=back*Y*gt.xy;gn.xy=back*Y*gn.xy;float late=smoothstep(.45,1.,pm.x);t=mix(t,gt,late);t.xy=on*t.xy;N=mix(N,gn,late);N.xy=on*N.xy;N=normalize(N+vec3(1e-4));}
  g+=vec3(ed.x,pm.y*ed.y,pm.z*ed.y);
  float sk=max(0.,tuck*5.-4.);bool fold=line<.5&&pat<.5&&p7.w>0.;
  if(fold)g-=normalize(n8.xyz+vec3(1e-4))*p7.w*sk;
  g.x*=1.+br;g.xy=Y*(g.xy-vec2(0.,pvy))+vec2(0.,pvy);if(line<.5)g.z+=tip*smoothstep(.72,1.,pk.x);
  o.xy-=c0+vec2(0,l);g.xy=back*(g.xy-c1-arc(far,l));o=mix(o,g,pm.x);o.xy=on*o.xy+mix(c0,c1,pm.x)+arc(by,l);len=mix(len,length(c9.xyz*1.2),pm.x);if(line<.5)t=normalize(t+N*1e-3)*len;
  if(fold){t*=1.-sk;len*=1.-sk;go=1.;}}
 oP=o;oN=N;oT=t;oL=vec2(len,go);gl_Position=VP*vec4(o,1);}
