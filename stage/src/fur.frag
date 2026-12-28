#version 300 es
precision highp float;
in vec3 N,W,R,T,Q;in vec4 C,K;in float len,go;uniform vec3 eye,c0,c1,c2,c3,c4,c5;uniform float layer,tuck,pat;out vec4 o;
float h3(vec3 p){p=fract(p*.3183099+.1);p*=17.;return fract(p.x*p.y*p.z*(p.x+p.y+p.z));}
float ns(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);return mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x),mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x),f.y),mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x),mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x),f.y),f.z);}
void main(){
 float sw=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));if(pat>.5?sw>=tuck:go>.999&&sw<tuck)discard;
 vec3 v=normalize(eye-W),n=normalize(N),key=normalize(vec3(0,0,.85)+v*.75+cross(vec3(0,0,1),v)*-.6),x;float al=1.;
 if(K.y*255.>1.5){
  vec2 e=(C.xy-.5)*2.;float r=length(e)/.86,a=atan(e.y,e.x);
  vec3 i=mix(vec3(.13,.25,.45),vec3(.34,.54,.78),smoothstep(.30,.66,r));i=mix(i,vec3(.07,.15,.32),smoothstep(.72,.92,r));i*=.80+.42*ns(vec3(a*7.,r*3.,1.));
  i=mix(i,vec3(.006,.01,.02),smoothstep(.84,.97,r));i*=mix(1.12,.55,smoothstep(-.4,.7,e.y));
  float s=pow(abs(e.x)/.26,2.)+pow(abs(e.y)/.36,2.);i*=smoothstep(.88,1.12,s);
  vec3 wx=dFdx(W),wy=dFdy(W);vec2 ex=dFdx(e),ey=dFdy(e);float dt=ex.x*ey.y-ex.y*ey.x;dt=abs(dt)<1e-9?1e-9:dt;
  vec3 cn=normalize(n+.85*(e.x*normalize((wx*ey.y-wy*ex.y)/dt+1e-6*n)+e.y*normalize((wy*ex.x-wx*ey.x)/dt+1e-6*n)));
  float hl=smoothstep(.975,.99,dot(cn,normalize(key+v)));x=i*(.60+.70*max(dot(n,key),0.))+hl*1.3+.10*pow(1.-max(dot(n,v),0.),3.);
  o=vec4(pow(x,vec3(1./2.2)),1);return;}
 float pt=C.x,on=step(.5,K.y*255.),ins=on*K.z,bk=C.y*2.-1.,b=pow(max(bk,0.),1.7)*.78;
 vec3 base=mix(mix(c0,c1,b*(layer+(1.-layer)*(.55+.40*b))),vec3(.93,.86,.76),max(-bk,0.)*.75);
 base=mix(base,min(base,c5),clamp((pt-.04)/.52,0.,1.));base=mix(base,mix(c2,c3,.15),clamp((pt-.42)/.54,0.,1.));
 vec3 ear=base;
 if(ins>0.){ // the hollow of an ear: dark, a little rose low in the middle; pale hairs sweep out from its inner edge
  float up=C.z,s=C.w*2.-1.,z=ns(R*7.),open=clamp((.97-abs(s))/.42,0.,1.)*clamp((.95-up)/.3,0.,1.),low=clamp(1.-up/.62,0.,1.),w=s*1.4+up*2.2,
   f=smoothstep(.25,-.6,s)*smoothstep(.72,.12,up),h=smoothstep(.38,.8,ns(vec3(up*170.+w*5.,s*2.6+up*3.,3.)))*(.55+.9*ns(vec3(up*34.-w*3.,s*3.,9.)));
  ear=mix(c2,c3,.10+.20*open*z);ear=mix(ear,max(vec3(.39,.21,.18),c3),open*low*(.06+.16*z));ear=mix(ear*mix(1.,.8,open),mix(c5,c0,.30),f*min(1.,.44+.5*h));}
 vec3 skin=mix(mix(base*.55,c4,max(C.z,C.w)*(1.-on)),ear,smoothstep(.12,.7,ins));
 if(layer>0.){
  if(len<.03||ins>.5)discard;
  vec3 q=Q;
  vec3 c=floor(q),f=fract(q)-.5;float rn=h3(c+3.7),top=.45+.55*rn;if(layer>top)discard;
  float w=.52*(1.-pow(layer/top,1.6)*.75),d=length(f+(vec3(h3(c),h3(c+9.),h3(c+5.))-.5)*.55),px=fwidth(q.x)+fwidth(q.y)+fwidth(q.z);
  al=mix(1.-smoothstep(w-.06-px*.3,w+.06+px*.3,d),1.-layer*.8,smoothstep(.7,2.2,px));if(al<.08)discard;
  x=mix(base*(.80+.34*rn)*mix(.55,1.08,layer),ear,ins*.6);
 }else x=len<.03?skin:mix(skin,base*.6,.8*(1.-ins));
 vec3 t=normalize(T+n*1e-3);
 float ln=max(dot(n,key),0.),tl=dot(t,key),kd=sqrt(max(0.,1.-tl*tl)),tv=dot(t,v),sp=pow(max(0.,kd*sqrt(max(0.,1.-tv*tv))-tl*tv),28.),rim=pow(1.-max(dot(n,v),0.),2.6),hem=.5+.5*n.z;
 float dif=len<.03?ln:mix(ln,kd*smoothstep(-.25,.6,dot(n,key)),.5);
 x*=mix(vec3(.40,.34,.36),vec3(.62,.60,.62),hem)+vec3(1.075,1.,.9)*dif;x+=mix(base,vec3(1),.35)*(sp*.10*layer+rim*.22*(.3+layer));
 if(len<.03&&ins<.5)x+=pow(max(dot(n,normalize(key+v)),0.),50.)*.25;
 o=vec4(pow(x,vec3(1./2.2)),al);}
