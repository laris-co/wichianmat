#version 300 es
layout(location=0)in vec4 p;layout(location=3)in vec4 tn;layout(location=4)in vec4 pk;layout(location=1)in vec3 aP;layout(location=2)in vec3 aN;layout(location=5)in vec3 aT;layout(location=6)in vec3 aQ;layout(location=7)in vec2 aL;
uniform mat4 VP;uniform float layer,sink;uniform vec3 eye;out vec3 N,W,R,T,Q;out vec4 C,K;out float len,go;
void main(){R=p.xyz*90.-45.;C=tn;K=pk;N=aN;T=aT;Q=aQ;len=aL.x;go=aL.y;W=aP+aT*layer+aN*(.05*layer*min(1.,len*4.));W+=normalize(W-eye)*sink;gl_Position=VP*vec4(W,1);}
