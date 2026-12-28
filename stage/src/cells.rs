//! cells.rs: the cells of the page. A cell is one rectangle with two pictures, version one left of a line and version two right of it.
//! The lines are what moves here: under a finger they are exactly where the finger is, by themselves they swing out one after the other and come back.
use crate::gl::{self, Program};
use std::f32::consts::PI;

const VS: &str = "#version 300 es
uniform vec4 R;uniform vec2 S;out vec2 q;
void main(){vec2 c=vec2(gl_VertexID&1,gl_VertexID>>1);q=c*R.zw;vec2 p=(R.xy+q)/S*2.-1.;gl_Position=vec4(p.x,-p.y,0,1);}";

// everything in pixels of the canvas. U = one point of the page
const FS: &str = "#version 300 es
precision highp float;in vec2 q;out vec4 o;
uniform sampler2D A,B;uniform vec4 R,C;uniform float m,U,grip,round;uniform vec3 light,dark;
float box(vec2 p,vec2 h,float r){vec2 d=abs(p)-h+r;return length(max(d,0.))+min(max(d.x,d.y),0.)-r;}
float seg(vec2 p,vec2 a,vec2 b){vec2 d=b-a;return length(p-a-d*clamp(dot(p-a,d)/dot(d,d),0.,1.));}
void main(){
 vec2 uv=q/R.zw*C.xy+C.zw;vec3 x=mix(texture(B,uv,-.5).rgb,texture(A,uv,-.5).rgb,clamp(m-q.x+.5,0.,1.));
 float w=abs(q.x-m)/U;                                                                  // the line, 2 points wide, with a thin dark edge
 x=mix(x,dark,clamp((2.-w)*U+.5,0.,1.)*.32);x=mix(x,light,clamp((1.-w)*U+.5,0.,1.));
 vec2 k=(q-vec2(clamp(m,26.*U,R.z-26.*U)-(m<-U?1e5:0.),R.w-84.*U))/U;float r=22.+2.*grip,d=length(k);  // the handle: a disc with two arrow heads. No line in the cell (rest < 0), no handle
 x=mix(x,dark,.34*(1.-smoothstep(r-2.,r+7.,length(k-vec2(0,1.5)))));x=mix(x,light,clamp((r-d)*U+.5,0.,1.));
 x=mix(x,dark,clamp((1.05-seg(abs(k),vec2(10.5+grip,0),vec2(5.5+grip,5.)))*U+.5,0.,1.));
 float e=clamp(.5-box(q-R.zw*.5,R.zw*.5,round*U),0.,1.);o=vec4(x*e,e);}";

#[derive(Clone, Copy)]
pub struct Cell {
    pub r: [f32; 4],    // left, top, width, height in points of the page
    pub tex: [u32; 2],  // version one, version two. Not both there yet = not drawn: the plain pictures of the page show
    pub size: [f32; 2], // of the picture
    pub hold: [f32; 2], // which part stays when the picture is cropped (0..1)
    pub mark: f32,
    pub rest: f32,
    from: f32,
    to: f32,
    t: f32,     // of a glide, 1 = there
    swing: f32, // seconds into the hint, < 0 = waits, MIN = none
    grip: f32,
    pub held: bool,
    pub ink: bool,  // dark line on a light picture
    pub flip: bool, // drawn by the engine itself: the first row is the bottom one
}
impl Cell {
    pub const fn new() -> Self {
        Cell { r: [0.; 4], tex: [0; 2], size: [1.; 2], hold: [0.5; 2], mark: 0.1, rest: 0.1, from: 0.1, to: 0.1, t: 1., swing: f32::MIN, grip: 0., held: false, ink: false, flip: false }
    }
    pub fn ready(&self) -> bool {
        self.tex[0] != 0 && self.tex[1] != 0
    }
    /// under a finger: at once. From the keyboard, or a click far away: a short glide
    pub fn put(&mut self, v: f32, glide: bool) {
        self.swing = f32::MIN;
        self.from = self.mark;
        self.to = v;
        self.t = if glide { 0. } else { 1. };
        if !glide {
            self.mark = v;
        }
    }
    /// after `wait` seconds the line swings out and comes back
    pub fn hint(&mut self, wait: f32) {
        if !self.held && self.t >= 1. && self.swing == f32::MIN {
            self.from = self.mark;
            self.swing = -wait;
        }
    }
    pub fn calm(&mut self) {
        if self.swing != f32::MIN {
            let back = self.from;
            self.put(back, true);
        }
    }
    /// one step in time; true = it has to be drawn again
    pub fn step(&mut self, dt: f32) -> bool {
        let old = (self.mark, self.grip);
        if self.t < 1. {
            self.t = (self.t + dt / 0.28).min(1.);
            let e = 1. - (1. - self.t).powi(3);
            self.mark = self.from + (self.to - self.from) * e;
        }
        if self.swing != f32::MIN {
            self.swing += dt;
            let x = (self.swing / 2.4).max(0.).min(1.);
            self.mark = self.from + 0.36 * (PI * x).sin().powi(2);
            if x >= 1. {
                self.mark = self.from;
                self.swing = f32::MIN;
            }
        }
        let g = if self.held { 1. } else { 0. };
        self.grip += (g - self.grip) * (dt * 14.).min(1.);
        if (g - self.grip).abs() < 0.01 {
            self.grip = g;
        }
        old != (self.mark, self.grip)
    }
}

pub struct Paint {
    p: Program,
    u: [u32; 11],
}
impl Paint {
    pub fn new() -> Self {
        let p = Program::new(VS, FS);
        let u = ["R", "S", "A", "B", "C", "m", "U", "grip", "round", "light", "dark"].map(|n| p.at(n));
        Paint { p, u }
    }
    /// origin: where the canvas begins on the page; size: of the canvas in pixels; dpr: pixels in one point
    pub fn cells<'a>(&self, list: impl Iterator<Item = &'a Cell>, origin: [f32; 2], size: [f32; 2], dpr: f32) {
        let u = &self.u;
        unsafe {
            gl::use_program(*self.p);
            gl::vao(0);
            gl::disable(gl::DEPTH_TEST);
            gl::enable(gl::BLEND);
            gl::blend(gl::ONE, gl::ONE_MINUS_SRC_ALPHA, gl::ONE, gl::ONE_MINUS_SRC_ALPHA);
            gl::u2f(u[1], size[0], size[1]);
            gl::u1i(u[2], 0);
            gl::u1i(u[3], 1);
            gl::u1f(u[6], dpr);
            gl::u1f(u[8], 12.);
            for c in list {
                let (x, y, w, h) = ((c.r[0] - origin[0]) * dpr, (c.r[1] - origin[1]) * dpr, c.r[2] * dpr, c.r[3] * dpr);
                if y > size[1] || y + h < 0. || w < 1. || !c.ready() {
                    continue;
                }
                gl::u4f(u[0], x, y, w, h);
                // the picture covers the cell, what does not fit is cut off
                let (pa, ca) = (c.size[0] / c.size[1], w / h);
                let (sx, sy) = if pa > ca { (ca / pa, 1.) } else { (1., pa / ca) };
                let (ox, oy) = ((1. - sx) * c.hold[0], (1. - sy) * c.hold[1]);
                if c.flip {
                    gl::u4f(u[4], sx, -sy, ox, 1. - oy);
                } else {
                    gl::u4f(u[4], sx, sy, ox, oy);
                }
                gl::u1f(u[5], c.mark * w);
                gl::u1f(u[7], c.grip);
                let (light, dark) = ([0.937, 0.906, 0.855], [0.063, 0.102, 0.114]);
                let (l, d) = if c.ink { (dark, light) } else { (light, dark) };
                gl::u3f(u[9], l[0], l[1], l[2]);
                gl::u3f(u[10], d[0], d[1], d[2]);
                gl::texture(0, c.tex[0]);
                gl::texture(1, c.tex[1]);
                gl::draw(gl::TRIANGLE_STRIP, 0, 4);
            }
        }
    }
}
