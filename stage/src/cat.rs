//! cat.rs: the live cat. One skin drawn 23 times: the body itself, then 22 shells around it, each a cut through the fur a little further out.
//! Version one and version two live in the same room, do the same thing at the same moment and share one camera. Left of the line one of them is drawn, right of it the other.
//!
//! Where every corner of the skin is now is worked out once (bones.vert, its results go into a buffer); the 23 drawings read it from there (fur.vert, fur.frag).
//! What a corner carries (bones.vert): 0 place standing · 1 normal, eyelid x · 2 the way the hair lies, eyelid y · 3 colours: point, light or dark, bare skin (nose, rims of the eyes; on an ear: how far up, how far across) ·
//! 4 along the tail, kind (0 skin, 1 ear, 2 eye), inside of an ear, eyelid z · 5 + 6 the four parts it moves with, and how much · 7 8 9 place, normal and hair while resting
use crate::gl::{self, Program};
use std::f32::consts::PI;

const ROWS: usize = 116; // the parts that move: 20 bones, 64 steps along the back, 32 along the tail
const FRAMES: [usize; 3] = [26, 26, 52]; // of walking, running, jumping: 30 in a second
pub const MOVES: usize = (26 + 26 + 52) * ROWS * 5;
const SHELLS: i32 = 22;
const FOV: f32 = 0.235; // half of it, up and down

pub const STAND: usize = 0;
pub const RUN: usize = 2;
pub const JUMP: usize = 3;
const FIRST_REST: usize = 4; // 4 sits, 5 lies, 6 sleeps
const SLEEP: usize = 2; // the third of them

/// where the head is while she rests, and how it is turned
/// the head turns around a place so far behind it
const NECK: [f32; 3] = [3.5, 5., 5.];
const HEAD: [[f32; 5]; 3] = [[0., -9.613, 29.058, 0.999, 0.035], [0., -17.262, 13.195, 0.999, 0.035], [-5.363, 3.759, 5.789, 0.73, -0.147]];
/// balls that hold all of her, with hair and whiskers and all her small movements: how she stands, sits, lies, sleeps. Middle and radius
const BALLS: [&[[f32; 4]]; 4] = [
    &[[0.3, -13.6, 28.2, 12.5], [-0.9, -8.3, 9.8, 11.7], [-0.1, 5.1, 21.6, 12.6], [0., 14.8, 11., 12.6], [0.8, 22.8, 32.2, 13.2]],
    &[[0.1, -7.4, 29.9, 11.4], [-0.9, -0.3, 15.9, 11.5], [2.5, 2., 3.3, 11.4], [2.5, 9.6, 7.9, 11.5]],
    &[[0., -16.1, 16.3, 11.5], [0.2, -16., 6.6, 11.5], [0.4, -0.9, 4.9, 12.5], [3.2, 7.2, 3.6, 12.]],
    &[[8., -2.3, 1.2, 10.1], [-5.6, -2.1, 3.9, 10.3], [7.4, 8.6, 4.7, 9.6], [-3.3, 10.1, 6.6, 10.2]],
];
/// the shadow under her: middle, half its width and length, how dark. Standing, then sitting, lying, asleep
const SHADE: [[f32; 5]; 4] = [[0., 1.5, 8.5, 21., 0.46], [0.5, -0.5, 8.5, 12., 0.66], [0.5, -4., 9.5, 19., 0.7], [0., 1.5, 12., 12.5, 0.74]];
/// the paws: which part carries them, where they stand; then where they lie in the three poses
const PAWS: [(usize, [f32; 2], [[f32; 2]; 3]); 4] = [
    (15, [-2.3, -10.5], [[-1.8, -4.3], [-2.7, -19.5], [-4.4, 1.4]]),
    (6, [2.3, -9.5], [[1.8, -5.7], [2.3, -20.1], [-5.1, -2.7]]),
    (19, [-2.8, 16.1], [[-4.5, 0.4], [-4.9, 4.5], [-1.6, -1.5]]),
    (10, [2.8, 13.4], [[4.5, 0.4], [5., 4.5], [-1.2, -4.9]]),
];
/// seal, chocolate, blue, lilac: the light coat, its shade, the points, their light, bare skin, the way between coat and points
const COATS: [[u32; 6]; 4] = [
    [0xecd7c2, 0x2d2119, 0x171211, 0x41332c, 0x2b2320, 0x6f5948],
    [0xf6ecdc, 0xcdb59c, 0x432d22, 0x6e5446, 0x6a4a43, 0x9d806c],
    [0xeeeff0, 0xb9c0c7, 0x434c57, 0x74808c, 0x454d57, 0x89949f],
    [0xf8f2ed, 0xdccbc6, 0x9a8584, 0xc0aca9, 0xb98f8c, 0xcbb6b2],
];

// the whiskers: the only thing that is drawn from bones.vert directly
const HAIR_FS: &str = "#version 300 es
precision mediump float;out vec4 o;void main(){o=vec4(.96,.94,.92,.75);}";
const ROOM_VS: &str = "#version 300 es
out vec2 q;void main(){q=vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.;gl_Position=vec4(q,0,1);}";
// a dark room without corners: the floor is light around her and goes over into the wall
const ROOM_FS: &str = "#version 300 es
precision highp float;in vec2 q;out vec4 o;uniform vec3 E,X,Y,Z,paw[4];uniform vec4 lie;uniform float deep;
void main(){vec3 d=normalize(Z+q.x*X+q.y*Y),x=mix(vec3(.118,.174,.184),vec3(.141,.206,.215),exp(-dot(q,q)*.7));
if(d.z<0.){vec2 p=E.xy-d.xy*E.z/d.z,s=(p-lie.xy)/lie.zw;float r=length(p-vec2(0,2)),k=1.-deep*exp(-dot(s,s)*1.7);
for(int i=0;i<4;i++){vec2 e=(p-paw[i].xy)/(2.3+.5*paw[i].z);k*=1.-.55*exp(-dot(e,e))/(1.+.45*paw[i].z*paw[i].z);}
x=mix(x,vec3(.415,.490,.496),1.-smoothstep(28.,175.,r))*k;}
o=vec4(x+(fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))-.5)/255.,1);}";

#[derive(Clone, Copy, Default)]
struct Shape {
    skin: u32, // what bones.vert reads
    hair: u32, // the whiskers
    fold: Fold,
}
/// the skin where a resting cat touches herself: closed anew
#[derive(Clone, Copy, Default)]
struct Fold {
    skin: u32,
    n: i32,
    now: u32,
    coat: u32,
    all: i32,
    shells: u32,
    fur: i32,
}
#[derive(Clone, Copy, Default)]
struct Body {
    stand: Shape,
    rest: [Shape; 3],
    n: i32,    // corners
    now: u32,  // the buffer with what was worked out for them
    coat: u32, // what fur.vert reads: that buffer, and the colours
    all: i32,
    shells: u32, // the same with a quarter of the triangles: enough for fur (thin_fur.mjs)
    fur: i32,
    hairs: i32,
}
struct View {
    eye: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    ahead: [f32; 3],
    m: [f32; 16],
}
struct Names {
    // bones.vert
    vp: u32,
    line: u32,
    shut: u32,
    pvy: u32,
    tip: u32,
    tuck: u32,
    pat: u32,
    life: u32,
    pm: u32,
    table: u32,
    // fur
    f_vp: u32,
    layer: u32,
    sink: u32,
    f_tuck: u32,
    f_pat: u32,
    eye: u32,
    c: [u32; 6],
}
/// how she holds herself in this picture
struct Now {
    pose: f32,
    head: [f32; 5],
    pivot: f32,
    closing: f32, // 0..1: the folds take over from the skin that would touch itself
}

pub struct Cat {
    pub cell: usize,
    pub mark: f32, // where the line stood when she was drawn last
    pub texture: u32,
    bones: Program,
    fur: Program,
    names: Option<Names>,
    pub failed: bool,
    room: Program,
    room_at: [u32; 6],
    paw_at: [u32; 4],
    table: u32,
    target: u32,
    pub size: [i32; 2],
    pub moves: Vec<i16>,
    body: [Body; 2],
    coat: usize,
    still: bool, // no life of her own: the visitor asked for less movement
    // the camera: around her, up, away. `to` = where it glides
    at: [f32; 3],
    to: [f32; 3],
    glides: bool,
    push: [f32; 2],
    spin: [f32; 2],
    pub held: bool,
    fit: f32, // how much further away it has to be in a narrow picture
    // what she does
    pub act: usize,
    mix: [f32; 4],
    pace: f32,
    leap: f32,
    rise: f32,
    rest: Option<usize>,
    lay: f32,
    // her small life
    seed: u32,
    clock: f32,
    alive: f32,
    yaw: f32,
    looks: bool,
    look_for: f32,
    shut: f32,
    blink: f32,
    blink_in: f32,
    ears: [f32; 2],
    flick: f32,
    flick_in: f32,
    ear: usize,
    half: bool,
    wait: f32, // so long until her breathing is drawn again
    fresh: bool,
    pub shells: i32,
    slow: f32,  // how long a frame takes while she moves, smoothed
    good: f32,  // so many seconds without trouble
    trust: f32, // so many are needed before more shells are tried again
    tried: bool, // more shells were given back since the last time some were taken
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn unit(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt();
    a.map(|x| x / l)
}
fn within(v: f32, a: f32, b: f32) -> f32 {
    v.max(a).min(b)
}
fn ease(v: f32) -> f32 {
    let v = (v / 0.82).min(1.);
    v * v * (3. - 2. * v)
}
fn light(h: u32, k: u32) -> f32 {
    (((h >> k & 255) as f32 / 255. + 0.055) / 1.055).powf(2.4)
}

/// the way to sleep: what lies behind her neck goes round in a bend. The same as in bones.vert, here for the shadows of the paws
fn bend(p: [f32; 2], q: [f32; 2], l: f32, y: f32) -> [f32; 2] {
    let s = (y + 18.3).max(0.);
    let arc = |a: f32| if a < 1e-3 { [0., s] } else { [s * (1. - a.cos()) / a, s * a.sin() / a] };
    let turn = |a: f32, x: f32, y: f32| [a.cos() * x - a.sin() * y, a.sin() * x + a.cos() * y];
    let (e, w) = (arc(0.11 * s), arc(0.11 * s * l));
    let g = turn(0.11 * s, q[0] + 9. - e[0], q[1] - 2.3 - e[1]);
    let m = turn(-0.11 * s * l, p[0] * (1. - l) + g[0] * l, (p[1] + 18.3 - s) * (1. - l) + g[1] * l);
    [m[0] - 9. * l + w[0], m[1] - 18.3 * (1. - l) + 2.3 * l + w[1]]
}

impl Cat {
    pub fn new(cell: usize, still: bool) -> Self {
        let room = Program::new(ROOM_VS, ROOM_FS);
        let room_at = ["E", "X", "Y", "Z", "lie", "deep"].map(|n| room.at(n));
        let paw_at = ["paw[0]", "paw[1]", "paw[2]", "paw[3]"].map(|n| room.at(n));
        let (table, target) = unsafe { (gl::new_texture(), gl::new_target()) };
        Cat {
            cell, still, room, room_at, paw_at, table, target,
            mark: -1., texture: unsafe { gl::target_texture(target) }, bones: Program::later(include_str!("bones.vert"), HAIR_FS, "oP,oN,oT,oQ,oL"), fur: Program::later(include_str!("fur.vert"), include_str!("fur.frag"), ""), names: None, failed: false,
            size: [0; 2], moves: vec![0; MOVES], body: [Body::default(); 2], coat: 0,
            at: START, to: START, glides: false, push: [0.; 2], spin: [0.; 2], held: false, fit: 1.,
            act: STAND, mix: [1., 0., 0., 0.], pace: 0., leap: 0., rise: 0., rest: None, lay: 0.,
            seed: 0x2545f491, clock: 0., alive: 0., yaw: 0., looks: true, look_for: 6., shut: 0., blink: -1., blink_in: 2.5, ears: [0.; 2], flick: -1., flick_in: 4., ear: 0,
            half: false, wait: 0., fresh: true, shells: SHELLS, slow: 0., good: 0., trust: 8., tried: false,
        }
    }
    /// version two is there and the graphics card has understood how to draw fur
    pub fn ready(&mut self) -> bool {
        if self.names.is_none() && !self.failed {
            match (self.bones.ready(), self.fur.ready()) {
                (1, 1) => {
                    let (p, f) = (&self.bones, &self.fur);
                    self.names = Some(Names {
                        vp: p.at("VP"), line: p.at("line"), shut: p.at("shut"), pvy: p.at("pvy"), tip: p.at("tip"), tuck: p.at("tuck"), pat: p.at("pat"), life: p.at("life"), pm: p.at("pm"), table: p.at("M"),
                        f_vp: f.at("VP"), layer: f.at("layer"), sink: f.at("sink"), f_tuck: f.at("tuck"), f_pat: f.at("pat"), eye: f.at("eye"), c: ["c0", "c1", "c2", "c3", "c4", "c5"].map(|n| f.at(n)),
                    })
                }
                (2, _) | (_, 2) => self.failed = true,
                _ => {}
            }
        }
        self.names.is_some() && self.body[1].all > 0
    }
    pub fn body(&mut self, v: usize, skin: u32, n: i32, now: u32, [coat, shells, hair]: [u32; 3], [all, fur, hairs]: [i32; 3]) {
        self.body[v] = Body { stand: Shape { skin, hair, fold: Fold::default() }, rest: [Shape::default(); 3], n, now, coat, all, shells, fur, hairs };
        self.fresh = true;
    }
    pub fn pose(&mut self, v: usize, k: usize, skin: u32, hair: u32, [f, now, coat, shells]: [u32; 4], [n, all, fur]: [i32; 3]) {
        self.body[v].rest[k] = Shape { skin, hair, fold: Fold { skin: f, n, now, coat, all, shells, fur } };
        self.fresh = true;
    }
    /// what is drawn of a version now; nothing if this version has not arrived in that pose yet
    fn shape(&self, v: usize) -> Option<(&Body, Shape)> {
        let b = &self.body[v];
        let s = match self.rest {
            Some(k) => b.rest[k],
            None => b.stand,
        };
        (s.skin != 0).then_some((b, s))
    }
    fn chance(&mut self) -> f32 {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 17;
        self.seed ^= self.seed << 5;
        (self.seed >> 8) as f32 / 16777216.
    }

    // ---- the camera
    pub fn turn(&mut self, dx: f32, dy: f32) {
        self.glides = false;
        let (a, e) = (-dx * 0.008, dy * 0.006);
        self.at[0] += a;
        self.at[1] = within(self.at[1] + e, -0.12, 1.4);
        self.push[0] += a;
        self.push[1] += e;
        self.fresh = true;
    }
    pub fn zoom(&mut self, k: f32) {
        if !self.glides {
            self.to = self.at;
        }
        self.to[2] = within(self.to[2] * k, 30., 200.);
        self.glides = true;
    }
    pub fn look(&mut self, around: f32, up: f32, away: f32) {
        let keep = |v: f32, now: f32| if v.is_nan() { now } else { v };
        let around = keep(around, self.at[0]);
        let turns = ((self.at[0] - around) / (2. * PI)).round();
        self.to = [around + turns * 2. * PI, keep(up, self.at[1]), keep(away, self.at[2])];
        self.spin = [0.; 2];
        self.glides = true;
    }
    pub fn around(&self) -> f32 {
        self.at[0]
    }
    pub fn dress(&mut self, k: usize) {
        self.coat = k;
        self.fresh = true;
    }
    fn camera(&self, aspect: f32) -> View {
        // from close by the camera looks at her face, from afar at the whole cat; when she jumps it steps back as well
        let away = self.at[2] + (START[2] - self.at[2]).max(0.) * self.rise;
        let near = within((110. - away) / 65., 0., 1.);
        let mut head = [11. * self.yaw.sin(), -14. - 11. * self.yaw.cos(), 28.];
        if let Some(k) = self.rest {
            for (h, to) in head.iter_mut().zip([HEAD[k][0] + NECK[k] * self.yaw.sin(), HEAD[k][1], HEAD[k][2]]) {
                *h += (to - *h) * self.lay;
            }
        }
        // lying down she is small: the camera comes a little closer, and lower
        let mut whole = [0., 2.5, 20.5 + 11.5 * self.rise];
        let mut close = 1.;
        if let Some(k) = self.rest {
            let l = self.lay * self.lay * (3. - 2. * self.lay);
            let (to, by) = [([0., 0.5, 18.5], 0.1), ([0., -2., 12.5], 0.2), ([0.5, 2., 8.5], 0.32)][k];
            for i in 0..3 {
                whole[i] += (to[i] - whole[i]) * l;
            }
            close -= by * l * (1. - near);
        }
        let mut at = [0.; 3];
        for i in 0..3 {
            at[i] = whole[i] * (1. - near) + head[i] * near;
        }
        let d = away * (1. + 0.24 * self.rise) * self.fit * close;
        let ((sa, ca), (se, ce)) = (self.at[0].sin_cos(), self.at[1].sin_cos());
        let eye = [at[0] + d * ce * sa, at[1] - d * ce * ca, (at[2] + d * se).max(1.)];
        let f = unit([at[0] - eye[0], at[1] - eye[1], at[2] - eye[2]]);
        let r = unit([f[1], -f[0], 0.]);
        let u = cross(r, f);
        let t = 1. / FOV.tan();
        let (n, z) = ((d * 0.15).max(2.), d * 3. + 150.);
        // projection times view, written out
        let (sx, sy, a, b) = (t / aspect, t, (z + n) / (n - z), 2. * z * n / (n - z));
        let (re, ue, fe) = (dot(r, eye), dot(u, eye), dot(f, eye));
        let mut m = [0.; 16];
        for i in 0..3 {
            m[i * 4] = sx * r[i];
            m[i * 4 + 1] = sy * u[i];
            m[i * 4 + 2] = -a * f[i];
            m[i * 4 + 3] = f[i];
        }
        m[12] = -sx * re;
        m[13] = -sy * ue;
        m[14] = a * fe + b;
        m[15] = -fe;
        View { eye, right: r.map(|x| x / sx), up: u.map(|x| x / sy), ahead: f, m }
    }
    /// from where to where she reaches across the picture (0..1), a little generous
    fn reach(&self, v: &View) -> (f32, f32) {
        let mut r = (1f32, 0f32);
        let on = |p: [f32; 3]| (v.m[0] * p[0] + v.m[4] * p[1] + v.m[8] * p[2] + v.m[12], v.m[3] * p[0] + v.m[7] * p[1] + v.m[11] * p[2] + v.m[15]);
        let quiet = match self.rest {
            None if self.mix[0] == 1. && self.rise == 0. => Some(0),
            Some(k) if self.lay == 1. => Some(k + 1),
            _ => None,
        };
        if let Some(way) = quiet {
            let side = (v.m[0] * v.m[0] + v.m[4] * v.m[4] + v.m[8] * v.m[8]).sqrt();
            for &[x, y, z, b] in BALLS[way] {
                let (x, w) = on([x, y, z]);
                if w < b + 1. {
                    return (0., 1.);
                }
                let (x, n) = (x / side, w * w - b * b);
                let q = b * (x * x + n).sqrt();
                r = (r.0.min(side * (x * w - q) / n * 0.5 + 0.5), r.1.max(side * (x * w + q) / n * 0.5 + 0.5));
            }
            return (r.0.max(0.), r.1.min(1.));
        }
        // while she moves: one box
        let side = if self.rest == Some(SLEEP) && self.lay < 1. { 34. } else { 13. }; // curling up, her tail swings round on this side
        for i in 0..8 {
            let p = [if i & 1 == 0 { -13. } else { side }, if i & 2 == 0 { -38. } else { 44. }, if i & 4 == 0 { -1. } else { 64. }];
            let (x, w) = on(p);
            if w < 1. {
                return (0., 1.);
            }
            let s = x / w * 0.5 + 0.5;
            r = (r.0.min(s), r.1.max(s));
        }
        (r.0.max(0.), r.1.min(1.))
    }

    // ---- time
    /// one step of `dt` seconds; `raw` = how long the last frame really took, `usual` = how long one takes when she is not in sight. True = she has to be drawn again
    pub fn step(&mut self, dt: f32, raw: f32, usual: f32, aspect: f32, rolls: bool) -> bool {
        let mut busy = false; // moves by herself or by the hand: she is drawn in every frame
        let rest = if self.act >= FIRST_REST { Some(self.act - FIRST_REST) } else { None };
        let there = rest.map_or(false, |k| self.body[1].rest[k].skin != 0) && self.mix[0] > 0.98;
        if there && self.rest.is_none() {
            self.rest = rest;
            self.lay = 0.;
            busy = true;
        }
        let down = there && self.rest == rest;
        let free = self.lay < 0.02;
        if self.rest.is_some() {
            let old = self.lay;
            self.lay = if self.still {
                if down { 1. } else { 0. }
            } else if down {
                (self.lay + dt * 1.15).min(1.)
            } else {
                (self.lay - dt * 1.6).max(0.)
            };
            busy |= self.lay != old;
            if !down && self.lay <= 0. {
                self.rest = None;
                busy = true;
            }
        }
        let gait = if rest.is_some() || (!free && self.rest.is_some()) { STAND } else { self.act };
        for k in 0..4 {
            let (to, m) = (if k == gait { 1. } else { 0. }, self.mix[k]);
            if m != to {
                self.mix[k] = if self.still || (to - m).abs() < 0.01 { to } else { m + (to - m) * (dt * 7.).min(1.) };
                busy = true;
            }
        }
        // while the page scrolls, a cat that only stands holds her breath: the canvas moves with the page by itself, and the card is free for the scroll
        if !self.still && !(rolls && self.blink < 0. && self.flick < 0.) {
            let up = (self.rest.is_none() && rest.is_none()) || (self.lay > 0.98 && down && self.rest != Some(SLEEP));
            self.blink_in -= dt;
            if self.blink_in < 0. && self.blink < 0. {
                self.blink = 0.;
                self.blink_in = 2.5 + self.chance() * 4.5;
            }
            if self.blink >= 0. {
                self.blink += dt;
                let u = self.blink / 0.26;
                self.shut = if u >= 1. { 0. } else if u < 0.35 { u / 0.35 } else if u < 0.5 { 1. } else { (1. - u) / 0.5 };
                if u >= 1. {
                    self.blink = -1.;
                }
                self.fresh = true;
            }
            self.alive += (1. - self.alive) * (dt * 5.).min(1.);
            self.clock += dt;
            self.look_for -= dt;
            if self.look_for < 0. {
                self.looks = !self.looks;
                self.look_for = if self.looks { 6. + self.chance() * 7. } else { 2. + self.chance() * 3. };
            }
            // she looks at whoever looks at her
            let a = self.at[0].sin().atan2(self.at[0].cos());
            let mut to = if up && self.looks && a.abs() < 1.9 { within(a, -0.56, 0.56) } else { 0. };
            if self.act == RUN || self.act == JUMP {
                to *= 0.3;
            }
            let old = self.yaw;
            self.yaw += (to - self.yaw) * (dt * if up { 2.6 } else { 9. }).min(1.);
            if self.yaw.abs() < 1e-3 && to == 0. {
                self.yaw = 0.;
            }
            self.fresh |= (self.yaw - old).abs() > dt * 0.035; // slower than that: the pictures of her breathing are enough
            self.flick_in -= dt;
            if self.flick_in < 0. && self.flick < 0. {
                self.flick = 0.;
                self.ear = if self.chance() < 0.5 { 0 } else { 1 };
                self.flick_in = 4. + self.chance() * 7.;
            }
            if self.flick >= 0. {
                self.flick += dt;
                let u = self.flick / 0.34;
                self.ears[self.ear] = if u >= 1. { 0. } else { 0.42 * (PI * u).sin() * (1. - 0.5 * u) };
                if u >= 1. {
                    self.flick = -1.;
                }
                self.fresh = true;
            }
            // breathing, and the tail: 30 pictures a second, whatever the screen can do. On a slow machine every second frame stays free for the page
            self.wait -= dt;
            self.half = (!self.half || usual > 0.025) && self.wait < dt * 0.5;
            if self.half {
                self.wait = (self.wait + 1. / 30.).max(0.);
            }
            self.fresh |= self.half;
        }
        let (to, old) = (if self.act == JUMP && self.leap < 40. { 1. } else { 0. }, self.rise);
        self.rise += (to - self.rise) * (dt * if to > 0. { 5. } else { 2.5 }).min(1.);
        if (to - self.rise).abs() < 0.004 {
            self.rise = to;
        }
        busy |= self.rise != old;
        if self.act == JUMP {
            if self.mix[3] > 0.98 {
                self.leap += dt * 30.;
                if self.leap >= 52. {
                    self.leap = 0.;
                    self.mix = [1., 0., 0., 0.];
                    self.act = STAND;
                }
                busy = true;
            }
        } else if self.mix[3] == 0. {
            self.leap = 0.;
        }
        if self.mix[0] < 1. {
            self.pace = (self.pace + dt * 30.) % 26.;
            busy = true;
        }
        busy |= self.camera_step(dt, aspect);
        // too slow for this machine? Then fewer shells: the fur gets a little coarser, the movement stays smooth.
        // Every frame counts in which she is in sight, also when she only stands there: the page may be scrolling. One long frame alone does not
        if raw < 0.4 {
            self.slow += (raw.min(0.06) - self.slow) * 0.08;
            if self.slow > (usual * 1.45).max(0.021) {
                self.good = 0.;
                if self.shells > 8 {
                    self.shells -= 2;
                    self.slow = usual;
                    if self.tried {
                        self.trust = (self.trust * 2.).min(600.);
                        self.tried = false;
                    }
                }
            } else if self.shells < SHELLS {
                self.good += raw;
                if self.good > self.trust {
                    self.good = 0.;
                    self.shells += 2;
                    self.tried = true;
                }
            }
        }
        let draw = busy || self.fresh;
        self.fresh = false;
        draw
    }
    fn camera_step(&mut self, dt: f32, aspect: f32) -> bool {
        let mut busy = false;
        if self.held {
            for i in 0..2 {
                self.spin[i] += (self.push[i] / dt.max(0.004) - self.spin[i]) * 0.35;
                busy |= self.push[i] != 0.;
                self.push[i] = 0.;
            }
        } else if self.spin != [0.; 2] {
            // let go while turning: she turns on for a moment
            if self.still || self.glides {
                self.spin = [0.; 2];
            }
            self.at[0] += self.spin[0] * dt;
            self.at[1] = within(self.at[1] + self.spin[1] * dt, -0.12, 1.4);
            let k = (-dt * 4.5).exp();
            self.spin = self.spin.map(|s| if (s * k).abs() < 0.02 { 0. } else { s * k });
            busy = true;
        }
        if self.glides {
            let k = if self.still { 1. } else { 1. - (-dt * 7.).exp() };
            let mut far = 0f32;
            for (i, unit) in [0.002, 0.002, 0.1].into_iter().enumerate() {
                self.at[i] += (self.to[i] - self.at[i]) * k;
                far = far.max((self.to[i] - self.at[i]).abs() / unit);
            }
            if far < 1. {
                self.at = self.to;
                self.glides = false;
            }
            busy = true;
        }
        let fit = (1.3 / aspect).max(1.); // room beside the line for her nose
        if self.fit != fit {
            self.fit += (fit - self.fit) * (dt * 5.).min(1.);
            if self.still || (self.fit - fit).abs() < 0.002 {
                self.fit = fit;
            }
            busy = true;
        }
        busy
    }
    /// the table of all moving parts at this moment: each one turned, and moved by x y z
    fn limbs(&self) -> [f32; ROWS * 8] {
        let mut d = [0f32; ROWS * 8];
        for r in d.chunks_exact_mut(8) {
            r[0] = self.mix[0];
        }
        let mut first = 0;
        for (k, n) in FRAMES.into_iter().enumerate() {
            let w = self.mix[k + 1];
            if w > 1e-3 {
                let p = if k == 2 { self.leap } else { self.pace };
                let (i, t) = (p as usize % n, p.fract());
                let row = |f: usize| self.moves[(first + f) * ROWS * 5..].chunks_exact(5);
                for ((r, a), b) in d.chunks_exact_mut(8).zip(row(i)).zip(row((i + 1) % n)) {
                    for c in 0..5 {
                        let unit = if c < 2 { 1. / 16384. } else { 1. / 512. };
                        r[c] += w * unit * (a[c] as f32 * (1. - t) + b[c] as f32 * t);
                    }
                }
            }
            first += n;
        }
        if self.alive > 0. && self.mix[0] > 0. {
            for (i, r) in d.chunks_exact_mut(8).skip(84).enumerate() {
                let u = i as f32 / 31.;
                r[4] += self.alive * self.mix[0] * 2.4 * u.powf(1.7) * (self.clock * 1.15 - 1.9 * u).sin();
            }
        }
        gl::floats(self.table, ROWS as i32 * 2, 1, &d);
        d
    }
    /// where the paws are now, and how high
    fn paws(&self, d: &[f32; ROWS * 8]) -> [[f32; 3]; 4] {
        PAWS.map(|(part, at, lying)| {
            let (r, z) = (&d[part * 8..][..5], 0.55);
            let p = [at[0] + r[4], r[0] * at[1] - r[1] * z + r[2], (r[1] * at[1] + r[0] * z + r[3] - z).max(0.)];
            match self.rest {
                Some(SLEEP) => {
                    let l = ease(self.lay);
                    let b = bend([p[0], p[1]], lying[SLEEP], l, at[1]);
                    [b[0], b[1], p[2] * (1. - l)]
                }
                Some(k) => {
                    let l = ease(self.lay);
                    [p[0] + (lying[k][0] - p[0]) * l, p[1] + (lying[k][1] - p[1]) * l, p[2] * (1. - l)]
                }
                None => p,
            }
        })
    }

    // ---- the picture
    pub fn draw(&mut self, mark: f32, w: i32, h: i32) {
        if self.names.is_none() {
            return;
        }
        if self.size != [w, h] {
            unsafe { gl::size_target(self.target, w, h, 4) }
            self.size = [w, h];
        }
        self.mark = mark;
        let v = self.camera(w as f32 / h as f32);
        let table = self.limbs();
        let line = (mark * w as f32).round() as i32;
        let (from, to) = self.reach(&v);
        // who is in the picture? As long as version one is on its way, version two stands on both sides
        let left = (from * (w as f32) < line as f32).then_some(if self.shape(0).is_some() { 0 } else { 1 });
        let right = (to * (w as f32) > line as f32).then_some(1);
        let now = self.now();
        unsafe {
            // first the bodies, all of them, then the picture: a graphics card of a phone or a Mac does not like to change between the two
            gl::vao(0);
            for i in 0..2 {
                if left == Some(i) || right == Some(i) {
                    self.work_out(i, &now);
                }
            }
            gl::into_target(self.target);
            gl::viewport(0, 0, w, h);
            gl::disable(gl::SCISSOR_TEST);
            gl::disable(gl::BLEND);
            gl::disable(gl::DEPTH_TEST);
            gl::depth_mask(1);
            gl::clear(gl::COLOR | gl::DEPTH);
            gl::use_program(*self.room);
            gl::vao(0);
            for (u, x) in self.room_at.into_iter().zip([v.eye, v.right, v.up, v.ahead]) {
                gl::u3f(u, x[0], x[1], x[2]);
            }
            // the shadows: one under each paw, one under all of her. The higher she jumps, the wider and paler they get
            let paws = self.paws(&table);
            for (u, p) in self.paw_at.into_iter().zip(paws) {
                gl::u3f(u, p[0], p[1], p[2]);
            }
            let mut s = SHADE[0];
            if let Some(k) = self.rest {
                for i in 0..5 {
                    s[i] += (SHADE[k + 1][i] - s[i]) * self.lay;
                }
            }
            let high = paws.iter().fold(99f32, |a, p| a.min(p[2]));
            let wide = 1. + high * 0.02;
            gl::u4f(self.room_at[4], s[0], s[1], s[2] * wide, s[3] * wide);
            gl::u1f(self.room_at[5], s[4] / (1. + high * 0.07));
            gl::draw(gl::TRIANGLE_STRIP, 0, 4);
            gl::enable(gl::DEPTH_TEST);
            gl::enable(gl::SCISSOR_TEST);
            if let Some(i) = left {
                gl::scissor(0, 0, line, h);
                self.one(i, &v, &now);
            }
            if let Some(i) = right {
                gl::scissor(line, 0, w - line, h);
                self.one(i, &v, &now);
            }
            gl::disable(gl::SCISSOR_TEST);
            gl::disable(gl::DEPTH_TEST);
            gl::finish_target(self.target);
        }
    }
    fn now(&self) -> Now {
        match self.rest {
            Some(k) => Now { pose: ease(self.lay), head: HEAD[k], pivot: HEAD[k][1] + NECK[k], closing: ((self.lay - 0.72) / 0.28).max(0.) },
            None => Now { pose: 0., head: [0., 0., 0., 1., 0.], pivot: 0., closing: 0. },
        }
    }
    /// where every corner of the skin is now
    unsafe fn work_out(&self, version: usize, now: &Now) {
        let (Some((b, s)), Some(n)) = (self.shape(version), self.names.as_ref()) else { return };
        gl::use_program(*self.bones);
        gl::u1i(n.table, 0);
        gl::texture(0, self.table);
        let asleep = self.rest == Some(SLEEP);
        gl::u1f(n.shut, self.shut * if asleep { 1. - self.lay } else { 1. });
        let q = (self.clock * 0.9).sin().max(0.);
        gl::u1f(n.tip, if self.rest.is_some() && !asleep { self.alive * 1.5 * q * q * (0.75 + 0.25 * (self.clock * 5.).sin()) } else { 0. });
        gl::u1f(n.pvy, now.pivot);
        gl::u4f(n.life, self.yaw, 0.022 * (self.clock * 2.1).sin() * self.alive, self.ears[0], self.ears[1]);
        gl::u1f(n.line, 0.);
        gl::u1f(n.tuck, if s.fold.all > 0 { now.closing } else { 0. });
        gl::u1f(n.pat, 0.);
        gl::u3f(n.pm, now.pose, now.head[3], now.head[4]);
        gl::vao(s.skin);
        gl::points_into(b.now, b.n);
        if now.closing > 0. && s.fold.all > 0 {
            gl::u1f(n.pat, 1.);
            gl::u3f(n.pm, 1., now.head[3], now.head[4]);
            gl::vao(s.fold.skin);
            gl::points_into(s.fold.now, s.fold.n);
        }
    }
    unsafe fn one(&self, version: usize, v: &View, now: &Now) {
        let (Some((b, s)), Some(n)) = (self.shape(version), self.names.as_ref()) else { return };
        gl::disable(gl::BLEND);
        gl::use_program(*self.fur);
        gl::mat4(n.f_vp, &v.m);
        gl::u3f(n.eye, v.eye[0], v.eye[1], v.eye[2]);
        for (u, c) in n.c.into_iter().zip(COATS[self.coat]) {
            gl::u3f(u, light(c, 16), light(c, 8), light(c, 0));
        }
        let folds = now.closing > 0. && s.fold.all > 0;
        gl::u1f(n.f_tuck, if folds { now.closing } else { 0. });
        // the skin, then shell after shell; the same for the folds
        let all = |skin: u32, n_skin: i32, shells: u32, n_shells: i32| {
            gl::u1f(n.layer, 0.);
            gl::u1f(n.sink, 2.4 * now.pose * (1. - now.pose)); // between two poses the coarser fur does not lie quite on the skin: the skin steps back, up to 6 mm
            gl::vao(skin);
            gl::draw_indexed(gl::TRIANGLES, n_skin, 0);
            gl::u1f(n.sink, 0.);
            gl::enable(gl::COVERAGE);
            gl::enable(gl::CULL_FACE); // fur on her far side is never seen
            gl::vao(shells);
            for i in 1..=self.shells {
                gl::u1f(n.layer, i as f32 / self.shells as f32);
                gl::draw_indexed(gl::TRIANGLES, n_shells, 0);
            }
            gl::disable(gl::CULL_FACE);
            gl::disable(gl::COVERAGE);
        };
        gl::u1f(n.f_pat, 0.);
        all(b.coat, b.all, b.shells, b.fur);
        if folds {
            gl::u1f(n.f_pat, 1.);
            all(s.fold.coat, s.fold.all, s.fold.shells, s.fold.fur);
        }
        // the whiskers
        gl::use_program(*self.bones);
        gl::mat4(n.vp, &v.m);
        gl::u1f(n.line, 1.);
        gl::u1f(n.pat, 0.);
        gl::u3f(n.pm, now.pose, now.head[3], now.head[4]);
        gl::vao(s.hair);
        gl::enable(gl::BLEND);
        gl::blend(gl::SRC_ALPHA, gl::ONE_MINUS_SRC_ALPHA, gl::ONE, gl::ONE_MINUS_SRC_ALPHA);
        gl::draw(gl::LINES, 0, b.hairs);
        gl::disable(gl::BLEND);
    }
}
/// the first look at her: the same as in the still picture of the page
const START: [f32; 3] = [0.95, 0.12, 122.];
