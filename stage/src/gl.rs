//! gl.rs: the few WebGL 2 calls the engine uses. The browser's side of each one stands in stage.js; objects travel as small numbers, 0 = none.
#![allow(dead_code)]
use std::ops::Deref;

#[link(wasm_import_module = "gl")]
extern "C" {
    fn program(vs: *const u8, vl: usize, fs: *const u8, fl: usize) -> u32;
    fn uniform(p: u32, name: *const u8, l: usize) -> u32;
    /// the same as `program`, but the page goes on while the graphics card reads it. program_ready: 0 = still reading, 1 = there, 2 = it cannot
    /// `keep` = the values that points_into writes down, with commas between them
    fn begin_program(vs: *const u8, vl: usize, fs: *const u8, fl: usize, keep: *const u8, kl: usize) -> u32;
    fn program_ready(p: u32) -> u32;
    fn say(p: *const u8, l: usize);
    pub fn use_program(p: u32);
    pub fn u1i(u: u32, a: i32);
    pub fn u1f(u: u32, a: f32);
    pub fn u2f(u: u32, a: f32, b: f32);
    pub fn u3f(u: u32, a: f32, b: f32, c: f32);
    pub fn u4f(u: u32, a: f32, b: f32, c: f32, d: f32);
    fn u_mat4(u: u32, p: *const f32);
    pub fn enable(c: u32);
    pub fn disable(c: u32);
    pub fn depth_mask(on: u32);
    pub fn color_mask(on: u32);
    pub fn blend(src: u32, dst: u32, src_a: u32, dst_a: u32);
    pub fn viewport(x: i32, y: i32, w: i32, h: i32);
    pub fn scissor(x: i32, y: i32, w: i32, h: i32);
    pub fn clear_color(r: f32, g: f32, b: f32, a: f32);
    pub fn clear(mask: u32);
    pub fn texture(unit: u32, t: u32);
    pub fn new_texture() -> u32;
    fn float_texture(t: u32, w: i32, h: i32, p: *const f32, n: usize);
    pub fn vao(v: u32);
    pub fn draw(mode: u32, first: i32, n: i32);
    pub fn draw_indexed(mode: u32, n: i32, byte: i32);
    /// nothing is drawn: what the program works out for the first n corners goes into this buffer
    pub fn points_into(buffer: u32, n: i32);
    /// a place to draw into: a texture of w x h with `samples` per pixel and depth. Gives the number of the target; `target_texture` is what comes out
    pub fn new_target() -> u32;
    pub fn size_target(t: u32, w: i32, h: i32, samples: i32);
    pub fn target_texture(t: u32) -> u32;
    pub fn into_target(t: u32);
    /// the samples become the texture; after that drawing goes to the page's canvas again
    pub fn finish_target(t: u32);
}

pub const TRIANGLES: u32 = 4;
pub const TRIANGLE_STRIP: u32 = 5;
pub const LINES: u32 = 1;
pub const DEPTH_TEST: u32 = 0x0B71;
pub const SCISSOR_TEST: u32 = 0x0C11;
pub const BLEND: u32 = 0x0BE2;
pub const CULL_FACE: u32 = 0x0B44;
pub const COVERAGE: u32 = 0x809E; // SAMPLE_ALPHA_TO_COVERAGE
pub const COLOR: u32 = 0x4000;
pub const DEPTH: u32 = 0x100;
pub const ONE: u32 = 1;
pub const ZERO: u32 = 0;
pub const SRC_ALPHA: u32 = 0x302;
pub const ONE_MINUS_SRC_ALPHA: u32 = 0x303;

pub struct Program(pub u32);
impl Program {
    pub fn new(vs: &str, fs: &str) -> Self {
        Program(unsafe { program(vs.as_ptr(), vs.len(), fs.as_ptr(), fs.len()) })
    }
    pub fn later(vs: &str, fs: &str, keep: &str) -> Self {
        Program(unsafe { begin_program(vs.as_ptr(), vs.len(), fs.as_ptr(), fs.len(), keep.as_ptr(), keep.len()) })
    }
    pub fn ready(&self) -> u32 {
        unsafe { program_ready(self.0) }
    }
    pub fn at(&self, name: &str) -> u32 {
        unsafe { uniform(self.0, name.as_ptr(), name.len()) }
    }
}
impl Deref for Program {
    type Target = u32;
    fn deref(&self) -> &u32 {
        &self.0
    }
}
pub fn mat4(u: u32, m: &[f32; 16]) {
    unsafe { u_mat4(u, m.as_ptr()) }
}
pub fn floats(t: u32, w: i32, h: i32, d: &[f32]) {
    unsafe { float_texture(t, w, h, d.as_ptr(), d.len()) }
}
pub fn log(s: &str) {
    unsafe { say(s.as_ptr(), s.len()) }
}
