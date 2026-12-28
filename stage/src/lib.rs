//! One canvas for everything on the page that moves under a hand. Text, pictures and films stay plain HTML.
//! The canvas is a little taller than the window and lies ON the page, so the browser scrolls it together with the text, at the speed of the screen,
//! without asking the engine. Only when the window comes near its edge the canvas is moved, and drawn again in the same frame.
//! One of the cells can come alive: then her two pictures are no files any more, the cat stands there herself (cat.rs).
mod cat;
mod cells;
mod gl;
use cat::Cat;
use cells::{Cell, Paint};

// what a frame did
const DREW: u32 = 1;
const MOVED: u32 = 2; // the canvas has a new place on the page
const LINES: u32 = 4; // a line has moved
const EMPTY: u32 = 8; // no cell anywhere near the window
const ACT: u32 = 16; // the cat has begun something else by herself
const ALIVE: u32 = 32; // from now on the cat stands in her cell
const CANNOT: u32 = 64; // this graphics card does not understand how to draw her

struct Stage {
    cells: Vec<Cell>,
    marks: Vec<f32>,
    paint: Paint,
    cat: Option<Cat>,
    left: f32,
    top: f32,
    h: f32,      // of the canvas, in points
    window: f32, // height of the window
    begin: f32,  // the first cell begins here
    end: f32,    // the last one ends here: the canvas never leaves this stretch
    step: f32,   // so many points are whole pixels of the screen
    dpr: f32,
    px: [f32; 2],
    last: f64,
    seen_at: f32, // where the page stood in the last frame
    rests: f32,   // so many seconds it has not been scrolled
    usual: f32, // seconds between two frames while the cat is not in sight: what this screen can do. Begins slow, learns fast that it is faster
    shown: bool,
    dirty: bool,
}
static mut STAGE: Option<Stage> = None;
#[allow(static_mut_refs)]
fn stage() -> &'static mut Stage {
    unsafe { STAGE.as_mut().unwrap() }
}

#[no_mangle]
pub extern "C" fn start(n: usize) {
    let s = Stage { cells: vec![Cell::new(); n], marks: vec![-1.; n], paint: Paint::new(), cat: None, left: 0., top: -1e9, h: 1., window: 1., begin: 0., end: 1., step: 1., dpr: 1., px: [1.; 2], last: 0., seen_at: 0., rests: 1., usual: 0.034, shown: false, dirty: true };
    unsafe { STAGE = Some(s) }
}
/// where a cell lies on the page, and which part of its picture stays when it is cropped
#[no_mangle]
pub extern "C" fn cell(i: usize, x: f32, y: f32, w: f32, h: f32, hold_x: f32, hold_y: f32, ink: u32) {
    let c = &mut stage().cells[i];
    c.r = [x, y, w, h];
    c.hold = [hold_x, hold_y];
    c.ink = ink != 0;
    stage().dirty = true;
}
/// the place where the line stands when nobody has touched it
#[no_mangle]
pub extern "C" fn rest(i: usize, v: f32) {
    let c = &mut stage().cells[i];
    c.rest = v;
    c.put(v, false);
    stage().dirty = true;
}
/// gives 1 when the cell has both its pictures
#[no_mangle]
pub extern "C" fn picture(i: usize, which: usize, tex: u32, w: f32, h: f32) -> u32 {
    let c = &mut stage().cells[i];
    c.tex[which] = tex;
    c.size = [w, h];
    stage().dirty = true;
    stage().cells[i].ready() as u32
}
#[no_mangle]
pub extern "C" fn mark(i: usize, v: f32, glide: u32) {
    stage().cells[i].put(v.max(0.).min(1.), glide != 0);
    stage().dirty = true;
}
#[no_mangle]
pub extern "C" fn hold(i: usize, on: u32) {
    stage().cells[i].held = on != 0;
}
/// the lines in sight swing out, one after the other. Gives the number of the first one + 1, 0 = none
#[no_mangle]
pub extern "C" fn hint(scroll: f32, gap: f32) -> u32 {
    let s = stage();
    let (a, b) = (scroll, scroll + s.window);
    let (mut n, mut first) = (0, 0);
    for (i, c) in s.cells.iter_mut().enumerate() {
        let seen = (b.min(c.r[1] + c.r[3]) - a.max(c.r[1])) / c.r[3].max(1.);
        if seen > 0.7 && c.ready() {
            c.hint(n as f32 * gap);
            n += 1;
            if first == 0 {
                first = i as u32 + 1;
            }
        }
    }
    first
}
#[no_mangle]
pub extern "C" fn calm() {
    stage().cells.iter_mut().for_each(|c| c.calm());
}
#[no_mangle]
pub extern "C" fn again() {
    stage().dirty = true;
}
/// the canvas: left edge and height in points, its size in pixels, pixels in one point, the height of the window, and the stretch of the page that holds the cells
#[no_mangle]
pub extern "C" fn view(left: f32, h: f32, px_w: f32, px_h: f32, dpr: f32, window: f32, begin: f32, end: f32, step: f32) {
    let s = stage();
    (s.left, s.h, s.px, s.dpr, s.window, s.begin, s.end, s.step) = (left, h, [px_w, px_h], dpr, window, begin, end, step);
    s.top = -1e9; // find the place anew
    s.dirty = true;
}
#[no_mangle]
pub extern "C" fn left() -> f32 {
    stage().left
}
#[no_mangle]
pub extern "C" fn top() -> f32 {
    stage().top
}
#[no_mangle]
pub extern "C" fn marks() -> *const f32 {
    stage().marks.as_ptr()
}
#[no_mangle]
pub extern "C" fn frame(now: f64, scroll: f32) -> u32 {
    let s = stage();
    let raw = ((now - s.last) / 1000.).max(0.) as f32;
    let dt = raw.min(0.05);
    s.last = now;
    let mut say = 0;
    for (c, m) in s.cells.iter_mut().zip(s.marks.iter_mut()) {
        s.dirty |= c.step(dt);
        if *m != c.mark {
            *m = c.mark;
            say |= LINES;
        }
    }
    s.rests = if scroll != s.seen_at { 0. } else { s.rests + raw };
    s.seen_at = scroll;
    let away = s.cat.as_ref().map_or(true, |k| { let r = s.cells[k.cell].r; r[1] >= scroll + s.window || r[1] + r[3] <= scroll });
    if away && raw > 0.004 && raw < 0.2 {
        s.usual += (raw - s.usual) * if raw < s.usual { 0.2 } else { 0.01 };
    }
    let spare = ((s.h - s.window) * 0.5).max(0.);
    if !s.cells.iter().any(|c| c.r[1] < scroll + s.window + spare && c.r[1] + c.r[3] > scroll - spare) {
        s.shown = false;
        return say | EMPTY;
    }
    if !s.shown {
        s.shown = true;
        s.dirty = true;
    }
    // near the edge? then the canvas comes along
    let last = (s.end - s.h).max(s.begin);
    let near = spare * 0.35;
    if s.top < -1. || (scroll < s.top + near && s.top > s.begin) || (scroll + s.window > s.top + s.h - near && s.top < last) {
        let t = (((scroll - spare) / s.step).round() * s.step).max(s.begin).min(last);
        if t != s.top {
            s.top = t;
            say |= MOVED;
            s.dirty = true;
        }
    }
    if let Some(cat) = s.cat.as_mut() {
        let c = &mut s.cells[cat.cell];
        let seen = c.r[1] < scroll + s.window && c.r[1] + c.r[3] > scroll;
        if seen && !cat.ready() && cat.failed {
            say |= CANNOT;
        }
        if seen && cat.ready() {
            // not more than 4 million dots: 4 of them are mixed for each one that is seen
            let (w, h) = (c.r[2] * s.dpr, c.r[3] * s.dpr);
            let k = (4e6 / (w * h)).sqrt().min(1.);
            let size = [(w * k).round() as i32, (h * k).round() as i32];
            let act = cat.act;
            if cat.step(dt, raw, s.usual, w / h, s.rests < 0.15) || cat.mark != c.mark || cat.size != size {
                cat.draw(c.mark, size[0], size[1]);
                s.dirty = true;
            }
            if cat.act != act {
                say |= ACT;
            }
            if !c.flip {
                say |= ALIVE;
            }
            (c.tex, c.size, c.flip) = ([cat.texture; 2], [w, h], true);
        }
    }
    if s.dirty {
        s.dirty = false;
        say |= DREW;
        unsafe {
            gl::viewport(0, 0, s.px[0] as i32, s.px[1] as i32);
            gl::disable(gl::SCISSOR_TEST);
            gl::clear_color(0., 0., 0., 0.);
            gl::clear(gl::COLOR);
        }
        s.paint.cells(s.cells.iter(), [s.left, s.top], s.px, s.dpr);
    }
    say
}

// ---- the live cat
/// the cell she will live in. Gives the place for the table of her movements (MOVES whole numbers of 2 bytes)
#[no_mangle]
pub extern "C" fn cat_wake(cell: usize, still: u32) -> *mut i16 {
    stage().cat.insert(Cat::new(cell, still != 0)).moves.as_mut_ptr()
}
fn cat() -> &'static mut Cat {
    stage().cat.as_mut().unwrap()
}
/// a version (0, 1) has arrived: what bones.vert reads and for how many corners, the buffer for its results, what fur.vert reads, the whiskers;
/// then how many numbers the index of the skin has, how many that of the shells, how many ends the whiskers have
#[no_mangle]
pub extern "C" fn cat_body(v: usize, skin: u32, n: i32, now: u32, coat: u32, shells: u32, hair: u32, all: i32, fur: i32, hairs: i32) {
    cat().body(v, skin, n, now, [coat, shells, hair], [all, fur, hairs]);
}
/// and how she sits (0), lies (1), sleeps (2)
#[no_mangle]
pub extern "C" fn cat_pose(v: usize, k: usize, skin: u32, hair: u32, fold: u32, now: u32, coat: u32, shells: u32, n: i32, all: i32, fur: i32) {
    cat().pose(v, k, skin, hair, [fold, now, coat, shells], [n, all, fur]);
}
/// 0 stand, 1 walk, 2 run, 3 jump, 4 sit, 5 lie, 6 sleep
#[no_mangle]
pub extern "C" fn cat_act(what: usize) {
    cat().act = what.min(6);
}
#[no_mangle]
pub extern "C" fn cat_does() -> usize {
    cat().act
}
/// 0 seal, 1 chocolate, 2 blue, 3 lilac
#[no_mangle]
pub extern "C" fn cat_coat(k: usize) {
    cat().dress(k.min(3));
}
#[no_mangle]
pub extern "C" fn cat_hold(on: u32) {
    cat().held = on != 0;
}
#[no_mangle]
pub extern "C" fn cat_turn(dx: f32, dy: f32) {
    cat().turn(dx, dy);
}
#[no_mangle]
pub extern "C" fn cat_zoom(k: f32) {
    cat().zoom(k);
}
/// the camera glides to this place: around her and up (radians), away (cm)
#[no_mangle]
pub extern "C" fn cat_look(around: f32, up: f32, away: f32) {
    cat().look(around, up, away);
}
#[no_mangle]
pub extern "C" fn cat_around() -> f32 {
    cat().around()
}
/// so many shells of fur are drawn; a slow machine gets fewer. 0 = she cannot be drawn here
#[no_mangle]
pub extern "C" fn cat_shells() -> i32 {
    if cat().failed {
        0
    } else {
        cat().shells
    }
}
