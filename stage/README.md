# The live cat: Rust, WebAssembly and WebGL 2

![The live cat on the web page](../pictures/live-cat.jpg)

One canvas draws her on the [web page](https://laris-co.github.io/wichianmat/): she stands, walks, runs, jumps, sits, lies and curls up, in four coats, and you can turn her. No library, no crates. The engine is 65 KB, the cat 2 MB until she stands.

## Try her

Take the finished files from the web page and open the example:

```bash
cd stage && mkdir -p turn
for f in stage.wasm turn/2.pack turn/2-sit.pack turn/2-lie.pack turn/2-sleep.pack turn/moves.pack; do curl -sS -o $f https://laris-co.github.io/wichianmat/$f; done
python3 -m http.server 8000 --bind 127.0.0.1        # then open http://127.0.0.1:8000/try.html
```

`try.html` is the smallest page with her: about 20 lines of script. Start your own page from it.

## Build her

```bash
./build.sh && ./poses.sh && ./py.sh cat_pack.py     # in the folder above: the cat and her poses -> viewer/
cd stage
rustup target add wasm32-unknown-unknown            # once
./build.sh                                          # the engine -> stage.wasm, a few seconds
npm install --ignore-scripts --prefix lib meshoptimizer
mkdir -p thin && node thin_fur.mjs lib thin ../viewer     # fewer triangles for the fur
../py.sh pack_live.py thin turn ../viewer                 # her files, folded -> turn/
```

With a second cat (`... thin turn ../viewer /folder/of/an/older/cat`) the picture is parted by a line: the older one stands left of it. That is how the web page shows version one beside version two.

## How it works

| File | What it does |
|---|---|
| `src/cat.rs` | camera, movement, her room and the shadows under her paws |
| `src/bones.vert` | where every corner of the skin is now. Runs once a picture and writes into a buffer (transform feedback). |
| `src/fur.vert`, `src/fur.frag` | the skin and 22 shells of fur around it, drawn from that buffer; eyes, ears, nose |
| `src/cells.rs`, `src/lib.rs`, `src/gl.rs` | the cells of the page with their lines; what the page can call; the list of WebGL calls |
| `stage.js` | the browser's side: gets WebGL 2, loads the files in a worker, knows where the cells are |
| `thin_fur.mjs` | picks a quarter of the triangles for the shells, so that all four poses keep their shape |
| `pack_live.py` | folds the files |

On a Mac mini M6 one picture in a window of 2540 x 1279 at double sharpness takes about 7 ms standing, 9.5 ms sitting. On a slower machine she loses shells, down to 8, until the movement is smooth again.
