# A grown Siamese cat, made of Python

![Seal point Siamese cat in front of a dark wall](pictures/hero-wide.jpg)

One seal point Siamese (วิเชียรมาศ), built from numbers: measured joints, clay made of equations, 304 bones, 44 muscles and tendons, 3.9 million hairs.
Blender only draws it. There is no hand sculpting, no scan, no photo texture. Every shape, colour and movement is a line in a script that you can read and change.

**ภาษาไทยสั้น ๆ:** แมววิเชียรมาศโตเต็มวัยหนึ่งตัว สร้างด้วยโค้ด Python ล้วน ๆ มีกระดูก กล้ามเนื้อ ขนทีละเส้น ท่านั่ง หมอบ หลับ เดิน วิ่ง กระโดด
หมุนดูได้ในเบราว์เซอร์ และมีตัวเบาไฟล์เดียวสำหรับใส่ในเกม ปั้นโดย AI ร่วมกับคน ไม่ได้คัดลอกภาพถ่ายของใคร

## Look at her

The pages load their files over the web, so start a small server in this folder first:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

| Open | What it is |
|---|---|
| `http://127.0.0.1:8000/viewer/cat.html` | The cat with fur. Turn her, let her sit, lie, sleep, walk, run and jump, change her colour, or draw a line over her to see muscles and bones. |
| `http://127.0.0.1:8000/viewer/skeleton.html` | Her skeleton. Touch a bone to read its name. |
| `http://127.0.0.1:8000/game/` | The light cat for games. |

![Standing, walking, running, jumping, sitting, lying and sleeping: the light cat](pictures/game-cat.jpg)

## Take the light cat into a game

`game/siamese.glb` is one plain glTF 2.0 file without extensions. It opens in three.js and in Blender 4.5; other engines have not been tried.

| | |
|---|---|
| Size | 2.8 MB, 32,297 triangles, 17,414 points |
| Skeleton | 40 joints, at most 4 to a point, no scale anywhere |
| Units | metres, Y up, she looks along +Z, 30 cm at the shoulder, paws on 0 |
| Clips | `idle` `walk` `run` `jump` `sit` `lie` `sleep`, all on the spot and seamless |
| One cycle | `walk` covers 0.378 m, `run` 0.945 m. Move her by that much or her paws slide. |
| Fur | `_FUR` holds four numbers for every point: xyz from the skin to the tips of the hairs, w how much sky the skin sees. `game/index.html` shows how to draw fur from it. Without it she is a smooth painted cat. |

```js
const gltf = await new GLTFLoader().loadAsync('siamese.glb')
scene.add(gltf.scene)
const mixer = new THREE.AnimationMixer(gltf.scene)
mixer.clipAction(gltf.animations.find(c => c.name === 'walk')).play()
// every frame: mixer.update(dt); metres per cycle: gltf.asset.extras.metres_per_cycle
```

## Build her yourself

You need Blender 4.5, [uv](https://docs.astral.sh/uv/) and about 3 GB of disk. uv fetches the Python libraries on the first run.
The times are from a Mac mini M6 with 32 GB, from an empty start on 28 December 2026. That day the light cat came out the same as `game/siamese.glb` here, byte for byte;
of the files in `viewer/` only the sitting and the sleeping cat differ, in folds of the skin: they were made before the last change of `weights.py`.

```bash
./py.sh first.py          # start here: a small clay cat in 45 lines                        5 s
./blender.sh --factory-startup --python first_view.py -- first.png 200000  # and her picture  12 s
./build.sh                # skin, coat and scene -> siamese.blend (607 MB)                  3 min
./poses.sh                # which bone moves which skin, then sitting, lying, asleep        6 min
./pack.sh                 # the files of the two viewer pages                               1 min
game/build.sh             # the light cat                                                   1 min
./blender.sh siamese.blend --python render.py -- my- 64 50 coat:side      # a picture of her
```

If Blender lives somewhere else: `export BLENDER=/path/to/blender`.
The picture scripts ask for a Mac's graphics processor. On another machine change `METAL` in them to `OPTIX`, `CUDA` or `HIP`.
`blender-one.sh` does the same as `blender.sh`, but lets only one Blender run at a time. It looks for Blender in `BLENDER_BIN`, so set that one too.

Change something and look: `palette.py` holds the four colours, `coat.py` the hair, `headform.py` the face, `layout.py` the joints.
The bones are a finished file (`adult-bones.npz`) and do not follow a change in `layout.py`; skin, muscles, hair and movements do.
After a change of the skin run everything again. After a change of colour or hair `./build.sh coat` is enough for pictures of the standing cat;
for the resting poses, the pages and the light cat run `./poses.sh`, `./pack.sh` and `game/build.sh` too. The page keeps its own copy of the four colours in `viewer/cat.html` (`KIND`).

## What lies where

| Files | What they do |
|---|---|
| `layout.py` | joints and bone lengths of a grown Siamese |
| `sdf.py` | the clay: balls, chains and soft joins on a grid |
| `grow.py`, `skull.py`, `adult-bones.npz` | the bones. `grow.py` starts from a file that is not included, so it is there for reading; the bones themselves are. |
| `body.py`, `headform.py`, `eyeplace.py`, `muscles.py` | the skin around them, the head, the eyes, the muscles |
| `coat.py`, `comb.py`, `palette.py`, `scene.py` | hair by hair, colours, and everything together in Blender |
| `weights.py`, `pose.py`, `gait.py`, `run.py`, `jump.py` | which bone moves which skin; resting poses; walk, gallop, jump |
| `studio.py`, `render.py`, `hero.py`, `sharp.py`, `grade.py` | light, camera, pictures |
| `breed.py`, `breeds_render.py` | the old Thai type and the modern show type from the same cat |
| `measure_*.py`, `see.py`, `frames_check.py`, `tries/` | rulers: how she compares with real cats, and what each trick does |
| `viewer/`, `cat_pack.py`, `skel.py`, `*_pack.py` | the cat in the browser, without a library |
| `game/` | the light cat, her viewer, and how she is made |

## What is not right yet

- Her eyes stand a little too close together and slant too little (10.5 degrees; real Siamese 19 to 36). The head is a little short from the side.
- The pads beside her nose are a little too round, and from the side the pupil cuts the blue of the eye in two, so she looks cross.
- In light that grazes the fur a thin line shows on the side of the neck: the seam between the head and the body.
- With closed eyes there is a small flat patch under the inner corner.
- Asleep, breastbone and ribs come through the skin by 5.6 square centimetres in all.
- She walks at 0.46 m a second, slower than most measured cats.
- Only the outer muscles are there, and they do not bulge. The small bones of the feet are still those of a kitten. Lying down, the collar bones stay with the chest although the shoulder blades slide.
- The Thai names of bones and muscles are our own wording; no vet has checked them.

## Where the numbers come from

`SOURCES.md` lists the papers, breed standards and pictures that were read or measured. `CREDITS.md` says what grew out of what.
No photograph is copied, traced or used as a texture.

## Licence

The scripts are MIT (`LICENSE`). The cat, her pictures and her light copy for games are CC BY 4.0 (`LICENSE-CAT.md`). Three.js in `game/three/` has its own MIT licence.
