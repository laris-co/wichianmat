# Credits

The cat, its fur, its eyes, its movements, the viewer pages and all scripts are our own work, made with the help of an AI (Claude) in Blender and Python.
ปั้นโดย AI ร่วมกับคน

## What the model grew out of

| Part | Where it comes from |
|---|---|
| Bones | Reshaped from the kitten skeleton of Yai Sai Samorn (ยายสายสมร). Each of its 306 bones was carried over to the joints and proportions of a grown cat. Skull and lower jaw were modelled again from published skull measurements. |
| Muscles | Own model. Names and places after Jacob Reighard and H. S. Jennings, *Anatomy of the Cat*, 1901 (public domain). |
| Skin, fur, colours, eyes, ears | Own model. Shapes, sizes and colours follow published measurements and our own measurements of photographs. |
| The round Thai face (version two) | Own model. Its proportions come from the same places marked on 13 pictures of Thai cats, solved together into one mean face. |
| Kittens (version two) | The grown cat, each part made as small as measured in real kittens. No kitten model or photograph went in. |
| Where the coat is dark on the kittens | Worked out from the warmth of the skin (`heat.py`), not painted. |
| Walk, run, jump | Own animation. Speed and timing of the walk after measured cats (PMC3701551); the jump's timing is our own choice. |

## Names and logos

The names and logos of AR-RA 01, Laris Labs, Cat Lab and Phone Booth on the web page and in its share picture (branch `gh-pages`) belong to their owners.
The licences of this repository do not cover them.

## What was only looked at

No photograph and no scan is copied, traced, or used as a texture. Photographs were looked at and measured.
`SOURCES.md` lists 120 of them with author and licence, and the papers with the numbers taken from them.
A few private photographs of a real cat were looked at too. They are not part of this folder.
For version two, four pictures found on the web were looked at and measured as well. They are not part of this folder either.

## Tools

- Blender 4.5 (GPL) made the pictures and films.
- Python with numpy, scipy, scikit-image, Pillow, fast-simplification and pyamg.
- `game/three/`: three.js, MIT licence. It shows the light cat in the browser.
- meshoptimizer (MIT) picks the triangles for the fur of the live cat (`stage/thin_fur.mjs`). It is not part of this folder.

## What is simplified

- The ninth colour point is left out.
- The small bones of the feet keep the shapes of the kitten.
- Only the outer layer of muscles is there. Muscles do not bulge.
- The Thai names of bones and muscles are our own wording.
