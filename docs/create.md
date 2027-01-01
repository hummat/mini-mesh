# Creating a model from pictures

You have one picture of a figure, or a handful, and no way to film it from all round. `scripts/create.py` then lets a
generator build the mesh: an AI model that has seen many 3D objects and makes up whatever your pictures leave open.
You get a closed, textured GLB with base colour, roughness and metallic. It is a guess that agrees with your pictures,
of course, and not a measurement.

For one photo of a painted miniature, the [recipe below](#one-photo-of-a-miniature) is what looked best to us.

## Scan or create?

Scan when you have the object and want this object. A minute of video and the `object` preset measure the surface; a
generator invents detail even where it sees the surface. In a blind comparison of three painted miniatures, the scan
looked better up close in 6 of 11 pairs and the generator in 3, and the scan was "still this figure" in 9 of 11. At
the size of a figure on a game table most answers were "same"
([the measurements](recon_and_generation.md#what-to-use-when)). A second comparison used studio turntable photos of three
other figures. The scan of 36 photos beat Pixal3D on all three, but the online service Tripo H3.5, with four photos, was
preferred to the scan on all three.

Create when you only have pictures, when a small figure on screen is all you need, or when the object is so glossy
that a scan fails.

## One photo of a miniature

```bash
export FAL_KEY=...                                          # from https://fal.ai/dashboard/keys
uv run scripts/create.py photo minis/rider rider.jpg --detail face.jpg back.jpg \
    --about "a mounted warrior; the sword is in his right hand, the round shield on his left arm"
```

The app does the same in the browser (`uv run mini-mesh-viewer --root <dir>`, **Model from one photo**): it shows the
mask, the drawings to accept or redo, and the finished model in the 3D view with its picture sheet, and every button
that spends money names the price. Set `FAL_KEY` before you start the app. Each figure gets a folder in the root, the
same as with `create.py`, so you can go on in either. Finished models, from Pixal3D too, also appear in the gallery
beside your scans, under the filter **Generated**. If the picture is a frame of a scan (it lies in the scan's folder),
the model joins that scan's card, and you can switch between the two.

The photo should show the front of the figure, whole. A rider and mount photographed from the side of the mount works
too: say so with `--shows mount-right` or `mount-left` (the mount's side you see), and the drawings ask for the other
side and for the views in front of and behind the mount. `--detail` is optional: close-ups or a photo of the back of the
same figure, which help with the hidden parts. Say in `--about` which hand holds what, so that the drawings don't
mirror the figure, and where a turned head looks and a weapon points ("looks over his right shoulder, one sword, low and
pointing forward"). The whole base must be in the photo, since the height is judged by it. The command then

1. masks the figure,
2. has Nano Banana 3 draw it from behind, and then from its left and right sides, with a picture of a mannequin that
   shows how far to turn it,
3. asks you to look at the drawings in `minis/rider/views/`, and
4. orders the model from Tripo H3.5 with detailed textures, from your photo and the three drawings.

It asks before each payment: about $0.10 a drawing and $0.65 for the model, $0.95 in all. `--max-usd 0.95` confirms
the amounts up front, but the drawings still wait for your yes. Without a terminal it stops after drawing (exit code
0); accept each side with `review` and run the command again.

**A small or soft figure.** `--redraw-front` also has Nano Banana 3 draw your photo of the front again at 2K, for about
$0.10 more. In the app it is the box **Redraw the photo sharper too**. It helps when the figure is small or blurred in
the photo. The redraw is a proposal like a drawn side, so compare it with your photo, above all the face and the mouth.
`review minis/rider front accept` builds the model from it, `redo --note "..."` draws it again and `skip` keeps your
photo. Your photo stays in the project either way. It needs a photo of the figure's front, so not `--shows mount-left`
or `mount-right`. It is off by default. Step by step, it is `views minis/rider --redraw-front --draw`.

Compare the pictures with each other before you accept the drawings: the face can look at the camera in only one of
them, and a weapon must point the same way in all. Where they disagree, Tripo builds both. A rider who faced the camera
in three pictures, each with the sword elsewhere, came out with two faces and three blades.

A drawing that shows the wrong figure or side is worth another try before you pay for a model:

```bash
uv run scripts/create.py review minis/rider left redo --note "turn him further, the chest must not show"
uv run scripts/create.py photo minis/rider rider.jpg        # draws that side again, then asks
```

If the second try is wrong too, leave that side out: `review minis/rider left skip`, or **Leave out** in the app.
Tripo builds believable sides from the rest. That was tried with the front and back, alone or with one side, and once
with the front and both sides, but not with the front and only one side.

Run again, `photo` carries on where it stopped: it draws no side twice unless you `redo` it, fetches an order that was
cut off and finishes a model that was downloaded. Once the model is finished, it names it and orders nothing. A redrawn
side is a new drawing and a new model, both paid. For a second try from the same pictures, order with
`create.py model minis/rider --backend tripo --seed 1`; unlike `photo`, `model` buys again each time you run it on a
finished model. If the connection drops while an order is being sent, nobody knows whether fal.ai got it. The command
then stops, says what may have been paid and where to look, and orders again only with `--order-again`.

### What this is based on

One person compared models of four painted miniatures blind, each made from one product photo on white.

| compared | result |
|---|---|
| Tripo from the photo and three drawn sides, against Tripo from the photo alone | drawn sides 4 : 0 |
| Tripo against Meshy 7.5 ($1.40 a model), both with the same drawn sides | Tripo 2 : 0 |
| the photo enlarged by a paid upscaler first, against the photo as it was (two rounds) | better 1, worse 3, same 2 |

The redraw of `--redraw-front` was tried on two miniatures. Each was built once from the photo and once from the redraw,
with the same drawn sides, and one judge compared the two blind. For a figure 720 pixels tall the redraw won close up
and was the same at game size. For one 340 pixels tall both were judged the same: sharper with the redraw, but with a
slightly worse mouth. So it is off by default.

The mannequin is there because image models rarely turn a figure far enough. For five more miniatures, 6 of 10 left and
right sides came back half turned or showed the back. A note in words ("a full quarter turn, the face in profile") fixed 2
of the 5 redrawn with one. With a picture of another figure seen from the wanted side, the last 3 came out right at once,
and with the mannequin the most stubborn of them did so without any note.

The rider with two faces was made again. The prompts now said for each side where his head and sword point, and a scanned
rider showed the camera position. All three heads came out right at once. The view from behind needed a second drawing,
and its blade was still twice as long as in the view from the front, so it was shortened by hand. The model has one face
and one sword. That is one figure, with prompts written for it; the general wording in mini-mesh has not been tried.

Four figures and one judge are few, and nothing was tried on photos with a busy background, on other kinds of objects
or on bare metal or unpainted figures. From one picture alone, Tripo painted the unseen back pale and flat. The study
drew the sides through OpenRouter and was billed $0.06 to $0.11 a drawing; mini-mesh orders the same model from
fal.ai, which charges by token. In its runs with drawn sides the front photo had been enlarged by an upscaler first;
mini-mesh leaves that out, as enlarging did not help.

### After the order

`photo` and `model` finish the model for you:

- **Solid.** Tripo marks its paint as see-through, which lets the far side of a figure show through in most viewers, so
  mini-mesh makes it opaque.
- **Matte.** Tripo's metal map turns light paint into chrome, so mini-mesh gives its models matt paint (metalness 0,
  roughness 0.72) and keeps the maps in the file. For a real metal object, pass `--no-matte`.
- **Base.** `--base-diameter 25` gives a round base an exact rim and underside and scales the model to that base width
  in mm (`--round-base` alone leaves the size). Without a round base it warns and keeps the figure's own.
- **Size.** Tripo's model has about 5 million triangles in a file of 165 MB, so a compressed web copy with every
  triangle is written beside it (needs Node and glTF Transform; `--no-web-copy` skips it). For fewer triangles, give
  `--faces 300000` when you order. Round parts then come as flat patches: a bell looked cut like a gem. mini-mesh evens
  out their shading (`scripts/smooth_normals.py`); on a telephone and a fire engine that removed the patches and kept
  the edges.
- **Picture sheet.** `<model>.sheet.jpg` shows your pictures beside the model; for a local model also turned and from
  above (`--no-sheet` skips it).

**Height** is still yours to check: on three of the four figures Tripo's model was 5 to 11 % too short. View it from
the front next to your photo and compare height over base width in both. If only the height is off, scale the model
upright by the ratio of the two, for example in Blender.

**Another paint job of the same sculpt.** If you have a scan of the figure in other paint, `--pose scan.glb` (on
`photo` and `views`) renders it from each side to be drawn, and the image model only has to repaint that picture. It
helps where the model keeps drawing a side half turned. `--pose-up z` for a scan whose z axis is up, `--pose-turn 90`
when its front does not face the camera.

| what you see in the result | where it comes from |
|---|---|
| the outline and colours of a side you photographed | your picture, though fine detail is redrawn |
| the depth of a side you photographed once | guessed from shading and experience |
| sides without a picture, the underside, gaps behind arms and cloaks | invented |
| lettering | redrawn, and usually unreadable |
| roughness and metallic | invented; painted metal is often taken for real metal |
| size | unknown: the longest side of the model is about 1 |

An example from our trial, a rider with a shield on his back, made from one picture of his front: the side in the
picture is right, but the shield's painted back came out plain, the horse's tail ended in red, and one foreleg ended
in a stump. With four pictures the shield and all legs were right, while the tail stayed smooth and had scribbles on
it.

Don't measure on such a model, and say that it is generated when you pass it on. The file name, the GLB and the record
next to it say so too.

## Install a generator

Generators are not part of mini-mesh. [Pixal3D](https://github.com/TencentARC/Pixal3D) runs on your own computer and
costs nothing, and is what `model` uses unless you say otherwise. [Tripo H3.5](#online-with-tripo) runs online, costs
about $0.65 a model and needs no graphics card. This installs Pixal3D:

```bash
uv run scripts/create.py install
```

This needs Linux, 16 GB of RAM, an NVIDIA card of the RTX 20 to 40 series with 12 GB, `git`, `curl` and `uv`. The
compilers come along, so nothing on your system changes. Allow 40 GB of disk and one to two hours: about 25 GB are
weights, and most of the time goes into compiling. If it is cut off, run it again and it carries on. Everything goes
into `.local/create/` in the checkout (`MINI_MESH_CREATE_HOME` picks another folder) and the weights into the Hugging
Face cache (`HF_HOME`). BiRefNet, which masks the pictures for both generators, comes with the first picture: 1 GB in `~/.u2net`,
or where `U2NET_HOME` points.

The command shows the licences and waits for your yes. In short:

- **European Union.** Pixal3D's model card carries the flag `extra_gated_eu_disallowed: true`. According to
  [Hugging Face](https://huggingface.co/docs/hub/models-gated#restricting-access-for-eu-users) it blocks downloads
  from the EU, but only for gated models, and this one is not gated. So the download works, the MIT licence itself has
  no such condition, and the authors have still marked their weights as not meant for EU users. mini-mesh can't settle
  that for you.
- **No commercial use as installed.** Pixal3D's code and weights are MIT. nvdiffrast, which bakes the texture, is for
  research and evaluation only.
- **DINOv3**, the network that reads the pictures, allows commercial use but no military, nuclear, espionage or
  weapons use. The weights come from the copy that Pixal3D's code names. Meta's own page asks for your contact details
  first.
- The rest is MIT, Apache-2.0 or BSD, apart from the CUDA compiler with NVIDIA's own terms. Pixal3D's own scripts
  would also load RMBG-2.0 and MoGe-2, whose weights are for non-commercial use; mini-mesh leaves both out.

These notes were read from the licences on 2026-12-22. They are no legal advice.

## What Pixal3D needs

Measured on an RTX 4070 with 12 GB, with the network files already read once:

| | time | GPU memory | RAM |
|---|---|---|---|
| mask one picture (BiRefNet, on the CPU) | 1 min | none | 8.5 GB |
| model from one picture | 3 to 5 min | 7.3 GB | 12 GB |
| model from four pictures | 7 to 8 min | 8.3 GB | 12 GB |

GPU memory is what PyTorch reserved; the texture step adds some. Most of the RAM is weight files the system can drop
again. Up to 16 pictures are allowed, but only one and four were tried on this card.

## Online with Tripo

Tripo H3.5 is a paid service. mini-mesh orders from it through [fal.ai](https://fal.ai), with your own account:

```bash
export FAL_KEY=...                                          # from https://fal.ai/dashboard/keys
uv run scripts/create.py new minis/rider front=1.jpg left=2.jpg back=3.jpg right=4.jpg
uv run scripts/create.py model minis/rider --backend tripo
```

Before it orders anything, the command shows the price and what this project has cost so far, and waits for your yes. In
a script, `--max-usd 0.65` says yes up to that price. A model took 5 to 10 minutes in our tests. If the wait is cut off,
run the same command again: it fetches the model you have paid for. Another `--seed`, other pictures, or running
`model` again once the model is finished are a new order.

- **Pictures.** Tripo takes one picture, or the front with any of the left, back and right, by their names. We compared
  it with scans using four real photos; with one picture, [draw the missing sides](#one-photo-of-a-miniature).
- **Result.** You get up to 5 million triangles and a file of about 165 MB ([smaller ones](#after-the-order)). The mesh
  stays as Tripo made it, without mini-mesh's clean-up, and [matte](#after-the-order).
  `--texture` and `--cameras` don't apply.
- **Privacy.** Your masked pictures go to fal.ai and from there to Tripo, or to Google for drawings (detail pictures go
  as they are). mini-mesh asks fal.ai to delete the pictures and results after a day. Until then anybody with their
  address can open them, and fal.ai keeps the request itself for 90 days.
- **Terms.** fal.ai says models made through it
  [may be used commercially](https://fal.ai/tripo-h3.5). Its [terms](https://fal.ai/legal/terms-of-service) apply, and so do
  the rights to whatever your pictures show.

Terms were read on 2026-12-23, the price on 2026-12-25.

## One picture, step by step

```bash
uv run scripts/create.py new minis/rider rider.jpg
uv run scripts/create.py model minis/rider
```

`new` copies the picture and masks the object. It uses BiRefNet on the graphics card, in the Docker image, when that
is there and has 7 GB free, and else a smaller model on the CPU (about 6 GB of RAM), with a warning. Look at
`minis/rider/masked/front.png` before you go on, since a missing sword stays missing and a table that is still there
becomes part of the model. BiRefNet keeps what the object stands on: our moka pot came with the bin under it. `--mask sam3 --mask-prompt teapot` kept the pot
alone. That is mini-mesh's SAM 3 step in the Docker image, and it leaves out what you don't name, such as a rider's
saddle. A picture with a transparent background keeps its own mask.

Take the picture that shows the most, usually a little from the side, with the whole object in it. If you looked down
at the object, say by how much (`new ... --elevation 30`), or the model leans.

## Several pictures

```bash
uv run scripts/create.py new minis/rider front=1.jpg left=2.jpg back=3.jpg right=4.jpg
```

Up to 16 pictures work. Left and right are the object's own, so `left=` shows the figure's left arm. Between the four
sides there are `front-left` and so on, or degrees from the front towards the left (`30=5.jpg`). You may leave the names
off: the first picture is then the front, and mini-mesh works out the rest.

For several photos it predicts where each was taken from with MapAnything, which `uv` installs on first use (several
GB). If every photo has a name, it also tries the names and keeps what fits the outlines better. `model --cameras
sides` or `estimate` picks one. Either way `model` tells you when the outlines don't fit one object, though it may miss
left and right being swapped.

## Missing sides

A real photo of another side is what helps most. If you can't get one, an image tool can draw it, and you can check
the drawing before anything is built from it. With Tripo the drawings [made the better model](#what-this-is-based-on).
With Pixal3D they made the hidden parts tidier, not truer.

We tested the latter on the rider, whose true model we have, with two online image tools and three seeds each. F@0.25 says
how much of the surface lies within 0.25 mm on a figure 55 mm tall, after fitting the size (higher is better). LPIPS
compares pictures from all round (lower is better).

| made from | F@0.25 | LPIPS |
|---|---|---|
| one picture | 0.38 to 0.43 | 0.32 to 0.34 |
| the same and three sides drawn by GPT Image 2.6 Sunburst | 0.31 to 0.38 | 0.39 to 0.40 |
| the same and three sides drawn by Nano Banana 3 | 0.36 to 0.41 | 0.32 to 0.33 |
| four pictures of the true sides (one seed) | 0.48 | 0.27 |

With Nano Banana 3's sides the horse got proper legs and a proper tail, but the shield stayed plain, since no tool can
know what is painted on it. Sunburst straightened the horse's legs, which contradicted the photo, and the model lost the
stones under the hooves. On a moka pot the drawn sides evened out the colour and added small faults, such as a second
valve. So with Pixal3D use drawn sides only where a neat back matters more than a true one. Start with Nano Banana 3:
one person who compared the drawings blind took its picture in 5 of 6 cases, though the models' F@0.25 ranges overlap.

```bash
uv run scripts/create.py new minis/rider front=rider.jpg --about "a mounted warrior with a round shield"
uv run scripts/create.py views minis/rider --draw     # back, then left and right, about $0.10 each
```

Without `--draw`, `views` only writes `views/back.txt`, `left.txt` and `right.txt`. Give each prompt to the tool you
like, together with the pictures `views/requests.json` lists, and save the answer as `views/back.png` and so on. Draw
the back first: left and right are asked for as the view halfway between the front and the back, since image tools
asked for "the left side" often turn the figure only 30 to 45 degrees. The mannequin in `views/turned/` goes along as
the last picture for the same reason. The prompts are worded for figures; edit the
files for anything else. Name your photo by the side people would call it: for a moka pot the front is the spout, so a
photo with the spout on the right is `right=`, not `front=`. It also helps to say where things end up:
`views minis/rider back --hint "the shield covers most of the back"`.

Then decide about each picture:

```bash
uv run scripts/create.py review minis/rider left accept --by "name of the tool"
uv run scripts/create.py review minis/rider back redo --note "the horse's tail is missing"
uv run scripts/create.py review minis/rider right replace --picture better.png
uv run scripts/create.py model minis/rider
```

`redo` keeps the dropped picture in `views/rejected/` and adds your note to the prompt. Sides without a picture are
simply left out. Drop a side when the tool gets it wrong twice: one of ours kept drawing the side the photo showed
already.

## If the result is off

- **Hidden parts look wrong.** `model --seed 1` invents others. Every run gets its own folder, so nothing is lost.
- **Doubled or smeared parts.** The pictures disagree. Leave one out with `--drop back`, or try the other
  `--cameras`.
- **The model leans.** Start again with `--elevation`.
- **The file is too large, or too coarse.** `--faces` (300,000) and `--texture` (2048) set its size.
- **Out of memory.** Close what else uses the card. Fewer pictures need less.
