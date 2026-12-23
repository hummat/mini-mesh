# Creating a model from pictures

You have one picture of a figure, or a handful, and no way to film it from all round. `scripts/create.py` then lets a
generator build the mesh: an AI model that has seen many 3D objects and makes up whatever your pictures leave open.
You get a closed, textured GLB with base colour, roughness and metallic. It is a guess that agrees with your pictures,
of course, and not a measurement.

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
costs nothing. [Tripo H3.5](#online-with-tripo) runs online, costs about $0.55 a model and needs no graphics card. This
installs Pixal3D:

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
  research and evaluation only. (Scans use it as well.)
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
a script, `--max-usd 0.55` says yes up to that price. A model took 5 to 10 minutes in our tests. If the wait is cut off,
run the same command again: it fetches the model you have paid for. Another `--seed` or other pictures are a new order.

- **Pictures.** Tripo takes one picture, or all four sides with their names. We compared it with scans using four real
  photos. With one picture it is untested: we know neither how good the model is nor whether it faces the front.
- **Result.** You get up to 5 million triangles and a file of about 150 MB. `--faces 300000` asks for a smaller one, which we
  haven't compared. The mesh stays as Tripo made it, without mini-mesh's clean-up. `--texture` and `--cameras` don't apply.
- **Privacy.** Your masked pictures go to fal.ai and from there to Tripo. mini-mesh asks fal.ai to delete the pictures and the
  model after a day. Until then anybody with their address can open them, and fal.ai keeps the request itself for 90 days.
- **Terms.** fal.ai says models made through it
  [may be used commercially](https://fal.ai/tripo-h3.5). Its [terms](https://fal.ai/legal/terms-of-service) apply, and so do
  the rights to whatever your pictures show.

Price and terms were read on 2026-12-23.

## One picture

```bash
uv run scripts/create.py new minis/rider rider.jpg
uv run scripts/create.py model minis/rider
```

`new` copies the picture and masks the object. Look at `minis/rider/masked/front.png` before you go on, since a
missing sword stays missing and a table that is still there becomes part of the model. BiRefNet, the default, keeps
what the object stands on: our moka pot came with the bin under it. `--mask sam3 --mask-prompt teapot` kept the pot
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
the drawing before anything is built from it. Try the model from one picture first, though: drawn sides make the hidden
parts tidier, not truer.

We tested that on the rider, whose true model we have, with two online image tools and three seeds each. F@0.25 says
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
valve. So use drawn sides only where a neat back matters more than a true one. If you do, start with Nano Banana 3: one
person who compared the drawings blind took its picture in 5 of 6 cases, though the models' F@0.25 ranges overlap.

```bash
uv run scripts/create.py new minis/rider front=rider.jpg --about "a mounted warrior with a round shield"
uv run scripts/create.py views minis/rider                 # writes views/left.txt, back.txt and right.txt
```

Give each prompt to the tool you like, together with the pictures `views/requests.json` lists, and save the answer as
`views/left.png` and so on. Name your photo by the side people would call it: for a moka pot the front is the spout,
so a photo with the spout on the right is `right=`, not `front=`. Otherwise the tool draws other sides than the ones
you asked for. Asking for one side at a time with the earlier ones attached worked better in our trial than one sheet
with all sides. It also helps to say where things end up: `views minis/rider back --hint "the shield covers most of
the back"`. You can edit the prompt files as well.

Then decide about each picture:

```bash
uv run scripts/create.py review minis/rider left accept --by "name of the tool"
uv run scripts/create.py review minis/rider back redo --note "the horse's tail is missing"
uv run scripts/create.py review minis/rider right replace --picture better.png
uv run scripts/create.py model minis/rider
```

`redo` keeps the dropped picture in `views/rejected/` and adds your note to the prompt. Sides without a picture are
simply left out. Drop a side when the tool gets it wrong twice: one of ours kept drawing the side the photo showed
already. mini-mesh calls no image model itself, neither a local one nor an online one.

## If the result is off

- **Hidden parts look wrong.** `model --seed 1` invents others. Every run gets its own folder, so nothing is lost.
- **Doubled or smeared parts.** The pictures disagree. Leave one out with `--drop back`, or try the other
  `--cameras`.
- **The model leans.** Start again with `--elevation`.
- **The file is too large, or too coarse.** `--faces` (300,000) and `--texture` (2048) set its size.
- **Out of memory.** Close what else uses the card. Fewer pictures need less.
