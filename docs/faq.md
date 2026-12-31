# FAQ

Short answers; [Choosing settings](choosing_settings.md) has the measurements behind them.

**Which preset should I use?**
With masks, `object`, which run.sh picks on its own. For a painted miniature on a round base, `miniature`. Use
`preview` first if you are unsure about the masks or poses, and `object-best` or `miniature-best` for the final mesh.
Without masks, `unmasked`. For splats, `splat`. `scripts/run.sh --list-presets` lists all eleven.

**Do I need masks?**
For the object presets, yes. Without masks a run trains `unmasked`, which reconstructs the table and the room
along with the object. `process --mask sam3` masks most objects from a text prompt; name what you filmed with
`--mask-prompt`.

**How long does a run take?**
It depends on the GPU and the number of frames. `object-best` takes about twice as long as `object`, and
`preview` about half. Set any length with `train --steps N`; the schedules scale with it.

**Should I use `--undistort`?**
For handheld phone video, yes. It tied or gained a little on the one video we could score, so it stays opt-in.

**Why did I get fewer frames than `--fps` or `--frames` asks for?**
`video` drops a frame that is clearly blurred compared with its neighbours, as long as at least 32 remain, and
logs how many it dropped. `video --uniform` takes one frame per fixed time step and drops none.

**The exported mesh has millions of triangles. How do I get a smaller file?**
For a web page, take `mesh.clean.web.glb`: it keeps every triangle and is about six times smaller. If a program
struggles with the triangle count itself, `export --overwrite --target-num-faces 500000` scored like the full mesh on
two figures. At 50,000, the default up to version 0.7, fine relief was visibly lost.

**Why is my object's surface wavy or dented on shiny parts?**
Highlights that burn out to white carry no colour the model can match. Try `train --preset glossy`, film in
diffuse light, or both.

**Can I train with plain RGB colour instead of PBR?**
Not through a preset. On polished metal the plain colour head broke the surface (normal consistency 0.974 to
0.914 on a steel thermos), so the object presets keep the PBR head. `train --model neus-grid
--pipeline.model.sdf-field.appearance radiance` still runs it.

**What does the normal prior do, and may I use it commercially?**
`train --normal-prior moge3` pulls the surface towards predicted normals early in training. It saves dark and shiny
objects that otherwise come out torn or not at all, and it sharpens the relief of most others. MoGe-3's weights are for
non-commercial use only. `marigold` (CreativeML Open RAIL++-M) allows commercial use under its use restrictions; it saves
dark and shiny objects as well, but adds less relief on others.

**What do dense match points do, and may I use them commercially?**
`train --dense-points roma` finds matching pixels between the training photos, turns them into 3D points and pulls
the surface to them. It helped recesses on one of the two figures we measured (+0.013 F@0.1 mm). RoMa v2 is MIT code
with a DINOv3 backbone, whose licence allows commercial use but bars military, nuclear, espionage and weapons uses.

**My GPU runs out of memory.**
Lower `--pipeline.datamanager.train-num-rays-per-batch` first. `--downscale-factor 2` also fits. Half the resolution
costs nothing measurable with `preview`, but it costs fine detail with `object` and longer runs.

**Can I use my own masks?**
Yes: put RGBA frames in `masks/` beside the photo folder `images/`, with the photo in RGB and the object in alpha, and
pass `process --mask true`.

**Can I change a preset?**
Train arguments after `--preset` override it for one run. For a lasting change, copy a file from `config/` and
pass its path: `train --preset ./my-preset.sh`. `train --model NAME` trains any method with its own settings.

**Can I make a model from a single picture?**
Yes, with `scripts/create.py`, see [Creating a model from pictures](create.md). For a painted miniature,
`create.py photo` draws the missing sides and orders the model online with your own key, for about $0.95. You can also
install Pixal3D and run it on your own computer. Everything the picture doesn't show is invented, and the result is
labelled as generated. Scan the object if you have it. Read the licence notes before you install Pixal3D: its authors
marked it as not meant for users in the EU, and the installed set is for non-commercial use.
