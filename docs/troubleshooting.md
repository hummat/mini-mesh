# Troubleshooting

Symptoms and what to do about them. Which preset and options to pick in the first place is in
[Choosing settings](choosing_settings.md).

## Quick fixes

| Problem | Quick fix |
|---------|-----------|
| Bad results | Improve input: 30-120s video, good lighting, cover all angles; then see [FAQ](faq.md) |
| CUDA OOM | Reduce `--pipeline.datamanager.train-num-rays-per-batch`; `--downscale-factor 2` fits too but costs accuracy |
| Few SfM poses | Try `--matcher exhaustive`, `--method glomap`, or `--method hloc` ([non-commercial](licences.md) as configured) |
| `No usable camera poses` | Under half of the photos got a pose, and the turntable fallback found none it trusts; see [below](#sfm-registers-few-or-no-images) |
| Training diverges | Check dataparser near/far logs; SDF defaults auto-derive bounds, but explicit `near-plane`/`far-plane` still override |
| Wrong mesh scale | Adjust `--scale-factor` (default 2.5); masked runs scale the object from its mask hull to radius 0.8 of the SDF sphere, `--object-radius 0` restores the camera-based scale |

## The mesh looks bad everywhere

Most likely the input is the problem. A good capture:

- is a 30 to 120 second video or 50 to 200 images, covering the object from all sides;
- has little motion blur (move slowly, use bright light). From a video, `video` keeps the sharpest frame
  of each time window and drops some that are clearly blurred, but not all of them, so if many are, lower `--fps`
  ([why](choosing_settings.md#capture));
- has bright, even, diffuse light (outside on a cloudy day works well) and some contrast between object and
  background.

Then check the masks in `prep.html`, which `process` writes into the input directory. Masks a few pixels off hurt
more than any training setting: on a synthetic vase, masks 14 px too small or too large dropped the F-score at
0.25 mm on the visible surface from 0.80 to 0.49 and 0.62. For miniatures, SAM 3's default prompt is "figurine with
base", which keeps the base that "figurine" leaves out.

## CUDA out of memory

Lower the rays per batch in the `train` sub-command, for example:

```bash
--pipeline.datamanager.train-num-rays-per-batch 1024
--pipeline.datamanager.eval-num-rays-per-batch 1024
--pipeline.model.eval-num-rays-per-chunk 1024
```

`--downscale-factor 2` also saves memory, but small relief gets lost with it, so try the batch first.

## SfM registers few or no images

When COLMAP places under half of the photos, `sfm` first maps the same matches once more with the lens distortion held
at zero. This helps a small object in front of a blank backdrop, where the mapper can fit a wildly distorted lens to its
first two photos and then place no other. The second model is taken only if it holds at least 90% of the photos, its
mean reprojection error is at most 1.5 px (at 800 px images, more for larger ones), its focal lengths across and down
differ by no more than 5% and the object is not several times deeper than wide (a studio turntable set, see below, must
also turn as a turntable does). Its lens distortion is then adjusted on the finished model, but its principal point
stays in the centre, whatever `--refine_principal_point` says. `--fallback none` and `always` and `--use_glomap` skip
this.

With COLMAP or GLOMAP, `sfm` also reacts by itself when under half of the photos get a pose, and when a studio turntable
set (ordered file names, one plain backdrop colour around every photo) gets poses that are not a turntable's: a camera off
its step or under the object, the object several times deeper than wide, or focal lengths across and down that differ by
more than 5% (one camera up to twice the step tolerance is let through for the later camera check). It maps the matches
again with the focal length fixed at 5 and 8 times the longer image side (studio turntable sets are often shot with a
field of view of a few degrees), registers the photos the mapper left out against that model, and if no result passes,
it fits a turntable model and then frees every camera in a bundle adjustment that holds the focal length and lens,
since no real turntable is exact. A result counts when at least 90% of the photos have a pose, the mean reprojection
error is at most 1.5 px (at 800 px images, more for larger ones), and the cameras turn as a turntable's would. The
turntable fit also needs 60% of the matches to agree. The log has a line for every attempt.

A very long lens fits one level ring almost as well mirrored: turning the other way, with the camera as far under the
object as it was above. Unless the matches tell the two apart, the turntable fit takes the one with the camera above,
and no other result counts unless its cameras look down at least 1° on average. So raise the camera a few degrees over
the object: photos taken dead level leave the direction of turn open, and `sfm` then usually refuses them; a ring fit
that the matches decide is still accepted, and `--verify` keeps an already registered model when nothing better passes.

The mapping with long focal lengths gives the model one focal length and no lens distortion (`SIMPLE_PINHOLE`,
whatever `--camera_model` says, except for fisheye models). A single level ring cannot tell the object's height from a
second, vertical focal length, and such a lens barely distorts, so freeing either can stretch the object at a low
reprojection error. The turntable fit of a single ring has no distortion term for the same reason.

Both need the photo order from the file names: `HH-AA` (ring and step, `02-07.jpg`) or one numbered sequence
(`01.jpg`, `02.jpg`, ...). If the stage ends with `No usable camera poses`, check for a turntable set that:

- every ring is a full turn in equal steps, with at least 8 photos, and no photo of another object in between;
- zoom and focus stayed the same, and the camera only moved up or down between rings;
- the camera was level with the object or above it;
- the backdrop is plain. A textured backdrop that stays still while the object turns gives matches that say the camera
  never moved.

Of two single rings of 48 photos from a level camera, COLMAP alone placed every photo but turned one into a folded orbit
and tilted the other by some 45°, which is what the check on studio sets is for. If it lets a wrong model through (or
the backdrop is not plain), rerun with `sfm --overwrite --fallback always` (with `train --overwrite` or
`train --name` if the dataset is trained already).

`Keeping COLMAP's poses, since the fallback found none it can trust` is a warning, not a failure. Several rings numbered
straight through (`001.jpg` to `144.jpg` for three heights) or part of a turn cause it even when COLMAP's poses are
right. Rename the photos to `HH-AA` to have such rings checked properly. If every ring is one full turn, the poses are
wrong, and training on them wastes the run.

For other captures, try these arguments to the `sfm` sub-command, in order (`--fallback none` keeps a partial model
instead of failing):

1. `--matcher exhaustive` (instead of sequential)
2. `--method glomap` (instead of COLMAP)
3. `--extra` (extra flags for difficult cases, no GPU support)
4. `--method hloc` (deep-learning features; [non-commercial](licences.md) as configured)
5. `--method vggsfm` (learning-based SfM; [non-commercial](licences.md))

## Part of a walkthrough is missing

`SfM placed 217 of 424 photos (51%)` means the model holds only part of the capture. This happens when a walk passes
through something that hides the scene, such as bushes, a doorway or a fast turn: the chain of matches breaks, and each
side of the break becomes a model of its own. `sfm` keeps the largest one and goes on to train it, so read the warning
before you spend time on training. The warning names the frames without a pose.

Run `sfm` again with learned features and retrieval pairs, which find frames that show the same thing wherever they lie
in the video:

```bash
scripts/run.sh <dir> sfm --overwrite --method hloc --hloc_feature aliked-n16 \
  --hloc_matcher aliked+lightglue --matcher sequential --undistort
```

For a video and a second clip of the same scene, assemble both into one set first:

```bash
scripts/scene.sh --work-dir <dir> walk.mp4 extra.mp4 -- video --fps 3 \
  sfm --method hloc --hloc_feature aliked-n16 --hloc_matcher aliked+lightglue --matcher sequential --undistort \
  train --preset splat-web
```

On the one scene we measured, this placed all 424 frames where COLMAP and GLOMAP placed 217
([comparison](methods_and_models.md#a-walkthrough-that-loses-half-of-its-frames)). If frames are still missing, extract
more frames per second (`video --fps`), or film the passage again more slowly.

## A new run with old cameras is blurred everywhere

Cameras fit only the very frames they were solved from. Frames extracted again from the same video look alike, but
another frame rate, ffmpeg version or sharpness pick takes slightly different moments, so each photo sits beside its
camera. SfM's own numbers stay good, and the training ends without a warning: on a mosaic dragon it cost all fine
detail, and three changes of the settings did not bring it back.

When you reuse `sparse/` or `transforms.json`, copy the pictures of that run too (`images_orig/` if there is one). To
find out whether they belong together, compare a frame with the one of the same name in the old run: they must be the
same picture, not just a similar one.

## All frames register, but the cameras stack up on one side

Objects whose pattern or shape repeats around their axis (vases, cans, round bases) can look the same from different
sides. Feature matching then pairs frames that show opposite or neighbouring sides, and SfM folds the orbit onto
itself. Nothing in the log gives this away: on a synthetic vase whose pattern repeats every 90°, COLMAP registered all
84 frames with a mean reprojection error of 0.45 px, while the median camera rotation was off by 57°.

To recognise it, look at the camera poses in `prep.html` or the COLMAP GUI. The vase was filmed in a full circle, but
its estimated cameras sit in an arc of about 90°, nearly all of them on top of another camera.

- A textured background does not help by itself. The vase stands on a colourful, textured ground that does not repeat
  and is visible in every frame, and COLMAP (exhaustive, sequential and `--extra`), GLOMAP and HLoc all folded it.
- `sfm --pair-prior mapanything` repairs the vase (0.02 to 0.04° median rotation error in three runs). It predicts rough
  camera poses with MapAnything (Apache 2.0) and maps the frame pairs that these put under 45° apart. In a second
  mapping it adds every other pair whose matches agree with that first model. It needs the full image or, in a local
  install, uv, which builds the environment. 84 frames did not fit when we limited GPU memory to what a 12 GB card has
  left, 60 did, so plan for a 16 GB card. The mapping runs twice, so leave the option off for objects without the
  problem.
- The pair prior compares camera rotations, and turning the phone from portrait to landscape counts as 90°. If you
  changed the orientation while filming, the first mapping may lose the smaller group of frames (the log warns).
- `--method vggsfm` also gets the vase right (0.16 to 0.18° in two runs). It is less precise than COLMAP on objects
  without the problem, took about 16.5 GiB of GPU memory for 84 frames of 1080x1440, and its licence (CC BY-NC) excludes
  commercial use. [methods_and_models.md](methods_and_models.md#7-structure-from-motion-backends) has the numbers.
- `--matcher sequential` is no way out. Without loop detection it registered only 38 of the vase's 84 frames, and with
  it the orbit folded.
- Asymmetric props on the object's support, close to it, should give the matcher something that differs from side to
  side. We have not tested this.

## A shiny object comes out warped

Check the camera poses first (previous section). On a synthetic glazed vase, mini-mesh's own SfM poses tripled the
Chamfer distance against the true cameras (0.37 to 1.09 mm), while a matte figure scored the same with either. We first
blamed reflections that move with the camera, but the vase's pattern also repeats around its axis, and folded cameras
are the likelier cause (the poses of that run are gone, so we cannot check). Compare the mesh's silhouette with the
masks before you change training settings, and film in diffuse light if you can.

## Shiny parts are dented or noisy

Try `train --normal-prior moge3` first, or `marigold` for commercial use. On two shiny objects of the DTU benchmark
either one turned a torn and a shapeless mesh into complete ones ([Choosing settings](choosing_settings.md#objects)).

Highlights that burn out to white carry no colour the model can match. Train with `--preset glossy`, which ignores
clipped pixels, and film in more diffuse light.

## Glass or clear plastic is missing

Transparent surfaces are largely out of reach. Washable paint or matte spray makes the object opaque.

## Part of the object is missing

Rays are sampled only inside the box of the hull the masks carve, so a part the masks leave out (a thin handle,
antenna or staff) is not reconstructed. In `prep.html`, such a part shows in magenta on the frames whose masks keep
it, outside the hull's yellow outline. Fix the masks, for example with a second `--mask-prompt` naming the part.

## The object sits inside a box or behind walls

This happens with product photos on a plain white backdrop, in about half of our runs on one miniature. The object
is usually intact inside the box. The background model turned transparent during training, and the surface took over
the backdrop. This is fixed since version 0.8. With version 0.7, train again with another
`--machine.seed`; the background setting (`train --pipeline.model.background`) does not prevent it, and neither does a
lower learning rate for the background, which made it worse. [Choosing settings](choosing_settings.md#objects) has the
counts.

A pure black backdrop can still do it, since black walls look just like it. On 97 frames from a painting video,
`object-best` with `--normal-prior moge3` and a mask loss of 0.01 ended as a black box around the figure. The mask loss
cannot take down a wall that is already opaque, so keep it from forming: start from the masks' visual hull and raise the
loss. That gave a clean model on the same masks after 5,000 steps, and again after 20,000 once we had corrected the
masks (one run each):

```bash
docker/run.sh /path/to/input train --name hull --pipeline.model.hull-init True --pipeline.model.fg-mask-loss-mult 0.1
```

A loss this high also cuts away what the masks miss, so check them first.

## The object is tiny, huge or cut off

Masked runs scale the object from its mask hull to radius 0.8 of the SDF sphere (`train --object-radius`);
`--object-radius 0` restores the camera-based scale. Without masks the object should fill a box of ±1; if it does
not, adjust `--scale-factor` (default 2.5) in the `train` sub-command.

**A large object filmed from close up is cut off.** The search for the object's box stops before the nearest camera, and
up to 0.10.0 that cut large objects: the radius was 0.77 on a fire engine that needs 3.44. `process` now searches again
without that limit when half of the photos have less than 90% of their mask inside the box, and finds 3.75 there. If it
still warns that views keep less than 98% of their mask inside the bound and the masks are fine, write `object_bound`
(`center`, `half_extents`, `radius`) into `transforms.json` by hand, from the sparse points on the object, before you
train.

## Training diverges or stays empty

When the surface of a masked `neus-grid` run comes apart after step 2000, or never forms, the last line of the run
says so (the app shows it with the result), and the export may find no surface at all. We saw this with 8 photos.
Take more photos from all sides, or add `train --normal-prior marigold --overwrite`.

Otherwise check the near and far planes the dataparser logs; SDF runs derive them from the cameras, and explicit
`--pipeline.model.near-plane` and `--pipeline.model.far-plane` override that. For comparison runs,
`MINI_MESH_FLOAT32_MATMUL_PRECISION=highest` turns off TF32 matmul (mini-mesh sets `high`, which on Ampere and newer
GPUs is faster but not bit-identical to FP32); `default` leaves PyTorch's own setting.

## Wandb asks for a login in Docker

Set your API key in the shell that starts the wrapper; the Docker wrappers forward it with `--vis wandb`:

```bash
export WANDB_API_KEY=your_api_key   # get it from https://wandb.ai/authorize
docker/run.sh your_video.mp4 train --vis wandb
```

## `ns-eval` scores a masked splat run as worse

`splatfacto.get_image_metrics_and_images` never reads `batch["mask"]`, so it scores the full image even when the
dataparser loaded masks, and a masked run loses by however much of the image the masks cover. Score the kept pixels
yourself: PSNR over the unmasked region, and SSIM/LPIPS on a render with ground truth pasted into the excluded
regions. [evaluation.md](evaluation.md) shows what that changed.
