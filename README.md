# mini-mesh

Create detailed, textured 3D meshes of anything from a short smartphone video.

<div class="banner-flip">
  <div class="banner-flip-inner">
    <div class="banner-front">
      <img src="assets/banner.png" alt="banner">
      <video autoplay loop muted playsinline>
        <source src="assets/demo.mp4" type="video/mp4">
      </video>
      <span class="banner-hint"></span>
    </div>
    <div class="banner-back">
      <model-viewer src="assets/coffee.glb" camera-controls auto-rotate tone-mapping="neutral" shadow-intensity="1" interaction-prompt="none" orientation="0 -90deg 0"></model-viewer>
    </div>
  </div>
</div>

<div class="gallery-container">
  <div class="gallery-3d">
    <model-viewer src="assets/mokka.glb" camera-controls auto-rotate tone-mapping="neutral" shadow-intensity="1" ></model-viewer>
    <model-viewer src="assets/dog.glb" camera-controls auto-rotate tone-mapping="neutral" shadow-intensity="1" ></model-viewer>
    <model-viewer src="assets/mustard.glb" camera-controls auto-rotate tone-mapping="neutral" shadow-intensity="1" ></model-viewer>
  </div>
  <div class="split-gallery">
    <div class="split-cell">
      <img class="img-color" src="assets/mokka_render.png" alt="Mokka render">
      <img class="img-normal" src="assets/mokka_normal.png" alt="Mokka normals">
    </div>
    <div class="split-cell">
      <img class="img-color" src="assets/dog_render.png" alt="Dog render">
      <img class="img-normal" src="assets/dog_normal.png" alt="Dog normals">
    </div>
    <div class="split-cell">
      <img class="img-color" src="assets/mustard_render.png" alt="Mustard render">
      <img class="img-normal" src="assets/mustard_normal.png" alt="Mustard normals">
    </div>
  </div>
  <button class="gallery-mode-toggle">2D</button>
</div>

## Quick start

You need [Docker](https://docs.docker.com/get-docker), an NVIDIA GPU with 12 GB of memory or more (6 GB at the least) and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Film your object all round, 30 to 120 seconds in good light, then:

```bash
git clone https://github.com/hummat/mini-mesh.git
cd mini-mesh
docker/run.sh /path/to/scan/capture.mp4 sfm --undistort process --mask rembg
```

The first run downloads the image. The finished, textured model is `/path/to/scan/train/data/neus-grid/run/mesh.clean.glb`.

mini-mesh also has a browser app, presets for painted miniatures, shiny objects and whole places, and Gaussian splats and NeRFs. The [README on GitHub](https://github.com/hummat/mini-mesh#readme) describes them, and [Choosing settings](https://github.com/hummat/mini-mesh/blob/main/docs/choosing_settings.md) says which one to pick.

## Credits

Built on [SDFStudio](https://github.com/autonomousvision/sdfstudio), [nerfstudio](https://github.com/nerfstudio-project/nerfstudio), [COLMAP](https://colmap.github.io), [GLOMAP](https://github.com/colmap/glomap), [HLoc](https://github.com/cvg/Hierarchical-Localization), and [VGGSfM](https://vggsfm.github.io).
