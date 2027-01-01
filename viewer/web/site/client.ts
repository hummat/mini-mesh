import "./site.css";
import type { Light } from "../src/render/lighting";
import { isSplat, type Model, type Surface } from "./catalogue";
import type { Look, PhotoCamera, Stage } from "./stage";

declare global {
  interface Window {
    /** `Stage.picture` of the model on show, for `cli.ts`. */
    pictureOfStage(degrees: number): Promise<string>;
    /** `Stage.through`. */
    throughCamera(camera: PhotoCamera, look: Look): Promise<string>;
  }
}

const $ = <T extends HTMLElement>(selector: string, root: ParentNode = document) =>
  root.querySelector<T>(selector);
const all = <T extends HTMLElement>(selector: string, root: ParentNode = document) => [
  ...root.querySelectorAll<T>(selector),
];

/** Steps to the right and down. */
const ARROWS: Record<string, [number, number]> = {
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1],
  ArrowDown: [0, 1],
};

/** The page's stage: a picture at once, the model once it is loaded. */
function initStage(host: HTMLElement): void {
  const models = JSON.parse($("#models")!.textContent!) as Model[];
  const assets = document.body.dataset.assets!;
  const poster = $<HTMLImageElement>(".poster", host)!;
  const status = $(".status", host)!;
  const bar = $<HTMLProgressElement>("progress", host)!;
  const modes = $(".modes:has([data-channel])", host)!;
  const backdrop = $<HTMLSelectElement>(".backdrop select", host)!;
  const facts = $<HTMLAnchorElement>(".facts", host);
  const names = all<HTMLAnchorElement>("[data-slug]", host);
  let stage: Promise<Stage> | null = null;
  let current = "";

  const choose = (look: Look) => {
    for (const button of all("button", modes))
      button.setAttribute("aria-pressed", String(button.dataset.channel === look));
    void stage
      ?.then((s) => s.channel(look))
      .catch((error) => {
        console.error(error);
        if (look === "error") choose("lit");
      });
    const scale = $(".scale", host);
    if (scale) scale.hidden = look !== "error";
  };

  async function show(model: Model): Promise<void> {
    current = model.slug;
    host.style.setProperty("--stage", model.colour);
    delete host.dataset.ready;
    if (model.poster && !poster.src.endsWith(model.poster)) {
      // A browser shows the old picture until the new one is there.
      poster.hidden = true;
      poster.src = assets + model.poster;
      poster.alt = model.title;
      void poster.decode().then(
        () => {
          if (current === model.slug) poster.hidden = false;
        },
        () => {}, // another model was chosen meanwhile, or the picture is missing
      );
    }
    for (const name of names) {
      name.toggleAttribute("aria-current", name.dataset.slug === model.slug);
      if (name.dataset.slug !== model.slug || !facts) continue;
      facts.textContent = `${model.title}: ${name.dataset.facts}`;
      facts.href = name.href;
    }
    modes.hidden = isSplat(model);
    host.toggleAttribute("data-place", isSplat(model));
    choose("lit");
    bar.value = 0;
    status.hidden = false;
    status.firstChild!.textContent = "Loading the model";
    try {
      // The 3D code comes after the page itself, which is readable without it.
      stage ??= import("./stage").then(
        ({ Stage }) => new Stage($(".view", host)!, $(".clear", host)!, assets),
      );
      const done = await (await stage).show(model, (share) => {
        if (current === model.slug) bar.value = share;
      });
      if (!done || current !== model.slug) return;
      host.dataset.ready = model.slug;
      status.hidden = true;
    } catch (error) {
      if (current !== model.slug) return;
      console.error(error);
      bar.value = 0;
      status.firstChild!.textContent = "The 3D view did not start. This is a picture of the model.";
      host.dataset.failed = model.slug;
    }
  }

  for (const button of all("button", modes))
    button.addEventListener("click", () => choose(button.dataset.channel as Look));
  backdrop.addEventListener("change", () => {
    const light = (backdrop.value || null) as Light | null;
    host.toggleAttribute("data-backdrop", light !== null);
    void stage
      ?.then((s) => s.backdrop(light))
      .catch((error) => {
        console.error(error);
        backdrop.value = "";
        host.removeAttribute("data-backdrop");
      });
  });
  const overlay = $(".overlay", host);
  const surfaces = overlay ? all<HTMLButtonElement>("button", overlay) : [];
  const lay = (chosen: HTMLButtonElement) => {
    for (const button of surfaces) button.setAttribute("aria-pressed", String(button === chosen));
    const { mesh, size } = overlay!.dataset;
    overlay!.toggleAttribute("aria-busy", true);
    void stage
      ?.then((s) => s.surface((chosen.dataset.surface || null) as Surface | null, mesh!, Number(size)))
      .catch((error) => {
        console.error(error);
        if (chosen !== surfaces[0]) lay(surfaces[0]);
      })
      .finally(() => overlay!.removeAttribute("aria-busy"));
  };
  for (const button of surfaces) button.addEventListener("click", () => lay(button));
  for (const button of all("[data-zoom]", host))
    button.addEventListener("click", () => void stage?.then((s) => s.zoom(Number(button.dataset.zoom))));
  for (const name of names)
    name.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey) return; // the model's page in a tab of its own
      event.preventDefault();
      void show(models.find((m) => m.slug === name.dataset.slug)!);
    });
  const keys = $<HTMLDialogElement>("#keys", host)!;
  $(".help", host)!.addEventListener("click", () => keys.showModal());
  // The same keys as in the app, plus the arrows.
  window.addEventListener("keydown", (event) => {
    const { key, target } = event;
    if (event.ctrlKey || event.metaKey || event.altKey || keys.open) return;
    if (target instanceof HTMLElement && target.closest("input, select, textarea")) return;
    const arrow = ARROWS[key];
    if (arrow) {
      if (host.getBoundingClientRect().bottom < innerHeight / 2) return;
      // Up and down scroll the page until the model has the focus.
      if (arrow[1] && !(document.activeElement instanceof HTMLCanvasElement)) return;
      void stage?.then((s) => s.nudge(arrow[0], arrow[1], event.shiftKey));
    } else if (key === "+" || key === "=" || key === "-")
      void stage?.then((s) => s.zoom(key === "-" ? 1.25 : 0.8));
    else if (key === ".") void stage?.then((s) => s.reset());
    else if (key === "?") keys.showModal();
    else if (key === "[" || key === "]") {
      const at = names.findIndex((n) => n.dataset.slug === current) + (key === "]" ? 1 : -1);
      (names.length ? names[at] : $(`a[rel="${key === "]" ? "next" : "prev"}"]`))?.click();
    } else {
      const button = modes.hidden ? surfaces[Number(key) - 1] : all("button", modes)[Number(key) - 1];
      if (!button) return;
      button.click();
    }
    event.preventDefault();
  });
  void show(models[0]);
  window.pictureOfStage = async (degrees) => (await stage!).picture(degrees);
  window.throughCamera = async (camera, look) => (await stage!).through(camera, look);
}

/** The photo beside one of the pictures of the model, with an edge between them to drag. */
function initSlider(steps: HTMLElement): void {
  const slider = $(".slider", steps)!;
  const range = $<HTMLInputElement>("input", slider)!;
  const move = () => slider.style.setProperty("--at", `${range.value}%`);
  range.addEventListener("input", move);
  move(); // a browser keeps the last value on a reload
  const buttons = all<HTMLButtonElement>(".modes button", steps);
  for (const button of buttons)
    button.addEventListener("click", () => {
      for (const b of buttons) b.setAttribute("aria-pressed", String(b === button));
      for (const picture of all("[data-step]", steps)) picture.hidden = picture.dataset.step !== button.value;
    });
}

/** The FILM of a NeRF, which plays by itself unless the visitor wants less motion. */
function initFilm(film: HTMLVideoElement, button: HTMLElement): void {
  const show = () => {
    button.textContent = film.paused ? "Play" : "Pause";
  };
  film.onplay = film.onpause = show;
  button.onclick = () => void (film.paused ? film.play() : film.pause());
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) film.pause();
  show();
}

/** The gallery's filter by form, which the address keeps. */
function initFilter(bar: HTMLElement): void {
  const buttons = all<HTMLButtonElement>("button", bar);
  const apply = (form: string) => {
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.value === form));
    for (const card of all("[data-form]"))
      card.hidden = form ? card.dataset.form !== form : card.dataset.first === undefined;
  };
  for (const button of buttons)
    button.addEventListener("click", () => {
      apply(button.value);
      history.replaceState(null, "", button.value ? `#${button.value}` : location.pathname);
    });
  $(".cards")!.addEventListener("keydown", (event) => {
    const step = ARROWS[event.key]?.[0];
    if (!step || event.altKey) return;
    const links = all("[data-form]:not([hidden]) a");
    links[links.indexOf(document.activeElement as HTMLElement) + step]?.focus();
  });
  const asked = location.hash.slice(1);
  if (buttons.some((b) => b.value === asked)) apply(asked);
}

for (const button of all<HTMLButtonElement>("[data-copy]"))
  button.addEventListener("click", async () => {
    await navigator.clipboard.writeText($(button.dataset.copy!)!.textContent!.trim());
    button.textContent = "Copied";
    setTimeout(() => {
      button.textContent = "Copy";
    }, 2000);
  });

if (new URLSearchParams(location.search).has("embed")) document.documentElement.classList.add("embed");
const host = $(".stage");
if (host && $("#models")) initStage(host);
const steps = $(".steps");
if (steps) initSlider(steps);
const film = $<HTMLVideoElement>(".view video");
if (film) initFilm(film, $("[data-play]")!);
const filter = $(".filter");
if (filter) initFilter(filter);
