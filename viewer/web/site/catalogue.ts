/** What the project page and its gallery show. `cli.ts` writes `models.json`; only models listed there are public. */

import type { Form } from "../src/ui/forms.ts";

export interface Credit {
  title: string;
  by: string;
  licence: string;
  url: string;
}

/** The first view of a place, in its own units with y up. */
export interface PlaceView {
  eye: [number, number, number];
  /** What the camera looks at and turns about. */
  target: [number, number, number];
  /** What stands upright in the first view, where that is not y. */
  up?: [number, number, number];
  /** Where it was filmed from, as seen from TARGET: angles in radians as three.js counts them, and distances. */
  limits?: { azimuth?: [number, number]; polar: [number, number]; distance: [number, number] };
  /** Radius about TARGET that stays sharp; what lies beyond is blurred. */
  clear?: number;
}

/** What the slider can lay over a photo, with the text for each. Splats and NeRFs have only their colour. */
export const LOOKS = {
  model: { name: "Colour", about: "The finished model with its colour." },
  shape: { name: "Shape", about: "The shape alone." },
  normals: { name: "Normals", about: "The direction the surface faces, as a colour." },
  wire: { name: "Wireframe", about: "The triangles the surface is made of." },
  error: {
    name: "Error",
    about: "How far the surface lies from the exact one, from dark (exact) to yellow.",
  },
} as const;
export type LookName = keyof typeof LOOKS;

/** How a mesh shows among the splats of the same place. */
export const SURFACES = { lit: "Colour", clay: "Shape", wire: "Wireframe" } as const;
export type Surface = keyof typeof SURFACES;

/** One photo, and the model as the same camera sees it. */
export interface Comparison {
  /** Which frame or photo it is, as a visitor counts them. */
  frame: string;
  width: number;
  height: number;
  photo: string;
  looks: { model: string } & Partial<Record<LookName, string>>;
}

/** How a model compares with the exact one its pictures were rendered from. */
export interface Truth {
  /** The mesh with its distances as the red of its vertices, from 0 to SCALE. */
  file: string;
  size: number;
  /** Percent of the object's largest dimension. */
  scale: number;
  rows: [name: string, value: string][];
}

/** One step on the way to the model. */
export interface Stage {
  title: string;
  about: string;
  file: string;
}

export interface Model {
  /** The last part of its address: gallery/<slug>/. */
  slug: string;
  title: string;
  /** One sentence for the model's page and for link previews. */
  about: string;
  /** Shared by the versions of one object or place. The first of them in the catalogue stands for all. */
  thing?: string;
  /** What it was made from; renders are pictures of a known 3D model, to test the software. */
  source: "video" | "photos" | "renders";
  /** No scan, but a generator's guess from a few pictures. */
  generated?: {
    /** The generator. */
    by: string;
    invented: string;
    /** The image model that drew sides for it, and those drawings. */
    drawings?: { by: string; files: string[] };
  };
  /** The public place where it was filmed; never a private address. */
  where?: string;
  /** How many of them were used. */
  pictures: number;
  /** Minutes of training and export, where they were recorded. */
  minutes?: number;
  /** What to run for the same kind of result, and what was done besides. */
  command?: string;
  besides?: string;
  /** The author of the 3D model or sculpt that was reconstructed. */
  credit?: Credit;
  /** The backdrop; white text has to be readable on it. */
  colour: string;
  /** Which axis of the file points up. */
  up: "y" | "z";
  /** Where the camera starts: degrees round an object, or the view of a place. */
  view: number | PlaceView;
  download: boolean;
  /** File names in the store, each with a hash of its content. */
  file: string;
  size: number;
  /** Triangles of a mesh, Gaussians of a splat or seconds of a NeRF's film. */
  count: number;
  poster?: string;
  /** Twelve pictures side by side: from all round, or of a place from one side to the other. */
  strip?: string;
  /** For link previews, 1200 x 630. */
  card?: string;
  /** Some of the photos it was made from. */
  inputs: string[];
  compare?: Comparison;
  truth?: Truth;
  stages?: Stage[];
  /** The mesh that can be shown among these splats, and where: file to file, by rows. */
  overlay?: { slug: string; matrix: number[] };
}

export const isSplat = (model: Model): boolean => model.file.endsWith(".sog");

export function formOf(model: Model): Form {
  if (model.generated) return "generated";
  if (model.file.endsWith(".mp4")) return "nerf";
  return isSplat(model) ? "splats" : "mesh";
}

/** Every file in the store that MODEL needs. */
export const filesOf = (m: Model): string[] =>
  [
    m.file,
    m.poster,
    m.strip,
    m.card,
    ...m.inputs,
    ...(m.generated?.drawings?.files ?? []),
    m.compare?.photo,
    ...Object.values(m.compare?.looks ?? {}),
    m.truth?.file,
    ...(m.stages ?? []).map((s) => s.file),
  ].filter((file) => file !== undefined);

/** All versions of what MODEL shows, itself among them, in the order of the catalogue. */
export const versionsOf = (model: Model, models: Model[]): Model[] =>
  model.thing ? models.filter((m) => m.thing === model.thing) : [model];
