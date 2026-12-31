/** What a model is, as the app and the gallery of the project page call and draw it. */
export const FORMS = {
  mesh: { name: "Mesh", many: "Meshes" },
  splats: { name: "Splats", many: "Splats" },
  nerf: { name: "NeRF", many: "NeRFs" },
  generated: { name: "Generated", many: "Generated" },
} as const;
export type Form = keyof typeof FORMS;

/** A surface of triangles, a cloud of blobs, rays through a volume, and a surface nobody measured. */
const DRAWINGS: Record<Form, string> = {
  mesh: '<path d="M8 1.5 14.5 13.5h-13zM4.75 7.5h6.5L8 13.5z"/>',
  splats:
    '<g fill="currentColor" stroke="none"><ellipse cx="5" cy="10" rx="4.2" ry="2.4" transform="rotate(-25 5 10)"/><ellipse cx="11.3" cy="9.6" rx="2" ry="3.6" transform="rotate(20 11.3 9.6)" opacity=".7"/><ellipse cx="7.6" cy="4.2" rx="3.2" ry="1.7" transform="rotate(12 7.6 4.2)" opacity=".85"/></g>',
  nerf: '<path d="M1.5 8 14.5 2.5M1.5 8h13M1.5 8l13 5.5"/><g fill="currentColor" stroke="none"><circle cx="6" cy="8" r="1.1"/><circle cx="10" cy="8" r="1.5"/><circle cx="8.6" cy="5" r="1.2"/><circle cx="8.6" cy="11" r="1.2"/></g>',
  generated: '<path d="M8 1.5 14.5 13.5h-13z" stroke-dasharray="2.4 1.9"/>',
};

/** The sign of FORM as SVG source, in the colour of the text around it. */
export const formIcon = (form: Form): string =>
  `<svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round" aria-hidden="true">${DRAWINGS[form]}</svg>`;
