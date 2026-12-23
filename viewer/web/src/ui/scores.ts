/** What a score measures, by the first pattern that fits its name in a score file or in a comparison. */
const SCORES: [name: RegExp, text: string][] = [
  [
    /^f(score_|@)/i,
    "How much of the model lies within this distance of the exact mesh, and the other way round. 1 is best.",
  ],
  [
    /^(accuracy|completeness)_p90/,
    "90% of the distances between model and exact mesh are smaller than this. Lower is better.",
  ],
  [
    /^accuracy/,
    "Mean distance from the model to the exact mesh. Lower is better; loose parts and leftover background raise it.",
  ],
  [
    /^completeness/,
    "Mean distance from the exact mesh to the model. Lower is better; missing parts raise it.",
  ],
  [
    /^(chamfer|cd)\b|^chamfer_/i,
    "Mean of accuracy and completeness. Lower is better. One missing thin part can dominate it, so compare the F-scores first.",
  ],
  [/^normal_consistency/, "How well the directions of the two surfaces agree. 1 is best."],
  [
    /^(normal_)?off/,
    "Share of the surface that is turned more than 30° away from the exact mesh. Lower is better.",
  ],
  [/^iou/i, "Overlap of the outlines of model and exact mesh in the test pictures. 1 is best."],
  [/^detail_corr/, "How well fine detail in a picture of the model follows the photo. 1 is best."],
  [/^detail_amp/, "How strong fine detail is compared with the photo. Below 1 the picture is blurred."],
  [/^low_corr/, "How well broad light and shade follow the photo. 1 is best; baked-in light lowers it."],
  [/^psnr/i, "How close the pixels of a picture of the model are to the photo, in dB. Higher is better."],
  [/^ssim/i, "How well fine structure in a picture of the model agrees with the photo. 1 is best."],
  [
    /^lpips/i,
    "How different a picture of the model and the photo look to a trained network. Lower is better.",
  ],
];

/** The tooltip of the score NAME, or nothing for one that is not known. */
export function scoreHelp(name: string): string | undefined {
  const text = SCORES.find(([pattern]) => pattern.test(name))?.[1];
  if (!text) return undefined;
  if (/[ _]vis(ible)?$/.test(name)) return `${text} Counts only what a photo shows.`;
  return /_scaled$/.test(name) ? `${text} The overall colour is matched first.` : text;
}
