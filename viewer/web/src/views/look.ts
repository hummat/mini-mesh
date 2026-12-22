import type * as THREE from "three/webgpu";
import { applyChannel, CHANNELS, type Channel, isLit } from "../render/channels";
import type { Gpu } from "../render/gpu";
import { LIGHTS, type Light, type Lighting } from "../render/lighting";
import type { Studio } from "../render/studio";
import type { Viewport } from "../render/viewport";
import { h, segmented } from "../ui/dom";
import { menu } from "../ui/menu";
import type { Command } from "../ui/palette";

const STORED = "mm-light";

/** Channel and light controls for scenes of meshes, shared by the Result and Compare views. */
export class Look {
  /** The channels as a menu for the toolbar. */
  readonly channels: HTMLElement;
  private readonly name: (text: string) => void;
  readonly light: HTMLElement;
  private readonly choices: (typeof CHANNELS)[number][];
  private readonly setChannel: (channel: Channel) => void;
  private readonly status = h("p", { class: "hint", role: "status" });
  /** Runs when another channel is shown. */
  onChannel: (() => void) | null = null;
  /** The channel these scenes cannot show. */
  private missing: Channel | null = null;
  private viewport: Viewport | null = null;
  private lighting: Lighting | null = null;
  private scenes: THREE.Scene[] = [];
  private studio: Studio | null = null;
  private channel: Channel = "lit";
  private source: Light = "lamps";
  private rotation = 0;
  private follow = true;
  private exposure = 0;

  /** With ERRORS, the GT error channel is among the choices. */
  constructor(online: boolean, errors = false) {
    this.choices = CHANNELS.filter((c) => errors || c.key !== "error");
    const { el, set } = segmented(
      "Channel",
      this.choices.map((c, i) => ({ ...c, hint: String(i + 1) })),
      this.channel,
      (channel) => this.show(channel),
    );
    const { el: list, say } = menu("Show", "eye", el);
    this.channels = list;
    this.name = say;
    this.setChannel = set;
    const stored = localStorage.getItem(STORED);
    if (online && stored && stored in LIGHTS) this.source = stored as Light;
    this.light = h(
      "section",
      { class: "light" },
      online &&
        h(
          "label",
          { class: "field" },
          h("span", null, "Environment"),
          h(
            "select",
            { onchange: (e: Event) => this.choose((e.target as HTMLSelectElement).value as Light) },
            Object.entries(LIGHTS).map(([key, { label }]) =>
              h("option", { value: key, selected: key === this.source }, label),
            ),
          ),
        ),
      this.slider("Rotate", 0, 360, 1, "°", (v) => {
        this.rotation = v;
      }),
      this.slider("Exposure", -2, 2, 0.1, " stops", (v) => {
        this.exposure = v;
        this.tone();
      }),
      h(
        "label",
        { class: "check" },
        h("input", {
          type: "checkbox",
          checked: true,
          onchange: (e: Event) => {
            this.follow = (e.target as HTMLInputElement).checked;
            this.viewport?.invalidate();
          },
        }),
        "Light follows the camera",
      ),
      this.status,
    );
  }

  /** Whether the channel on show responds to light. */
  get lit(): boolean {
    return isLit(this.channel);
  }

  /** The environment and exposure (a factor) on show, for drawing the same scene by other means. */
  get setup(): { light: Light; exposure: number } {
    return { light: this.source, exposure: 2 ** this.exposure };
  }

  async attach(gpu: Gpu): Promise<Viewport> {
    const { viewport, lighting } = await gpu.get();
    this.viewport = viewport;
    this.lighting = lighting;
    viewport.beforeDraw = () => {
      const camera = this.follow ? viewport.controls.getAzimuthalAngle() : 0;
      const angle = (this.rotation * Math.PI) / 180 + camera;
      for (const scene of this.scenes) scene.environmentRotation.y = angle;
      if (this.studio?.turn(angle)) viewport.invalidate();
    };
    return viewport;
  }

  /** Light and show these scenes; STUDIO is the one around the only scene. */
  async use(scenes: THREE.Scene[], studio: Studio | null = null): Promise<void> {
    this.scenes = scenes;
    this.studio = studio;
    this.show(this.channel);
    await this.relight();
  }

  /** Whether the GT error channel can be chosen. */
  allowErrors(on: boolean): void {
    this.missing = on ? null : "error";
    const button = this.channels.querySelector<HTMLButtonElement>("[data-key=error]");
    if (button) button.disabled = !on;
    if (!on && this.channel === "error") this.show("lit");
  }

  get errors(): boolean {
    return this.channel === "error";
  }

  show(channel: Channel): void {
    this.channel = channel;
    this.setChannel(channel);
    this.name(CHANNELS.find((c) => c.key === channel)!.label);
    for (const scene of this.scenes) applyChannel(scene, channel);
    this.tone();
    this.onChannel?.();
  }

  commands(): Command[] {
    return this.choices
      .filter((c) => c.key !== this.missing)
      .map((c) => ({ label: `Show ${c.label}`, hint: c.title, run: () => this.show(c.key) }));
  }

  key(event: KeyboardEvent): boolean {
    const channel = this.choices[Number(event.key) - 1];
    if (!channel || this.missing === channel.key) return false;
    this.show(channel.key);
    return true;
  }

  private tone(): void {
    this.viewport?.setToneMapping(isLit(this.channel), this.exposure);
  }

  private choose(light: Light): void {
    this.source = light;
    localStorage.setItem(STORED, light);
    void this.relight();
  }

  private async relight(): Promise<void> {
    if (!this.lighting) return;
    const { source } = this;
    this.status.textContent = LIGHTS[source].url ? "Downloading the environment from Poly Haven…" : "";
    try {
      const { studio } = this;
      const keyed = studio !== null && source === "lamps";
      const environment = await this.lighting.get(keyed ? "fill" : source);
      if (source !== this.source || studio !== this.studio) return;
      if (studio) studio.keyed = keyed;
      this.status.textContent = "";
      for (const scene of this.scenes) {
        scene.environment = environment;
        scene.environmentIntensity = LIGHTS[source].intensity;
      }
      this.viewport?.invalidate();
    } catch {
      if (source !== this.source) return;
      this.status.textContent = "Poly Haven could not be reached; showing the built-in room.";
      const room = await this.lighting.get("room");
      if (this.studio) this.studio.keyed = false;
      for (const scene of this.scenes) scene.environment = room;
      this.viewport?.invalidate();
    }
  }

  private slider(
    label: string,
    min: number,
    max: number,
    step: number,
    unit: string,
    set: (v: number) => void,
  ) {
    const text = h("output", null, `0${unit}`);
    const oninput = (e: Event) => {
      const value = Number((e.target as HTMLInputElement).value);
      text.textContent = `${value}${unit}`;
      set(value);
      this.viewport?.invalidate();
    };
    return h(
      "label",
      { class: "field range" },
      h("span", null, label),
      h("input", { type: "range", min, max, step, value: "0", oninput }),
      text,
    );
  }
}
