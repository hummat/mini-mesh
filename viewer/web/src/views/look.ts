import type * as THREE from "three/webgpu";
import { applyChannel, CHANNELS, type Channel, isLit } from "../render/channels";
import type { Gpu } from "../render/gpu";
import { LIGHTS, type Light, type Lighting } from "../render/lighting";
import type { Studio } from "../render/studio";
import type { Viewport } from "../render/viewport";
import { h, segmented } from "../ui/dom";
import { item, menu } from "../ui/menu";
import type { Command } from "../ui/palette";
import { checkField, field, withDefault } from "../ui/tip";

const STORED = "mm-light";
/** The channels that are one click away; the others are in a menu. */
const FRONT: Channel[] = ["clay", "base", "lit"];
/** How strong the even light beside the key lamp is: dark paint has to stay readable, bare clay is bright itself. */
const FILL = { painted: 1.6, clay: 0.8 };

/** Channel and light controls for scenes of meshes, shared by the Result and Compare views. */
export class Look {
  /** The channels for the toolbar. */
  readonly channels: HTMLElement;
  private readonly more: { el: HTMLElement; say: (text: string) => void };
  readonly light: HTMLElement;
  private readonly choices: (typeof CHANNELS)[number][];
  private readonly setChannel: (channel: Channel) => void;
  /** The side that the lamps shine from is told from this one, the first view's. */
  front = 0;
  private shadows = true;
  private readonly status = h("p", { class: "hint", role: "status" });
  private readonly lamp = checkField(
    "Lamp with shadows",
    withDefault("Adds a lamp that casts a shadow. Turn it off for even light.", "on"),
    h("input", {
      type: "checkbox",
      checked: true,
      onchange: (e: Event) => {
        this.shadows = (e.target as HTMLInputElement).checked;
        void this.relight();
      },
    }),
  );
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
  private follow = false;
  private exposure = 0;
  /** The mesh has no colours of its own. */
  bare = false;

  /** With ERRORS, the GT error channel is among the choices. */
  constructor(online: boolean, errors = false) {
    this.choices = CHANNELS.filter((c) => errors || c.key !== "error");
    const number = (key: Channel) => String(this.choices.findIndex((c) => c.key === key) + 1);
    const front = FRONT.map((key) => ({ ...CHANNELS.find((c) => c.key === key)!, hint: number(key) }));
    const { el, set } = segmented("Channel", front, this.channel, (channel) => this.show(channel));
    this.more = menu(
      "More",
      null,
      () =>
        this.choices
          .filter((c) => !FRONT.includes(c.key))
          .map((c) =>
            item(c.label, () => this.show(c.key), {
              key: number(c.key),
              tip: c.title,
              on: c.key === this.channel,
              disabled: c.key === this.missing,
            }),
          ),
      "Metalness, roughness, normals",
    );
    this.channels = h("div", null, el, this.more.el);
    this.setChannel = (channel) => {
      set(channel);
      const other = !FRONT.includes(channel);
      this.more.say(other ? CHANNELS.find((c) => c.key === channel)!.label : "More");
      this.more.el.toggleAttribute("data-on", other);
    };
    const stored = localStorage.getItem(STORED);
    if (online && stored && stored in LIGHTS) this.source = stored as Light;
    this.light = h(
      "section",
      null,
      online &&
        field(
          "Surroundings",
          withDefault(
            "What lights the model in the app; the file stays as it is. Those from Poly Haven are downloaded.",
            LIGHTS.lamps.label,
          ),
          h(
            "select",
            { onchange: (e: Event) => this.choose((e.target as HTMLSelectElement).value as Light) },
            Object.entries(LIGHTS).map(([key, { label }]) =>
              h("option", { value: key, selected: key === this.source }, label),
            ),
          ),
        ),
      this.slider("Turn", "Turns the light round the model.", -180, 180, 1, "°", (v) => {
        this.rotation = v;
      }),
      this.slider(
        "Brightness",
        "Brightness of the view. One stop more is twice as bright; the file stays as it is.",
        -2,
        2,
        0.1,
        " stops",
        (v) => {
          this.exposure = v;
          this.tone();
        },
      ),
      checkField(
        "Light follows the camera",
        withDefault("Keeps the light on the side that you look from.", "off"),
        h("input", {
          type: "checkbox",
          onchange: (e: Event) => {
            this.follow = (e.target as HTMLInputElement).checked;
            this.viewport?.invalidate();
          },
        }),
      ),
      this.lamp,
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
      const camera = this.follow ? viewport.controls.getAzimuthalAngle() : this.front;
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
    if (!on && this.channel === "error") this.show("lit");
  }

  get errors(): boolean {
    return this.channel === "error";
  }

  show(channel: Channel): void {
    this.channel = channel;
    this.setChannel(channel);
    for (const scene of this.scenes) applyChannel(scene, channel);
    this.fill();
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
      const keyed = studio !== null && source === "lamps" && this.shadows;
      this.lamp.hidden = studio === null || source !== "lamps";
      const environment = await this.lighting.get(keyed ? "fill" : source);
      if (source !== this.source || studio !== this.studio || (keyed && !this.shadows)) return;
      if (studio) studio.keyed = keyed;
      this.status.textContent = "";
      for (const scene of this.scenes) scene.environment = environment;
      this.fill();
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

  private fill(): void {
    const clay = this.channel === "clay" || this.channel === "claynm" || this.bare;
    const intensity = this.studio?.keyed ? FILL[clay ? "clay" : "painted"] : LIGHTS[this.source].intensity;
    for (const scene of this.scenes) scene.environmentIntensity = intensity;
  }

  private slider(
    label: string,
    help: string,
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
    const input = h("input", { type: "range", min, max, step, value: "0", oninput });
    return field(label, withDefault(help, `0${unit}`), input, text);
  }
}
