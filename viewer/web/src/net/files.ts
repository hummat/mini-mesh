import type { ArrayRef, Artifact } from "../protocol.gen";

/** The file behind an artifact changed after it was registered. */
export class SupersededError extends Error {}

/** Reads the files of artifacts, from the web service or from an export's own page. */
export interface Files {
  /** A URL for NAME; LONG asks for a JPEG with that many pixels on its long side, where one can be made. */
  url(artifact: Artifact, name: string, long?: number): string;
  bytes(artifact: Artifact, name: string, options?: ReadOptions): Promise<ArrayBuffer>;
  text(artifact: Artifact, name: string): Promise<string>;
}

export interface ReadOptions {
  signal?: AbortSignal;
  onProgress?: (share: number) => void;
}

export async function json<T>(
  files: Files,
  artifact: Artifact,
  name = artifact.resources[0].name,
): Promise<T> {
  return JSON.parse(await files.text(artifact, name)) as T;
}

export async function floats(files: Files, artifact: Artifact, ref: ArrayRef): Promise<Float32Array> {
  return new Float32Array(await files.bytes(artifact, ref.name));
}

export async function octets(files: Files, artifact: Artifact, ref: ArrayRef): Promise<Uint8Array> {
  return new Uint8Array(await files.bytes(artifact, ref.name));
}

const path = (name: string) => name.split("/").map(encodeURIComponent).join("/");

export class ServedFiles implements Files {
  url(artifact: Artifact, name: string, long?: number): string {
    return `/artifacts/${encodeURIComponent(artifact.id)}/${artifact.rev}/${path(name)}${long ? `?thumb=${long}` : ""}`;
  }

  async bytes(
    artifact: Artifact,
    name: string,
    { signal, onProgress }: ReadOptions = {},
  ): Promise<ArrayBuffer> {
    const response = await fetch(this.url(artifact, name), { signal });
    if (response.status === 410) throw new SupersededError("A later run replaced this file.");
    if (!response.ok) throw new Error(`The server answered ${response.status} for ${name}.`);
    const size = artifact.resources.find((r) => r.name === name)?.size ?? 0;
    if (!onProgress || !size || !response.body) return response.arrayBuffer();
    const out = new Uint8Array(size);
    let at = 0;
    const reader = response.body.getReader();
    for (let part = await reader.read(); !part.done; part = await reader.read()) {
      if (at + part.value.length > size) throw new SupersededError("A later run replaced this file.");
      out.set(part.value, at);
      at += part.value.length;
      onProgress(at / size);
    }
    if (at < size) throw new Error(`The download of ${name} stopped early.`);
    return out.buffer;
  }

  async text(artifact: Artifact, name: string): Promise<string> {
    return new TextDecoder().decode(await this.bytes(artifact, name));
  }
}

/** Files embedded in the page as base64, decoded when they are first asked for. */
export class EmbeddedFiles implements Files {
  private readonly blobs = new Map<string, Uint8Array<ArrayBuffer>>();
  private readonly urls = new Map<string, string>();

  url(artifact: Artifact, name: string): string {
    const id = this.id(artifact, name);
    let url = this.urls.get(id);
    if (!url) {
      url = URL.createObjectURL(new Blob([this.decode(id, name)], { type: mime(name) }));
      this.urls.set(id, url);
      this.blobs.delete(id); // the browser holds it now
    }
    return url;
  }

  async bytes(artifact: Artifact, name: string): Promise<ArrayBuffer> {
    return this.decode(this.id(artifact, name), name).slice().buffer;
  }

  async text(artifact: Artifact, name: string): Promise<string> {
    return new TextDecoder().decode(this.decode(this.id(artifact, name), name));
  }

  private id(artifact: Artifact, name: string): string {
    return `mm-blob:${artifact.id}:${artifact.rev}:${name}`;
  }

  private decode(id: string, name: string): Uint8Array<ArrayBuffer> {
    let bytes = this.blobs.get(id);
    if (!bytes) {
      const text = document.getElementById(id)?.textContent;
      if (text == null) throw new Error(`This export does not include ${name}.`);
      const binary = atob(text.trim());
      bytes = Uint8Array.from({ length: binary.length }, (_, i) => binary.charCodeAt(i));
      this.blobs.set(id, bytes);
    }
    return bytes;
  }
}

function mime(name: string): string {
  const suffix = name.slice(name.lastIndexOf(".") + 1).toLowerCase();
  const types: Record<string, string> = {
    jpg: "image/jpeg",
    jpeg: "image/jpeg",
    png: "image/png",
    webp: "image/webp",
  };
  return types[suffix] ?? "application/octet-stream";
}
