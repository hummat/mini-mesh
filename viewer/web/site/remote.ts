import type { Files, ReadOptions } from "../src/net/files";
import type { Artifact } from "../src/protocol.gen";

/** Reads published models from the address they were uploaded to. */
export class RemoteFiles implements Files {
  private readonly base: string;

  constructor(base: string) {
    this.base = base;
  }

  url(_artifact: Artifact, name: string): string {
    return `${this.base}${encodeURIComponent(name)}`;
  }

  async bytes(artifact: Artifact, name: string, options: ReadOptions = {}): Promise<ArrayBuffer> {
    const { signal, onProgress } = options;
    const response = await fetch(this.url(artifact, name), { signal });
    if (!response.ok) throw new Error(`The server answered ${response.status} for ${name}.`);
    const size = artifact.resources.find((r) => r.name === name)?.size;
    if (!onProgress || !size || !response.body) return response.arrayBuffer();
    let at = 0;
    const counted = response.body.pipeThrough(
      new TransformStream<Uint8Array<ArrayBuffer>, Uint8Array<ArrayBuffer>>({
        transform(part, controller) {
          at += part.length;
          onProgress(Math.min(1, at / size));
          controller.enqueue(part);
        },
      }),
    );
    return new Response(counted).arrayBuffer();
  }

  async text(artifact: Artifact, name: string): Promise<string> {
    return new TextDecoder().decode(await this.bytes(artifact, name));
  }
}
