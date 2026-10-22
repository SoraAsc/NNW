import type { EmscriptenModuleLike } from "./wasm.js";

export type CheckpointSource = string | Uint8Array | ArrayBuffer;

interface HostFiles {
  readFileSync(path: string): Uint8Array;
  writeFileSync(path: string, data: Uint8Array): void;
}

/** Adapts native file serialization to host files and in-memory checkpoints. */
export class WasmFiles {
  private nextFile = 0;

  constructor(
    private readonly module: EmscriptenModuleLike,
    private readonly host?: HostFiles,
  ) {}

  static async create(module: EmscriptenModuleLike): Promise<WasmFiles> {
    const isNode = typeof process !== "undefined" && !!process.versions?.node;
    const moduleName = "node:fs";
    const host: HostFiles | undefined = isNode
      ? await import(/* @vite-ignore */ moduleName)
      : undefined;
    return new WasmFiles(module, host);
  }

  save(path: string, write: (nativePath: string) => void): void {
    this.validatePath(path);
    if (this.host) {
      this.host.writeFileSync(path, this.serialize(write));
    } else {
      write(path);
    }
  }

  serialize(write: (nativePath: string) => void): Uint8Array {
    return this.withTemporaryFile((path) => {
      write(path);
      return this.module.FS.readFile(path).slice();
    });
  }

  load<T>(source: CheckpointSource, read: (nativePath: string) => T): T {
    if (typeof source === "string") {
      this.validatePath(source);
      if (!this.host) return read(source);
      source = this.host.readFileSync(source);
    }
    const bytes = source instanceof Uint8Array ? source : new Uint8Array(source);
    return this.withTemporaryFile((path) => {
      this.module.FS.writeFile(path, bytes);
      return read(path);
    });
  }

  private withTemporaryFile<T>(use: (path: string) => T): T {
    let path: string;
    do {
      path = `/nnw-checkpoint-${this.nextFile++}.tmp`;
    } while (this.module.FS.analyzePath(path).exists);
    try {
      return use(path);
    } finally {
      if (this.module.FS.analyzePath(path).exists) this.module.FS.unlink(path);
    }
  }

  private validatePath(path: string): void {
    if (!path || path.includes("\0")) throw new Error("A non-empty file path without null characters is required");
  }
}
