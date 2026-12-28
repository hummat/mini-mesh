/** What someone chose or dropped to make a scan of; NAME is that of a dropped folder. */
export interface Chosen {
  files: File[];
  name: string;
}

const under = async (entry: FileSystemEntry): Promise<File[]> => {
  if (entry.isFile) {
    const { promise, resolve, reject } = Promise.withResolvers<File>();
    (entry as FileSystemFileEntry).file(resolve, reject);
    return [await promise];
  }
  const reader = (entry as FileSystemDirectoryEntry).createReader();
  const found: File[] = [];
  for (;;) {
    // a browser hands the entries over in batches
    const { promise, resolve, reject } = Promise.withResolvers<FileSystemEntry[]>();
    reader.readEntries(resolve, reject);
    const batch = await promise;
    if (!batch.length) return found;
    for (const child of batch) if (child.isFile) found.push(...(await under(child)));
  }
};

/** The files of a drop, those at the top of a dropped folder included. Call it in the drop event:
 * what was dropped can be read only then. */
export async function dropped(transfer: DataTransfer): Promise<Chosen> {
  const entries = [...transfer.items].flatMap((item) => item.webkitGetAsEntry() ?? []);
  const name = entries.length === 1 && entries[0].isDirectory ? entries[0].name : "";
  const files = entries.length ? (await Promise.all(entries.map(under))).flat() : [...transfer.files];
  return { files: files.sort((a, b) => a.name.localeCompare(b.name, "en", { numeric: true })), name };
}
