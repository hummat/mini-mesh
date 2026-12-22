import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

const OUT = "../backend/mini_mesh_viewer/static";

// Two builds share one output directory: the app the web service serves (index.html + assets/) and the
// one-file template that exports fill with data (export.html, `--mode static`).
export default defineConfig(({ mode }) => {
  const single = mode === "static";
  return {
    base: "./",
    plugins: single ? [viteSingleFile({ removeViteModuleLoader: true })] : [],
    publicDir: single ? false : "public",
    build: {
      license: single ? false : { fileName: "licenses.md" },
      target: "es2023",
      outDir: OUT,
      emptyOutDir: !single,
      chunkSizeWarningLimit: 8000,
      rollupOptions: { input: single ? "export.html" : "index.html" },
    },
    server: {
      proxy: Object.fromEntries(
        ["/api", "/artifacts"].map((path) => [
          path,
          { target: "http://127.0.0.1:8008", changeOrigin: true, ws: true },
        ]),
      ),
    },
    test: { include: ["tests/unit/**/*.test.ts"] },
  };
});
