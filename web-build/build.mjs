// Builds ../prediction-market-platform.jsx into ../backend/web/app.js, which the
// backend serves. Needed only after changing the page:
//
//     cd web-build && npm install && npm run build
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const at = path => fileURLToPath(new URL(path, import.meta.url));
const page = at("../prediction-market-platform.jsx");
const hash = createHash("sha256").update(readFileSync(page)).digest("hex");

await build({
  stdin: {
    contents: `import { createRoot } from "react-dom/client"; import Page from ${JSON.stringify(page)};
      createRoot(document.getElementById("root")).render(<Page />);`,
    loader: "jsx", resolveDir: at("."),
  },
  nodePaths: [at("node_modules")],
  bundle: true, minify: true, jsx: "automatic", charset: "utf8",
  define: { "process.env.NODE_ENV": '"production"' },
  legalComments: "eof",
  banner: { js: `// Built from prediction-market-platform.jsx, sha256 ${hash}. Do not edit.` },
  outfile: at("../backend/web/app.js"),
});
