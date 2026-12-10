// Runs the demo's view functions (docs/app.js) in Node, without a browser, for the selections
// given as JSON in argv[2], and prints what the page would show. tests/test_demo.py compares the
// output with a Python recomputation from the same data files and from results/.
"use strict";
const fs = require("fs");
const path = require("path");

const docs = path.join(__dirname, "..", "docs");
const app = require(path.join(docs, "app.js"));
const load = (f) => JSON.parse(fs.readFileSync(path.join(docs, f), "utf8"));
const cov = load(app.DATA_FILES.coverage);
const prof = load(app.DATA_FILES.profiles);
const sel = JSON.parse(process.argv[2]);

process.stdout.write(
  JSON.stringify({
    files: app.DATA_FILES,
    coverage: sel.coverage.map((s) => app.coverageView(cov, s.method, s.period, s.grouping)),
    profiles: sel.profiles.map((s) => app.profileView(prof, s.township, s.size, s.age)),
  })
);
