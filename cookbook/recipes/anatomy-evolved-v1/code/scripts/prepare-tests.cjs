// SPDX-License-Identifier: MIT
// tsconfig.test.json emits CommonJS into an otherwise ESM package.
const { writeFileSync } = require("node:fs");
const { join } = require("node:path");
writeFileSync(join(__dirname, "../dist-test/package.json"), '{"type":"commonjs"}\n');
