// SPDX-License-Identifier: MIT
const { readdirSync, readFileSync } = require("node:fs");
const { join } = require("node:path");
const { assertDoctrineCompliance, BANNED_TOKENS } = require("../dist-test/src/carlota-jo-doctrine-guard.js");
const { throws, ok } = require("node:assert/strict");

const root = join(__dirname, "../src");
const files = readdirSync(root, { recursive: true }).filter(
  name => name.endsWith(".ts") && name !== "carlota-jo-doctrine-guard.ts"
);
ok(files.length > 0, "No TypeScript source files");
ok(BANNED_TOKENS.length > 0, "The guard must define prohibited terms");
for (const token of BANNED_TOKENS) {
  throws(() => assertDoctrineCompliance(token), /DOCTRINE VIOLATION/);
}
for (const name of files) {
  assertDoctrineCompliance(readFileSync(join(root, name), "utf8"), name);
}
console.log(`Checked ${files.length} recipe source files and ${BANNED_TOKENS.length} negative controls.`);
