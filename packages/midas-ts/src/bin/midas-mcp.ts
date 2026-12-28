#!/usr/bin/env node
const [major, minor] = process.versions.node.split(".").map(Number);
if (major < 22 || (major === 22 && minor < 13)) {
  console.error(`[midas-mcp-ts] Node ${process.versions.node} is too old: this server needs Node 22.13 or newer`);
  process.exit(1);
}

try {
  // Imported after the check: older versions have no usable node:sqlite and would fail on the import.
  const { main } = await import("../mcp.js");
  await main();
} catch (err) {
  console.error(`[midas-mcp-ts] ${(err as Error).message}`);
  process.exit(1);
}

export {};
