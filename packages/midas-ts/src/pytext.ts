/** The few text primitives whose JavaScript behaviour differs from Python's. The two runtimes share one
 * memory file, so "is this the same statement?" has to get the same answer in both. */

const WORD = "\\p{L}\\p{N}_";
// Python's str.split()/strip() whitespace. JavaScript's \s lacks the separators \x1c-\x1f and \x85 and
// adds U+FEFF.
const SPACE = "\\t-\\r\\x1c-\\x20\\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const SPACES = new RegExp(`[${SPACE}]+`, "u");
const EDGES = new RegExp(`^[${SPACE}]+|[${SPACE}]+$`, "gu");

/** Compile a Python-flavoured pattern: \w, \d and \b follow Unicode, as in Python's `re`. JavaScript's
 * own \b is ASCII-only and would find a word boundary in the middle of "María". */
export function pyRegExp(source: string, flags = ""): RegExp {
  let inClass = false;
  let out = "";
  for (let i = 0; i < source.length; i++) {
    const c = source[i];
    if (c === "\\") {
      const n = source[++i];
      if (n === "w") out += inClass ? WORD : `[${WORD}]`;
      else if (n === "W") out += `[^${WORD}]`;
      else if (n === "d") out += "\\p{Nd}";
      else if (n === "s") out += inClass ? SPACE : `[${SPACE}]`;
      else if (n === "b") out += `(?:(?<![${WORD}])(?=[${WORD}])|(?<=[${WORD}])(?![${WORD}]))`;
      else out += c + n;
    } else {
      if (c === "[") inClass = true;
      else if (c === "]") inClass = false;
      out += c;
    }
  }
  return new RegExp(out, `${flags}u`);
}

/** `text.split()`: no empty pieces at the edges. */
export function pySplit(text: string): string[] {
  return text.split(SPACES).filter(Boolean);
}

export function pyStrip(text: string): string {
  return text.replace(EDGES, "");
}

/** Whitespace-normalised, on one line. */
export function oneLine(text: string): string {
  return pySplit(text).join(" ");
}

/** Length and slices in code points, so an emoji is one character and is never cut in half. */
export function cpLength(text: string): number {
  let n = 0;
  for (const _ of text) n += 1;
  return n;
}

export function cpSlice(text: string, end: number): string {
  return text.length <= end ? text : [...text].slice(0, end).join("");
}
