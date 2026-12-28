/** Embeddings — the offline `HashingEmbedder` is a byte-for-byte port of the Python one
 * (same md5 token hashing, same sign/index math), so a TypeScript process produces the SAME
 * vectors as a Python process and both can share one on-disk store semantically.
 * `LocalEmbedder` adds local ONNX semantic embeddings via @huggingface/transformers (optional —
 * install it separately; everything degrades to the hashing embedder without it). */
import { createHash } from "node:crypto";

import { cpLength, cpSlice } from "./pytext.js";

const WORD = /[\p{L}\p{N}_]+/gu;

export function tokenize(text: string): string[] {
  const out: string[] = [];
  for (const m of text.toLowerCase().matchAll(WORD)) {
    if (cpLength(m[0]) > 2) out.push(m[0]);
  }
  return out;
}

export interface Embedder {
  dim: number;
  /** Recall noise floor: hits below it are dropped unless the caller sets its own. Default 0. */
  minRelevance?: number;
  /** May be sync (HashingEmbedder) or async (LocalEmbedder) — callers `await` either. */
  embed(text: string): Float32Array | Promise<Float32Array>;
  embedMany(texts: string[]): Float32Array[] | Promise<Float32Array[]>;
  /** A question, which some models expect to be marked as one. Without it, questions are like any text. */
  embedQuery?(text: string): Float32Array | Promise<Float32Array>;
}

export async function embedQuery(embedder: Embedder, text: string): Promise<Float32Array> {
  return embedder.embedQuery ? embedder.embedQuery(text) : embedder.embed(text);
}

export function l2Normalize(vec: Float32Array): Float32Array {
  let norm = 0;
  for (const v of vec) norm += v * v;
  norm = Math.sqrt(norm);
  if (norm === 0) return vec;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  return out;
}

/** Cosine similarity of L2-normalised vectors, clamped to [-1, 1]. Vectors of different widths come from
 * different models and are not comparable, so they score 0. */
export function cosine(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length) return 0;
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return Math.max(-1, Math.min(1, s));
}

export class HashingEmbedder implements Embedder {
  readonly dim: number;
  // Cosine is ~0 when two texts share no token, so a hit below this matched nothing.
  readonly minRelevance = 0.1;

  constructor(dim = 256) {
    this.dim = dim;
  }

  embed(text: string): Float32Array {
    const vec = new Float64Array(this.dim);
    for (const tok of tokenize(text)) {
      const digest = createHash("md5").update(tok, "utf8").digest();
      const h = digest.readBigUInt64BE(0); // == Python int.from_bytes(digest[:8], "big")
      const idx = Number(h % BigInt(this.dim));
      const sign = (h >> 8n) & 1n ? 1.0 : -1.0;
      vec[idx] += sign;
    }
    // Normalize in float64 BEFORE casting to float32 — the same order Python uses, so the two
    // implementations produce bit-comparable vectors.
    let norm = 0;
    for (const v of vec) norm += v * v;
    norm = Math.sqrt(norm);
    if (norm > 0) for (let i = 0; i < vec.length; i++) vec[i] /= norm;
    return Float32Array.from(vec);
  }

  embedMany(texts: string[]): Float32Array[] {
    return texts.map((t) => this.embed(t));
  }
}

// The same models under the names transformers.js publishes them, so one MIDAS_MCP_EMBEDDER value selects
// the same vectors in the Python server and in this one.
const MODELS: Record<string, string> = {
  "sentence-transformers/paraphrase-multilingual-minilm-l12-v2": "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
  "sentence-transformers/all-minilm-l6-v2": "Xenova/all-MiniLM-L6-v2",
  "baai/bge-small-en-v1.5": "Xenova/bge-small-en-v1.5",
  "baai/bge-base-en-v1.5": "Xenova/bge-base-en-v1.5",
  "baai/bge-large-en-v1.5": "Xenova/bge-large-en-v1.5",
};
export const DEFAULT_LOCAL_MODEL = "Snowflake/snowflake-arctic-embed-m-v2.0";
/** How a model wants to be used, where it is not the usual way. The default keeps 760 of its 768
 * dimensions so that its vectors cannot be mistaken for bge's (see midas/embeddings.py). */
const SPECS: Record<string, { dim: number; queryPrefix: string }> = {
  [DEFAULT_LOCAL_MODEL]: { dim: 760, queryPrefix: "query: " },
};
/** What `local` and `multilingual` meant before 1.2, by vector width. A store keeps the model it was
 * written with until `midas reindex`. */
const FORMER: Record<string, [number, string]> = {
  local: [768, "Xenova/bge-base-en-v1.5"],
  multilingual: [384, "Xenova/paraphrase-multilingual-MiniLM-L12-v2"],
};

/** The model a MIDAS_MCP_EMBEDDER value names, for a store holding vectors of these widths. Anything that
 * is not a known name or an `org/model` id means the default, as in Python. */
export function resolveModel(choice: string, widths: ReadonlySet<number> = new Set()): string {
  const named = MODELS[choice.toLowerCase()] ?? (choice.includes("/") ? choice : null);
  if (named) return named;
  const [width, former] = FORMER[choice.toLowerCase()] ?? FORMER.local;
  return widths.has(width) && !widths.has(SPECS[DEFAULT_LOCAL_MODEL].dim) ? former : DEFAULT_LOCAL_MODEL;
}

type Extractor = (text: string, opts: object) => Promise<{ data: ArrayLike<number>; dims: number[] }>;

/** Local semantic embeddings over ONNX (no API key; nothing leaves the machine after the one-time model
 * download). Backed by `@huggingface/transformers`, which is NOT a dependency of this package: install it
 * next to it to enable `MIDAS_MCP_EMBEDDER=local`. The default is the model the Python package uses, so
 * both can share a store. Vectors are model-specific: use one model per store. */
export class LocalEmbedder implements Embedder {
  private constructor(
    private readonly extractor: Extractor,
    private readonly pooling: "cls" | "mean",
    readonly dim: number,
    readonly model: string,
    private readonly queryPrefix: string,
  ) {}

  static async create(model: string = DEFAULT_LOCAL_MODEL, opts: { threads?: number } = {}): Promise<LocalEmbedder> {
    model = resolveModel(model);
    let transformers: { pipeline: (task: string, model: string, opts?: object) => Promise<unknown> };
    try {
      const spec = "@huggingface/transformers"; // variable specifier: optional dep, tsc must not resolve it
      transformers = await import(spec);
    } catch {
      throw new Error(
        "semantic embeddings need the optional `@huggingface/transformers` package, installed next to " +
          "midas-memory-mcp: `npm i -g midas-memory-mcp @huggingface/transformers`",
      );
    }
    const extractor = (await transformers.pipeline("feature-extraction", model, {
      dtype: "q8", // about a quarter of the download; cosine to the full-precision vectors is ~0.99
      ...(opts.threads ? { session_options: { intraOpNumThreads: opts.threads } } : {}),
    })) as Extractor;
    // BGE-style retrieval models read the [CLS] token; sentence-transformers models average all tokens.
    const pooling = /bge|arctic-embed|mxbai/i.test(model) ? "cls" : "mean";
    const probe = await extractor("dimension probe", { pooling, normalize: true });
    const usage = SPECS[model] ?? { dim: probe.dims[probe.dims.length - 1], queryPrefix: "" };
    return new LocalEmbedder(extractor, pooling, usage.dim, model, usage.queryPrefix);
  }

  async embed(text: string): Promise<Float32Array> {
    // The same cap as Python, so long memories get the same vector in both runtimes.
    const out = await this.extractor(cpSlice(text, 2000), { pooling: this.pooling, normalize: true });
    const vec = Float32Array.from(out.data);
    return vec.length === this.dim ? vec : l2Normalize(vec.slice(0, this.dim));
  }

  embedQuery(text: string): Promise<Float32Array> {
    return this.embed(this.queryPrefix + text);
  }

  async embedMany(texts: string[]): Promise<Float32Array[]> {
    const out: Float32Array[] = [];
    for (const t of texts) out.push(await this.embed(t));
    return out;
  }
}
