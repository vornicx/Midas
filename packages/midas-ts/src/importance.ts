/** No-LLM per-turn importance scoring, a port of `midas/importance.py` (English and Spanish).
 * contentImportance: content-word density + specifics (digits, proper-noun-likes) with an
 * anti-backchannel floor. structuralImportance adds assertion-vs-question structure. */
import { cpLength, pyRegExp, pySplit, pyStrip } from "./pytext.js";

const STOP = new Set(
  `
  the a an and or but in on at to for of with by is are was were be been being have has had do does did
  will would could should may might must can we our us it its this that these those i you he she they them
  my your his her their me him so just yeah yes no ok okay haha lol hey hi oh well really very too also
  then than as if not what when how why who about from up out get got like good nice cool thanks thank
  please sure
  para pero como esto esta este estos estas está están desde hasta sobre entre cuando donde dónde porque
  también tambien vale bueno bien gracias favor jaja jajaja hola claro genial perfecto todo nada algo muy
  más ella ellos nosotros tiene hace hacer puede puedes sería
`
    .trim()
    .split(/\s+/),
);
const LETTER = "\\p{L}\\p{Nl}\\p{No}";
const WORD = new RegExp(`^[${LETTER}][${LETTER}'-]*$`, "u"); // any alphabet: "producción" is a word too
const HAS_DIGIT = /\p{Nd}/u;
const SENT_END = /[.!?]$/;
const PUNCT = /^[.,;:!?"'()[\]]+|[.,;:!?"'()[\]]+$/g;
const CAPITALISED = /^\p{Lu}\p{L}*$/u;

export type ImportanceScorer = (text: string) => number;

export function contentImportance(text: string): number {
  text = pyStrip(text ?? "");
  if (!text) return 1;
  const tokens = pySplit(text);

  const content = new Set<string>();
  let nDigit = 0;
  let nProper = 0;
  let prevEndsSentence = true; // the first token starts a sentence, so its capital says nothing
  for (const w of tokens) {
    const core = w.replace(PUNCT, "");
    const lower = core.toLowerCase();
    if (WORD.test(core) && cpLength(core) > 3 && !STOP.has(lower)) content.add(lower);
    if (HAS_DIGIT.test(w)) nDigit += 1;
    if (!prevEndsSentence && cpLength(core) > 2 && CAPITALISED.test(core) && !STOP.has(lower)) nProper += 1;
    prevEndsSentence = SENT_END.test(w);
  }
  const nContent = content.size;

  // A short turn with no specifics is filler ("haha yeah sounds good").
  if (tokens.length <= 4 && nDigit === 0 && nProper === 0 && nContent <= 1) return 1;

  let score = 1;
  if (nContent >= 3) score += 1;
  if (nContent >= 7) score += 1;
  if (nDigit >= 1) score += 1;
  if (nProper >= 1) score += 1;
  return Math.max(1, Math.min(5, score));
}

const FIRST_PERSON = pyRegExp(
  String.raw`\b(i'?m|i\s+am|my|mine|i\s+have|i'?ve|i\s+(?:prefer|like|love|hate|need|use|own|drive|speak|` +
  String.raw`work|live)|i\s+was\s+born|` +
  String.raw`soy|tengo|prefiero|me\s+(?:gusta|llamo|encanta|molesta)|necesito|vivo|trabajo\s+(?:en|de|con)|` +
  String.raw`mis?\s+\w{3,}|nac[ií]\s+en)\b`,
  "i",
);
const DURABLE = pyRegExp(
  String.raw`\b(prefer|allergic|favou?rite|deadline|due|born|named|called|decided|always|never|must|` +
  String.raw`require|policy|rule|` +
  String.raw`al[eé]rgic[oa]|favorit[oa]|fecha\s+l[ií]mite|plazo|decidido|decidimos|decisi[oó]n|siempre|nunca|` +
  String.raw`jam[aá]s|obligatorio|pol[ií]tica|regla|norma|prohibido)\b`,
  "i",
);
const COPULA = pyRegExp(
  String.raw`\b(is|are|was|were|named|called|es|son|era|eran|fue|est[aá]|est[aá]n|se\s+llaman?)\b`,
  "i",
);
const META = pyRegExp(
  String.raw`\b(let'?s|let\s+me|can\s+you|could\s+you|should\s+we|shall\s+we|please|thanks|thank\s+you|` +
  String.raw`sounds?\s+good|got\s+it|no\s+problem|por\s+favor|gracias|vamos\s+a|puedes|podr[ií]as|` +
  String.raw`de\s+acuerdo|sin\s+problema)\b`,
  "i",
);

function isQuestion(text: string): boolean {
  return text.endsWith("?") || text.startsWith("¿");
}

export function structuralImportance(text: string): number {
  text = pyStrip(text ?? "");
  const question = isQuestion(text);
  let boost = 0;
  if (FIRST_PERSON.test(text)) boost += 1; // a fact about the user
  if (DURABLE.test(text)) boost += 1; // preference / constraint / deadline markers
  if (!question && COPULA.test(text)) boost += 1; // a declarative assertion
  const penalty = question || (boost === 0 && META.test(text)) ? 1 : 0;
  return Math.max(1, Math.min(5, contentImportance(text) + Math.min(boost, 2) - penalty));
}

// Cues that mark a turn as a durable directive ("from now on reply in Spanish"): memory that applies to
// every later turn, so it is pinned into context whatever the query is about.
const STANDING = pyRegExp(
  String.raw`\b(from now on|going forward|in the future|for (?:all )?future|by default|` +
  String.raw`every time you|whenever you|make sure (?:to|you)|remember to|don'?t forget to|` +
  String.raw`always (?:use|format|include|write|respond|reply|show|add|keep|put|start|end|answer|call)|` +
  String.raw`never (?:use|include|show|add|put|write|mention)|` +
  String.raw`i (?:want|need|expect) you to (?:always|never|use|include)|you (?:should|must) always|` +
  String.raw`(?:a partir de|de|desde) ahora(?: en adelante)?|en (?:el futuro|adelante)|por defecto|` +
  String.raw`cada vez que|recuerda (?:que|usar|poner|incluir)|no (?:te )?olvides|aseg[uú]rate de|` +
  String.raw`siempre (?:usa|responde|contesta|escribe|incluye|pon|a[ñn]ade|muestra|empieza|termina|formatea)|` +
  String.raw`(?:usa|responde|contesta|escribe|incluye|pon|a[ñn]ade) siempre|` +
  String.raw`nunca (?:uses|respondas|incluyas|pongas|a[ñn]adas|escribas|muestres|menciones)|` +
  String.raw`(?:quiero|necesito) que siempre)\b`,
  "i",
);

/** Whether a turn is a standing directive. Questions never are, and assistant-voiced turns are advice. */
export function isStandingInstruction(text: string): boolean {
  text = pyStrip(text ?? "");
  if (!text || isQuestion(text)) return false;
  const lower = text.toLowerCase();
  if (lower.startsWith("assistant:") || lower.startsWith("system:")) return false;
  return STANDING.test(text);
}
