/** Deterministic text gates for the decisions embedding similarity cannot make on its own. A 1:1 port of
 * `midas/textmatch.py`; `test/textmatch.test.mjs` pins it to the Python results.
 *
 * Cosine similarity says two sentences are about related things. It does not say that one *replaces* the
 * other, that they *say the same*, or that an approval for one action *covers* another:
 *
 *   revises(new, old)         does `new` give a new value for the very thing `old` describes?
 *   restates(new, old)        does `new` add nothing that `old` does not already say?
 *   uncoveredTerms(act, ok)   which words of a proposed action does a confirmation fail to mention?
 *
 * All three are word comparisons with no LLM, in English and Spanish. They prefer the safe error: a missed
 * revision leaves two live beliefs (which `memoryConflicts` can surface), while a wrong one silently hides
 * a true fact. */
import { cpLength, oneLine, pyRegExp } from "./pytext.js";

const TOKEN = pyRegExp(String.raw`\w+`, "g");
const NUMBER = pyRegExp(String.raw`\d+(?:[.,:]\d+)*`, "g");
const DIGIT = /\p{Nd}/u;
const UPPER = /^\p{Lu}/u;
const SENTENCE_BREAK = pyRegExp(String.raw`(?<=[.!?:])\s+`);

const findAll = (re: RegExp, text: string): string[] => text.match(re) ?? [];
const wordSet = (list: string): Set<string> => new Set(list.trim().split(/\s+/));

const combining = new Map<string, boolean>();
/** Python's `unicodedata.combining(c) != 0`. JavaScript does not expose the combining class, but
 * normalisation reorders marks by it, so any mark that moves past a known one has a non-zero class. */
function isCombining(c: string): boolean {
  let known = combining.get(c);
  if (known === undefined) {
    known =
      c === "\u0334" ||
      (c + "\u0334").normalize("NFD").startsWith("\u0334") ||
      !("\u0345" + c).normalize("NFD").startsWith("\u0345");
    combining.set(c, known);
  }
  return known;
}

/** Lowercase, without accents and with plain apostrophes, so "Producción" equals "produccion". */
export function fold(text: string): string {
  return text
    .replaceAll("\u2019", "'")
    .normalize("NFKD")
    .replace(/\p{M}/gu, (c) => (isCombining(c) ? "" : c))
    .toLowerCase();
}

// Glue words, English then Spanish.
const STOP = wordSet(`
  an the and or but if so as at by for from in into of on onto off out over per to up via with within is
  are was were be been being am do does did done has have had will would could should may might must can
  shall it its this that these those there here we our us you your he him his she her they them their me
  my mine who whom which what when where why how all also just only very too then than about re ve ll el
  la los las un una unos unas de del al en con por para sin sobre entre y e o u ni que como cuando donde
  quien es son era eran fue fueron ser esta estan estaba estar ha han he hemos hay se su sus lo le les nos
  mi mis tu tus nuestro nuestra este estos estas ese esa eso esos muy mas pero si
`);
// Words that announce a change or frame a note. They are not part of the belief itself.
const FRAMING = wordSet(`
  actually instead now currently update updated new again anymore longer still recap reminder heads
  decision note observed change changed moved move switched switch replaced replace renamed rename taken
  take took handed postponed delayed rescheduled scheduled used ahora actualmente ya nuevo nueva nuevos
  nuevas actualizacion actualizado cambio cambiado cambiamos movido mudado sustituido reemplazado
  recordatorio nota realidad aplazado retrasado
`);
// Subjects and verbs so generic that sharing them does not mean two facts share a slot.
const GENERIC = wordSet(`
  user team project use using has have like love prefer need want support named called usuario equipo
  proyecto usa usar usamos tiene tener gusta prefiere prefiero necesita quiere soporta llama llamado
`);
const DATES = wordSet(`
  january february march april june july august september october november december jan feb mar apr jun
  jul aug sep sept oct nov dec monday tuesday wednesday thursday friday saturday sunday weekend today
  tomorrow tonight enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre
  diciembre lunes martes miercoles jueves viernes sabado domingo hoy manana
`);

// A cue that states a change outright, versus words that merely tend to accompany one.
const STRONG_CUE = pyRegExp(
  String.raw`\b(instead|no longer|not anymore|anymore|(?:has |have |was |were |been )?(?:re)?(?:moved|scheduled) (?:to|from)|` +
  String.raw`(?:has|have|been) moved|switched|migrated|replaced|renamed|rescheduled|postponed|delayed|cancell?ed|` +
  String.raw`taken? over|took over|handed over|stepped down|resigned|changed (?:to|from)|` +
  String.raw`ya no|en vez de|en lugar de|` +
  String.raw`(?:se )?(?:ha|han|hemos|fue) (?:movido|mudado|cambiado|pasado|migrado|aplazado|retrasado|sustituido|` +
  String.raw`reemplazado|cancelado)|cambiamos|migramos|pasamos a|sustituye a|reemplaza a)\b`,
);
const WEAK_CUE = pyRegExp(
  String.raw`\b(actually|now|currently|updated?|new|change|ahora|actualmente|actualizacion|nuev[oa]s?|en realidad)\b`,
);
// Standing rules accumulate: "never drop users" and "never drop orders" are two rules, not a revision.
const DIRECTIVE = pyRegExp(
  String.raw`\b(never|always|must|do not|don't|cannot|can't|forbidden|avoid|nunca|jamas|siempre|prohibido|evita|` +
  String.raw`no (?:se )?(?:debe|debes|puede|puedes|hay que|borrar|usar|desplegar|tocar|subir|ejecutar))\b`,
);
const NEGATION = pyRegExp(
  String.raw`\b(not|no|never|without|stop|stopped|revoked?|denied|refused|rejected|forbidden|cannot|` +
  String.raw`nunca|jamas|tampoco|sin|prohibido|deneg(?:o|ado|ada)|rechaz(?:o|ado|ada)|revoc(?:o|ado|ada))\b|n't\b`,
);
// "PR 12", "step 3", "lote 45": here the number names the subject, it is not a value that changed.
const IDENTIFIER = pyRegExp(
  String.raw`#\s*\d+|\b(?:pr|mr|issue|ticket|bug|step|sprint|phase|task|case|test|item|order|invoice|batch|lot|` +
  String.raw`milestone|chapter|commit|build|room|number|no|incidencia|paso|fase|tarea|caso|pedido|factura|lote|` +
  String.raw`palet|albaran|expediente|numero|capitulo)\s*#?\s*[\w-]*\d[\w-]*`,
  "g",
);
// A note of something that happened. Events pile up; a later one does not undo an earlier one.
const EVENT = pyRegExp(
  String.raw`^\W*(?:(?:i|we|user|he|hemos|se ha|se han) )?(?:just |already )?` +
  String.raw`(?:fixed|added|merged|deployed|released|shipped|finished|completed|created|removed|deleted|tested|ran|` +
  String.raw`implemented|refactored|reviewed|closed|opened|sent|published|installed|investigated|reverted|` +
  String.raw`arreglad[oa]|anadid[oa]|fusionad[oa]|desplegad[oa]|publicad[oa]|terminad[oa]|completad[oa]|cread[oa]|` +
  String.raw`eliminad[oa]|borrad[oa]|probad[oa]|implementad[oa]|revisad[oa]|cerrad[oa]|enviad[oa]|corregid[oa])\b`,
);
const PREDICATE = pyRegExp(String.raw`\b(?:is|are|es|son) (\w+)[.!]?\s*$`);

/** A light suffix strip: just enough for deploy/deploys/deploying/deployed to meet. */
function stem(word: string): string {
  if (cpLength(word) <= 3 || DIGIT.test(word)) return word;
  for (const suffix of ["ing", "ied", "ies", "ed", "es", "s"]) {
    if (word.endsWith(suffix) && cpLength(word) - suffix.length >= 3) {
      if (suffix === "s" && word.endsWith("ss")) break;
      word = word.slice(0, -suffix.length) + (suffix === "ied" || suffix === "ies" ? "y" : "");
      if ((suffix === "ing" || suffix === "ed") && cpLength(word) > 3) {
        const chars = [...word];
        const last = chars[chars.length - 1];
        if (last === chars[chars.length - 2] && !"ls".includes(last)) word = chars.slice(0, -1).join("");
      }
      break;
    }
  }
  return cpLength(word) > 3 && word.endsWith("e") ? word.slice(0, -1) : word;
}

const STOP_STEMS = new Set([...STOP, ...[...STOP].filter((w) => w.length > 4).map(stem)]);
const FRAMING_STEMS = new Set([...FRAMING, ...[...FRAMING].map(stem)]);
const GENERIC_STEMS = new Set([...GENERIC, ...[...GENERIC].map(stem)]);

/** Content-word stems in order. Keeps short names and codes ("Go", "v2", "C"): dropping them made
 * "port 80" and "port 22" look identical. */
export function words(text: string): string[] {
  const out: string[] = [];
  for (const raw of findAll(TOKEN, fold(text))) {
    if (STOP.has(raw) || (raw.length === 1 && "aeiostuynm".includes(raw))) continue;
    const s = stem(raw);
    if (!STOP_STEMS.has(s)) out.push(s);
  }
  return out;
}

/** Subject/predicate words in order plus the date and number values, without framing or generic words. */
function split(text: string): [string[], Set<string>] {
  const core: string[] = [];
  const values = new Set(findAll(NUMBER, text));
  for (const word of words(text)) {
    if (DATES.has(word) || /^\p{Nd}/u.test(word)) values.add(word); // 90, 2am, 200ms
    else if (!FRAMING_STEMS.has(word) && !GENERIC_STEMS.has(word)) core.push(word);
  }
  return [core, values];
}

/** Capitalised names that do not open a sentence, folded. */
function namedInside(text: string): Set<string> {
  const names = new Set<string>();
  for (const sentence of text.split(SENTENCE_BREAK)) {
    for (const raw of findAll(TOKEN, sentence).slice(1)) {
      if (cpLength(raw) <= 2 || !UPPER.test(raw)) continue;
      const name = stem(fold(raw));
      if (!DATES.has(name)) names.add(name);
    }
  }
  return names;
}

const meets = <T>(a: Iterable<T>, b: Set<T>): boolean => {
  for (const x of a) if (b.has(x)) return true;
  return false;
};
const common = <T>(a: Set<T>, b: Set<T>): Set<T> => new Set([...a].filter((x) => b.has(x)));
const without = <T>(a: Set<T>, b: Set<T>): Set<T> => new Set([...a].filter((x) => !b.has(x)));
const sameSet = <T>(a: Set<T>, b: Set<T>): boolean => a.size === b.size && [...a].every((x) => b.has(x));
const sameList = <T>(a: T[], b: T[]): boolean => a.length === b.length && a.every((x, i) => x === b[i]);

/** Whether `next` states a new value for the same thing `old` describes.
 *
 * Both must be about the same subject, and what differs must be small: a value, not a topic. An explicit
 * statement of change ("moved to", "no longer", "ya no") relaxes the second condition. */
export function revises(next: string, old: string): boolean {
  const folded = fold(next);
  const foldedOld = fold(old);
  const ids = findAll(IDENTIFIER, folded);
  const oldIds = new Set(findAll(IDENTIFIER, foldedOld));
  if (ids.length && oldIds.size && !meets(ids, oldIds)) return false;
  if (EVENT.test(folded) && EVENT.test(foldedOld)) return false;
  const strong = STRONG_CUE.test(folded);
  const weak = strong || WEAK_CUE.test(folded);
  const [a, newValues] = split(next);
  const [b, oldValues] = split(old);
  const newWords = new Set(a);
  const oldWords = new Set(b);
  const valuesChanged = newValues.size > 0 && oldValues.size > 0 && !sameSet(newValues, oldValues);
  if (!strong && DIRECTIVE.test(folded) && DIRECTIVE.test(foldedOld)) {
    // Two directives can disagree on a number ("log lines must stay under 80/100"), nothing else.
    return a.length > 0 && sameSet(newWords, oldWords) && valuesChanged;
  }

  const shared = common(newWords, oldWords);
  if (!shared.size) return false;
  const added = without(newWords, oldWords);
  let removed = without(oldWords, newWords);

  // "Launch for Apollo is May 3" / "Launch for Artemis is June 9": dated or numbered claims that each
  // name their own subject.
  if (newValues.size && oldValues.size && meets(namedInside(next), added) && meets(namedInside(old), removed)) {
    return false;
  }

  if (strong) {
    // "my main programming language is python": a one-word predicate is the replaced value itself.
    const value = PREDICATE.exec(foldedOld);
    if (value && removed.size > 1) removed = without(removed, new Set([stem(value[1])]));
    const anchored = oldWords.has(a[0]) || newWords.has(b[0]);
    const overlap = shared.size / Math.min(newWords.size, oldWords.size);
    return (anchored || overlap >= 0.5) && removed.size <= Math.max(1, Math.floor(oldWords.size / 3));
  }

  // Without an outright statement of change, a value must be replaced by a value of the same type.
  const opensSame = oldWords.has(a[0]) && newWords.has(b[0]);
  const onlySubjectDropped =
    weak && (added.size > 0 || valuesChanged) && removed.size === 1 && removed.has(b[0]) && shared.size >= 2;
  if (!opensSame && !onlySubjectDropped) return false;
  if (newValues.size > 0 !== oldValues.size > 0) return false;
  if (valuesChanged) return !(added.size && removed.size) && added.size <= 1 && removed.size <= 1;
  if (!(added.size === 1 || (weak && added.size === 2)) || removed.size !== 1) return false;
  return weak || shared.size >= 2;
}

function negated(text: string): boolean {
  return NEGATION.test(fold(text));
}

/** Whether `next` adds nothing to `old`: same values, same polarity, no word `old` lacks. With `exact`
 * neither side may add anything, the bar for treating them as one statement. */
export function restates(next: string, old: string, opts: { exact?: boolean } = {}): boolean {
  if (oneLine(next).toLowerCase() === oneLine(old).toLowerCase()) return true;
  if (negated(next) !== negated(old) || STRONG_CUE.test(fold(next))) return false;
  const newAll = comparable(next);
  const oldAll = comparable(old);
  if (!newAll.length || !sameSet(new Set(findAll(NUMBER, next)), new Set(findAll(NUMBER, old)))) return false;
  const newSet = new Set(newAll);
  const oldSet = new Set(oldAll);
  if (newAll.some((w) => !oldSet.has(w)) || (opts.exact && oldAll.some((w) => !newSet.has(w)))) return false;
  // "Alice reports to Bob" / "Bob reports to Alice" share every word and mean the opposite.
  const shared = common(names(next), names(old));
  return shared.size < 2 || sameList(newAll.filter((w) => shared.has(w)), oldAll.filter((w) => shared.has(w)));
}

/** Index keys for finding restatements without comparing every pair: whatever `restates(copy, text)` accepts
 * has the first of its own keys among the keys of `text`. */
export function restatementKeys(text: string): string[] {
  return [...comparable(text), `=${oneLine(text).toLowerCase()}`];
}

export type Disagreement = "numeric" | "negation" | "value";

const NEGATION_FRAME = wordSet("longer no not never nunca stop don doesn isn does");

/** How two statements about one thing contradict each other, or null. Symmetric: unlike `revises` it does
 * not matter which came first. */
export function disagreement(a: string, b: string): Disagreement | null {
  if (restates(a, b) || restates(b, a)) return null;
  const left = new Set(comparable(a));
  const right = new Set(comparable(b));
  const opposed = negated(a) !== negated(b);
  if (opposed && meets(left, right)) {
    // Same claim, one side negated. Words beyond that mean it is a different claim.
    const extra = [...without(left, right), ...without(right, left)].filter((w) => !NEGATION_FRAME.has(w));
    if (extra.length <= 1) return "negation";
  }
  if (!revises(a, b) && !revises(b, a)) return null;
  const va = split(a)[1];
  const vb = split(b)[1];
  if (va.size && vb.size && !sameSet(va, vb)) return "numeric";
  return opposed ? "negation" : "value";
}

function comparable(text: string): string[] {
  return [...new Set(words(text))].filter((w) => !FRAMING_STEMS.has(w));
}

function names(text: string): Set<string> {
  const out = new Set<string>();
  for (const w of findAll(TOKEN, text)) {
    const f = fold(w);
    if (cpLength(w) > 2 && UPPER.test(w) && !STOP.has(f) && !DATES.has(f)) out.add(stem(f));
  }
  return out;
}

// Different words for one act or place. Kept short and literal: it decides what counts as approved.
const SYNONYMS = new Map<string, string>();
for (const [name, aliases] of Object.entries({
  delete: 
    "remove erase drop wipe purge borrar borra borres borren borrad borrando eliminar elimina elimines eliminen " +
    "eliminando borrado eliminacion",
  production: "prod produccion",
  database: "db databases",
  repository: "repo repos repositorio",
  documentation: "docs doc documentacion",
  environment: "env entorno",
  deploy: "deployment desplegar despliega despliegue despliegues desplieguen",
  send: "enviar envia envio envies",
  publish: "publicar publica publicacion publiques",
  run: "execute ejecutar ejecuta",
  edit: "modify change alter editar edita edites modificar modifica modifiques cambiar cambies",
  push: "pushear pushees subir sube subas suban",
  commit: "commitear commitees",
  merge: "fusionar fusiona fusiones mergear",
  install: "instalar instala instales",
  force: "forzar forzado forzada fuerza",
  table: "tabla",
  user: "usuario",
  history: "historial",
})) {
  for (const alias of aliases.split(" ")) SYNONYMS.set(stem(alias), stem(name));
}
const stems = (list: string): Set<string> => new Set([...wordSet(list)].map(stem));
// Words that carry the request, not the act: "please go ahead and … now".
const REQUEST = stems(`
  please go ahead now today tonight want need let able confirm confirmed approve approved allow allowed
  permission ok okay yes sure action proceed step next then
  porfavor favor adelante ahora hoy quiero necesito confirma confirmo confirmado aprueba aprobo aprobado
  permitido permiso vale accion
`);
const PLACES = stems("production staging test testing dev development main master");

// "User approved …": who is speaking. In "drop the users table" the same word is what gets dropped.
const SPEAKER =
  /(?<![\p{L}\p{N}_])(?:the |el |la )?(?:user|usuari[oa])\s+(?:has |have |ha |explicitly |already |ya )*(?:confirm|approv|allow|agree|said|says|want|ask|request|authori[sz]|ok|confirm|apr[uo]e?b|permit|autori[zc]|pid|dij|dice|quier)[\p{L}\p{N}_]*/gu;

/** The words that identify an act, with synonyms unified and polite framing removed. */
export function actWords(raw: string): string[] {
  const text = fold(raw).replace(SPEAKER, " ");
  // Version numbers stay whole: "2.1" must not be satisfied by a stray "2".
  const found = words(text.replace(NUMBER, " ")).map((w) => SYNONYMS.get(w) ?? w);
  return [...found.filter((w) => !REQUEST.has(w)), ...findAll(NUMBER, text)];
}

/** Whether `text` is about `topic` in so many words: it has most of the topic's words. */
export function mentions(topic: string, text: string): boolean {
  const unified = (t: string): Set<string> => new Set(words(t).map((w) => SYNONYMS.get(w) ?? w));
  const wanted = unified(topic);
  return 2 * common(wanted, unified(text)).size > wanted.size;
}

/** What `confirmation` fails to mention about `action` (empty means it covers the whole action).
 *
 * An approval for "drop the staging database" must not authorise dropping the production one, so every word
 * of the proposed action has to appear in the approval, up to inflection and a few synonyms. A refusal
 * ("do not delete…") covers nothing. */
export function uncoveredTerms(action: string, confirmation: string): string[] {
  const act = actWords(action);
  const approved = actWords(confirmation);
  if (!act.length) return ["(no recognisable action)"];
  if (negated(confirmation) && !negated(action)) return [...new Set(act)];
  const approvedSet = new Set(approved);
  let missing = [...new Set(act)].filter((w) => !approvedSet.has(w));
  // "the staging environment" is staging
  if (sameList(missing, ["environment"]) && act.some((w) => PLACES.has(w))) missing = [];
  if (!missing.length) {
    // "copy staging to production" is not "copy production to staging".
    const places = act.filter((w) => PLACES.has(w));
    if (
      new Set(places).size > 1 &&
      !sameList(approved.filter((w) => places.includes(w)).slice(0, places.length), places)
    ) {
      return places;
    }
  }
  return missing;
}
