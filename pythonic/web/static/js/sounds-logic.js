// Pure logic of the sounds page (sounds.js): the drum patch library filtered
// by machine, drum type and grade, with the counts each filter button shows.
//
// A library entry is [id, name, category, machine, rating] (library.py): the
// machine is '' for the drum patch folder's files, the rating the grade by
// ear, 1 awful .. 4 perfect, 0 without one.

import { CATEGORIES } from './drum-type.js';

export const ALL = '';
/** The machine filter of the drum patch folder's own files. */
export const MINE = 'mine';
/** The grade a sound needs to be on the page before "all" is asked: good. */
export const GOOD = 3;
export const RATINGS = ['not graded', 'awful', 'weak', 'good', 'perfect'];

/** The machine filter an entry belongs to. */
export const machineOf = (entry) => entry[3] || (String(entry[0]).startsWith('user:') ? MINE : 'other');

/** Is the entry one of the good ones? Your own files always are. */
export const isGood = (entry) => machineOf(entry) === MINE || (entry[4] || 0) >= GOOD;

// Names in the order of their numbers, then of their letters (909 Kick 2 before 909 Kick 10)
const collator = new Intl.Collator('en', { numeric: true });

/**
 * The library as the page lists it: type by type, each machine's sounds
 * together and by name, your own files last.
 */
export function sortSounds(library) {
  const type = (e) => CATEGORIES.indexOf(e[2]);
  const mine = (e) => (machineOf(e) === MINE ? 1 : 0);
  return (Array.isArray(library) ? [...library] : []).sort((a, b) => type(a) - type(b) || mine(a) - mine(b)
    || (mine(a) ? 0 : collator.compare(machineOf(a), machineOf(b)) || collator.compare(a[1], b[1])));
}

/** The entries of a filter { machine, category, all }, in the order given. */
export function filterSounds(library, { machine = ALL, category = ALL, all = false } = {}) {
  return (Array.isArray(library) ? library : []).filter((e) => (all || isGood(e))
    && (machine === ALL || machineOf(e) === machine) && (category === ALL || e[2] === category));
}

const countBy = (entries, key) => {
  const counts = new Map();
  for (const e of entries) counts.set(key(e), (counts.get(key(e)) || 0) + 1);
  return counts;
};

/**
 * The machine buttons: [{ value, label, count }], "all" first, your folder
 * last. Every machine of the library is there; the count is what the other
 * filters leave of it.
 */
export function machineChoices(library, filter) {
  const left = filterSounds(library, { ...filter, machine: ALL });
  const counts = countBy(left, machineOf);
  const names = [...new Set((Array.isArray(library) ? library : []).map(machineOf))];
  const factory = names.filter((m) => m !== MINE).sort(collator.compare);
  return [{ value: ALL, label: 'all', count: left.length },
    ...factory.map((m) => ({ value: m, label: m, count: counts.get(m) || 0 })),
    ...(names.includes(MINE) ? [{ value: MINE, label: 'my folder', count: counts.get(MINE) || 0 }] : [])];
}

/** The drum type buttons: [{ value, label, count }], "all" first, the types the library has. */
export function categoryChoices(library, filter) {
  const left = filterSounds(library, { ...filter, category: ALL });
  const counts = countBy(left, (e) => e[2]);
  const has = new Set((Array.isArray(library) ? library : []).map((e) => e[2]));
  return [{ value: ALL, label: 'all', count: left.length },
    ...CATEGORIES.filter((c) => has.has(c)).map((c) => ({ value: c, label: c, count: counts.get(c) || 0 }))];
}

/** The id of the library sound a channel plays: the one last loaded there, else the first of its name, or ''. */
export function playingId(library, channelName, lastId = null) {
  const named = (Array.isArray(library) ? library : []).filter((e) => e[1] === channelName);
  const found = named.find((e) => e[0] === lastId) || named[0];
  return found ? found[0] : '';
}

/** The entry `delta` away from the one playing (the first when it is not listed), or null at the ends. */
export function neighbour(entries, id, delta) {
  if (!entries.length) return null;
  const at = entries.findIndex((e) => e[0] === id);
  if (at < 0) return entries[0];
  const next = Math.max(0, Math.min(entries.length - 1, at + delta));
  return next === at ? null : entries[next];
}
