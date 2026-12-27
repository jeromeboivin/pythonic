// Pure logic of the sounds page (sounds-logic.js): the filters and their
// counts, the sound a channel plays, the steps of the arrow keys.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { ALL, categoryChoices, filterSounds, isGood, machineChoices, MINE, neighbour, playingId, sortSounds } from '../js/sounds-logic.js';

const LIBRARY = [['factory:909 Kick 01', '909 Kick 01', 'BD', '909', 3], ['factory:909 Kick 02', '909 Kick 02', 'BD', '909', 2],
  ['factory:SP-12 Kick 01', 'SP-12 Kick 01', 'BD', 'SP-12', 0], ['user:Kick 1.mtdrum', 'Kick 1', 'BD', '', 0],
  ['factory:808 Snare 01', '808 Snare 01', 'SD', '808', 4], ['factory:909 Snare 01', '909 Snare 01', 'SD', '909', 3]];
const names = (entries) => entries.map((e) => e[1]);

test('the good sounds are the ones graded good or perfect, and your own', () => {
  assert.deepEqual(names(LIBRARY.filter(isGood)), ['909 Kick 01', 'Kick 1', '808 Snare 01', '909 Snare 01']);
});

test('machine, type and good | all filter together', () => {
  assert.equal(filterSounds(LIBRARY, { all: true }).length, 6);
  assert.deepEqual(names(filterSounds(LIBRARY, { machine: '909' })), ['909 Kick 01', '909 Snare 01']);
  assert.deepEqual(names(filterSounds(LIBRARY, { machine: '909', category: 'BD', all: true })), ['909 Kick 01', '909 Kick 02']);
  assert.deepEqual(names(filterSounds(LIBRARY, { machine: MINE })), ['Kick 1']);
  assert.deepEqual(filterSounds(null, {}), []);
});

test('the page lists type by type, a machine at a time, your own files last', () => {
  const mixed = [LIBRARY[5], LIBRARY[3], ['factory:909 Kick 10', '909 Kick 10', 'BD', '909', 3], LIBRARY[1], LIBRARY[2], LIBRARY[4]];
  assert.deepEqual(names(sortSounds(mixed)),
    ['909 Kick 02', '909 Kick 10', 'SP-12 Kick 01', 'Kick 1', '808 Snare 01', '909 Snare 01']);
  assert.equal(mixed[0][1], '909 Snare 01'); // the library itself stays in its order
  assert.deepEqual(sortSounds(null), []);
});

test('every machine has a button, counting what the other filters leave', () => {
  assert.deepEqual(machineChoices(LIBRARY, { machine: '909', category: 'BD', all: false }), [
    { value: ALL, label: 'all', count: 2 }, { value: '808', label: '808', count: 0 }, { value: '909', label: '909', count: 1 },
    { value: 'SP-12', label: 'SP-12', count: 0 }, { value: MINE, label: 'my folder', count: 1 }]);
});

test('the types follow the library order and count the machine\'s sounds', () => {
  assert.deepEqual(categoryChoices(LIBRARY, { machine: '909', category: 'SD', all: true }), [
    { value: ALL, label: 'all', count: 3 }, { value: 'BD', label: 'BD', count: 2 }, { value: 'SD', label: 'SD', count: 1 }]);
});

test('the sound a channel plays: the one loaded last, else the first of its name', () => {
  const twice = [...LIBRARY, ['user:b/Kick 1.mtdrum', 'Kick 1', 'BD', '', 0]];
  assert.equal(playingId(twice, 'Kick 1', 'user:b/Kick 1.mtdrum'), 'user:b/Kick 1.mtdrum');
  assert.equal(playingId(twice, 'Kick 1', 'factory:909 Kick 01'), 'user:Kick 1.mtdrum');
  assert.equal(playingId(twice, 'Something', null), '');
});

test('the arrow keys stop at the ends and start at the first sound', () => {
  const kicks = LIBRARY.slice(0, 4);
  assert.equal(neighbour(kicks, 'factory:909 Kick 01', 1)[1], '909 Kick 02');
  assert.equal(neighbour(kicks, 'factory:909 Kick 02', 9)[1], 'Kick 1');
  assert.equal(neighbour(kicks, 'user:Kick 1.mtdrum', 1), null);
  assert.equal(neighbour(kicks, '', 1)[1], '909 Kick 01');
  assert.equal(neighbour([], '', 1), null);
});
