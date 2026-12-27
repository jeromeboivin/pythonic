// The sounds page: a page of the edit rack drawer that lists the drum patch
// library by machine and drum type. SOUNDS (left column, beside KIT and INST)
// opens and closes it.
//
//   left     the machines (and "my folder", the drum patch folder's files)
//   top      the drum types, and good | all
//   middle   the sounds: a click loads one into the selected channel
//
// Each button counts the sounds it would show. The page starts with the good
// sounds (graded good or perfect by ear, ★ for perfect); "all" adds the others,
// dimmed. It opens on the drum type of the selected channel and follows the
// channel; the machine and good | all stay as they were. A sound loads as INST
// loads one (kits.js: the whole browse is one undo step, the latest click
// wins) and is heard while stopped; the one playing is lit, a click on it
// hits it again. The arrow keys move through the list, Escape closes.
//
//   const sounds = mountSounds({ panel, store, client, stage });
//   sounds.open() / sounds.close() / sounds.filter / sounds.element / sounds.destroy()

import { drumCategory } from './drum-type.js';
import {
  ALL, categoryChoices, filterSounds, isGood, machineChoices, neighbour, playingId, RATINGS, sortSounds,
} from './sounds-logic.js';

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(text, id = null, cls = '') {
  const b = el('button', `btn sq${cls ? ` ${cls}` : ''}`, text);
  b.type = 'button';
  if (id) b.id = id;
  return b;
}

export function mountSounds({ panel, store, client, stage }) {
  const { display, drawer, kits } = panel;
  const offs = [];
  const value = (address) => store.value(address);
  let source = null; // the library value `sorted` was made from
  let sorted = [];
  const library = () => {
    const list = value('drum_patch.library');
    if (list !== source) { source = list; sorted = sortSounds(list); }
    return sorted;
  };
  const channel = () => Number(value('global.channel')) || 1;
  const channelName = () => String(value(`ch${channel()}.name`) || '');
  const filter = { machine: ALL, category: ALL, all: false };
  let shown = []; // the entries listed
  const isOpen = () => drawer.current === 'sounds';

  // ------------------------------------------------------------ the page
  const page = el('div', 'soundspage');
  const head = el('div', 'so-head');
  const target = el('span', 'so-target');
  const good = button('good', 'sounds-good');
  good.title = 'the sounds graded good or perfect by ear';
  const all = button('all', 'sounds-all');
  all.title = 'every sound, the ones not graded or graded lower dimmed';
  const close = button('✕', 'sounds-close');
  const types = el('div', 'so-types');
  head.append(el('span', 'so-title', 'sounds'), target, types, el('span', 'sp'), good, all, close);
  const body = el('div', 'so-body');
  const machines = el('div', 'so-machines');
  const list = el('div', 'so-list');
  body.append(machines, list);
  page.append(head, body);

  function choices(box, items, field) {
    box.replaceChildren(...items.map(({ value: v, label, count }) => {
      const b = button(label);
      b.dataset[field] = v;
      b.append(el('small', '', String(count)));
      b.classList.toggle('on', filter[field] === v);
      b.classList.toggle('none', !count);
      b.addEventListener('click', () => { filter[field] = v; render(); });
      return b;
    }));
  }

  function soundButton(entry) {
    const [id, name, , , rating] = entry;
    const b = el('button', 'snd', name);
    b.type = 'button';
    b.dataset.sound = id;
    b.classList.toggle('low', !isGood(entry));
    if (id.startsWith('factory:')) b.title = RATINGS[rating || 0];
    if (rating === 4) b.append(el('i', '', '★'));
    return b;
  }

  /** Light the sound the channel plays; `follow` scrolls the list to it. */
  function mark(follow = false) {
    const id = playingId(library(), channelName(), kits.lastPatch(channel()));
    target.textContent = `ch ${channel()} · ${channelName()}`;
    for (const b of list.querySelectorAll('.snd')) {
      const on = b.dataset.sound === id;
      b.classList.toggle('on', on);
      if (on && follow) b.scrollIntoView({ block: 'nearest' });
    }
  }

  function render() {
    choices(machines, machineChoices(library(), filter), 'machine');
    choices(types, categoryChoices(library(), filter), 'category');
    good.classList.toggle('on', !filter.all);
    all.classList.toggle('on', filter.all);
    shown = filterSounds(library(), filter);
    if (shown.length) {
      list.replaceChildren(...shown.map(soundButton));
    } else {
      const more = filterSounds(library(), { ...filter, all: true }).length;
      const box = el('div', 'so-none');
      box.append(el('span', '', more ? 'no sound graded good here yet' : 'no sound here'));
      if (more) {
        const show = button(`show all ${more}`, 'sounds-show-all');
        show.addEventListener('click', () => { filter.all = true; render(); });
        box.append(show);
      }
      list.replaceChildren(box);
    }
    list.scrollTop = 0;
    mark(true);
  }

  // ------------------------------------------------------------ loading
  function pick(entry) {
    const n = channel();
    if (entry[0] === playingId(library(), channelName(), kits.lastPatch(n))) {
      client.trigger(n, 100).catch((err) => console.warn('trigger', err));
    } else {
      kits.loadPatch(entry[0]);
    }
    display.show(`CH${n} ${entry[2]}`, entry[1].toUpperCase());
  }

  list.addEventListener('click', (e) => {
    const b = e.target.closest('.snd');
    const entry = b && shown.find((s) => s[0] === b.dataset.sound);
    if (entry) pick(entry);
  });

  /** How many sounds a row of the list holds. */
  function columns() {
    const items = [...list.querySelectorAll('.snd')];
    const n = items.findIndex((b) => b.offsetTop !== items[0].offsetTop);
    return n > 0 ? n : Math.max(1, items.length);
  }

  const onKey = (e) => {
    if (!isOpen() || kits.active || e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
    const at = e.target;
    if (at && (at.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(at.tagName))) return;
    if (stage.querySelector(':scope > .sheet-layer')) return;
    if (e.key === 'Escape') { e.preventDefault(); closePage(); return; }
    const row = /^Arrow(Up|Down)$/.test(e.key) ? columns() : 1;
    const delta = { ArrowRight: 1, ArrowDown: row, ArrowLeft: -1, ArrowUp: -row }[e.key];
    if (!delta) return;
    e.preventDefault();
    const id = playingId(library(), channelName(), kits.lastPatch(channel()));
    const next = neighbour(shown, id, delta);
    if (next) pick(next);
  };
  document.addEventListener('keydown', onKey);
  offs.push(() => document.removeEventListener('keydown', onKey));

  // ------------------------------------------------------------ open and close
  /** The drum type of the selected channel's sound: the library's own, else its name's. */
  function followChannel() {
    const id = playingId(library(), channelName(), kits.lastPatch(channel()));
    const entry = library().find((e) => e[0] === id);
    const category = entry ? entry[2] : drumCategory(channelName());
    filter.category = category === 'OTHER' ? ALL : category;
  }

  function open() {
    if (!isOpen()) {
      followChannel();
      drawer.show('sounds', page);
      render();
    }
    return page;
  }

  const closePage = () => drawer.hide('sounds');
  const toggle = stage.querySelector('#sounds-button');
  toggle.addEventListener('click', () => (isOpen() ? closePage() : open()));
  close.addEventListener('click', closePage);
  good.addEventListener('click', () => { filter.all = false; render(); });
  all.addEventListener('click', () => { filter.all = true; render(); });

  offs.push(panel.registerPage('sounds', open));
  offs.push(drawer.onChange((name) => toggle.classList.toggle('on', name === 'sounds')));
  offs.push(store.watch('drum_patch.library', () => { if (isOpen()) render(); }, { now: false }));
  offs.push(store.watch('global.channel', () => {
    if (!isOpen()) return;
    followChannel();
    render();
  }, { now: false }));
  for (let n = 1; n <= 8; n += 1) {
    offs.push(store.watch(`ch${n}.name`, () => { if (isOpen() && n === channel()) mark(true); }, { now: false }));
  }

  return {
    element: page,
    filter,
    open,
    close: closePage,
    destroy() {
      offs.forEach((off) => off());
      if (isOpen()) closePage();
    },
  };
}
