const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const source = fs.readFileSync(require('node:path').join(__dirname, '../scripts/ui.py'), 'utf8');

test('overlapping requests always dismiss the busy overlay', () => {
  let now = 0, nextId = 0;
  const timers = new Map(), classes = new Set();
  const elements = {busyWrap: {classList: {
    contains: x => classes.has(x), add: x => classes.add(x), remove: x => classes.delete(x),
  }}, busyText: {textContent: ''}};
  const context = vm.createContext({
    $: id => elements[id], Date: {now: () => now},
    setTimeout: (fn, delay) => { timers.set(++nextId, {fn, at: now + delay}); return nextId; },
    clearTimeout: id => timers.delete(id),
  });
  function tick(ms) {
    now += ms;
    for (const [id, timer] of timers) if (timer.at <= now) { timers.delete(id); timer.fn(); }
  }
  vm.runInContext(source.slice(source.indexOf('let busyN ='), source.indexOf('async function api(')), context);
  vm.runInContext("busyShow('first')", context);
  tick(300);
  assert.ok(classes.has('on'));
  vm.runInContext("busyShow('second'); busyHide(); busyHide()", context);
  tick(400);
  assert.ok(!classes.has('on'));
  vm.runInContext("busyShow('fast'); busyHide()", context);
  tick(500);
  assert.ok(!classes.has('on'));
});

test('result refreshes are serial and preserve a refresh requested during a scan', async () => {
  let calls = 0, active = 0, peak = 0;
  const pending = [];
  const context = vm.createContext({
    api: async () => {
      calls++; peak = Math.max(peak, ++active);
      await new Promise(resolve => pending.push(resolve));
      active--; return [];
    }, renderRuns() {}, renderChats() {}, lastRuns: [],
  });
  vm.runInContext(source.slice(source.indexOf('let runsLoading ='), source.indexOf("$('showAll').onclick")), context);
  const first = vm.runInContext('loadRuns()', context);
  for (let i = 0; i < 50; i++) vm.runInContext('loadRuns()', context);
  assert.equal(calls, 1);
  pending.shift()();
  await new Promise(setImmediate);
  assert.equal(calls, 2);
  pending.shift()();
  await first;
  assert.equal(peak, 1);
});

test('previews and delayed uploads stay in their originating chat', () => {
  const storage = new Map();
  const context = vm.createContext({
    curProject: 'p', curChat: 'a', currentImage: 'first.png', batchImages: ['batch-a.png'], endImage: 'end-a.png',
    localStorage: {
      get length() { return storage.size; }, key: i => [...storage.keys()][i],
      getItem: k => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v), removeItem: k => storage.delete(k),
    },
    setImage: name => { context.currentImage = name; context.saveChatImages(); },
    setEndImage: name => { context.endImage = name; }, renderBatchRow() {},
  });
  vm.runInContext(source.slice(source.indexOf('let appliedChatKey ='), source.indexOf('let runsLoading =')), context);
  vm.runInContext("saveChatImages(); curChat = 'b'; applyChatImages()", context);
  assert.equal(context.currentImage, null);
  assert.equal(context.endImage, null);
  assert.equal(context.batchImages.length, 0);
  vm.runInContext("updateChatImages('chatImg:p:a', {image: 'delayed-upload.png'})", context);
  assert.equal(context.currentImage, null);
  vm.runInContext("curChat = 'a'; applyChatImages()", context);
  assert.equal(context.currentImage, 'delayed-upload.png');
  assert.equal(context.endImage, 'end-a.png');
  assert.deepEqual([...context.batchImages], ['batch-a.png']);
});

test('keep-favorites delete appears whenever a chat has non-favorite runs', () => {
  const elements = Object.fromEntries(['resTitle', 'chatBack', 'favZip', 'resGrid'].map(id =>
    [id, {classList: {toggle() {}}, textContent: '', innerHTML: ''}]));
  const context = vm.createContext({
    $: id => elements[id], tree: {projects: [{id: 'p', name: 'Project', chats: [{id: 'c', name: 'Chat'}]}]},
    curProject: 'p', curChat: 'c', viewAllChats: false, chatFocus: true,
    lastRuns: [], esc: x => x, runCard: () => '', bindRunCards() {},
  });
  vm.runInContext(source.slice(source.indexOf('function renderRuns()'), source.indexOf('function bindRunCards()')), context);
  const check = (runs, expectedCount) => {
    context.lastRuns = runs;
    vm.runInContext('renderRuns()', context);
    const button = elements.resGrid.innerHTML.match(/<button class="chdel keepfav"[^>]+>/);
    assert.equal(button?.[0].match(/data-cnt="(\d+)"/)?.[1] ?? null, expectedCount);
  };
  check([{name: 'one', project: 'p', chat: 'c', fav: false}], '1');
  check([{name: 'one', project: 'p', chat: 'c', fav: true},
    {name: 'two', project: 'p', chat: 'c', fav: false}], '1');
  check([{name: 'one', project: 'p', chat: 'c', fav: true}], null);
  check([], null);
  context.viewAllChats = true;
  context.lastRuns = [{name: 'orphan', fav: false}];
  vm.runInContext('renderRuns()', context);
  assert.match(elements.resGrid.innerHTML, /class="chdel keepfav" data-clearun="1"[^>]*data-cnt="1"/);
});
