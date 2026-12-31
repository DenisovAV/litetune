// Turns "Run it in your app" into tabs: the formats, then the languages in
// each. The HTML already has every example under its own heading; without this
// file they are read one under another.
//
// The language is, in this order: ?lang= in the address, the one last clicked
// on any model page, the first. ?format= opens a format. A click puts both in
// the address, so the address names what is on screen.
(function () {
  var root = document.querySelector('.run-it');
  if (!root) return;
  var KEY = 'litetune-lang';
  var query = new URLSearchParams(location.search);

  function stored() {
    try { return localStorage.getItem(KEY); } catch (e) { return null; }
  }
  function store(name) {
    try { localStorage.setItem(KEY, name); } catch (e) { /* not kept */ }
  }
  function address(name, value) {
    var url = new URL(location.href);
    url.searchParams.set(name, value);
    history.replaceState(history.state, '', url);
  }

  // Makes tabs of `panels` ([data-tab], [data-label], a heading of their own)
  // and returns select(name): the tab of that name, or the first.
  function tabs(panels, label, prefix, before, chosen) {
    var list = document.createElement('div');
    list.className = 'run-tabs';
    list.setAttribute('role', 'tablist');
    list.setAttribute('aria-label', label);
    var buttons = panels.map(function (panel) {
      var name = panel.dataset.tab;
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'run-tab';
      button.id = prefix + name + '-tab';
      button.textContent = panel.dataset.label;
      button.setAttribute('role', 'tab');
      panel.id = prefix + name;
      button.setAttribute('aria-controls', panel.id);
      panel.setAttribute('role', 'tabpanel');
      panel.setAttribute('aria-labelledby', button.id);
      panel.querySelector('h3, h4').hidden = true;
      button.addEventListener('click', function () { chosen(name); });
      list.appendChild(button);
      return button;
    });
    list.addEventListener('keydown', function (event) {
      var at = buttons.indexOf(document.activeElement);
      var last = buttons.length - 1;
      var to = { ArrowRight: at === last ? 0 : at + 1, ArrowLeft: at === 0 ? last : at - 1, Home: 0, End: last }[event.key];
      if (at < 0 || to === undefined) return;
      event.preventDefault();
      buttons[to].focus();
      buttons[to].click();
    });
    before.parentNode.insertBefore(list, before);
    return function select(name) {
      var found = panels.findIndex(function (p) { return p.dataset.tab === name; });
      if (found < 0) found = 0;
      panels.forEach(function (panel, i) {
        panel.hidden = i !== found;
        buttons[i].setAttribute('aria-selected', String(i === found));
        buttons[i].tabIndex = i === found ? 0 : -1;
      });
    };
  }

  function children(node, name) {
    return Array.prototype.filter.call(node.children, function (child) {
      return child.classList.contains(name);
    });
  }

  var formats = children(root, 'run-format');
  var languages = formats.map(function (format) {
    var box = format.querySelector('.run-languages');
    return tabs(children(box, 'run-language'), 'Language', 'run-' + format.dataset.tab + '-', box.firstChild, function (name) {
      store(name);
      address('lang', name);
      show(name);
    });
  });
  // Every format follows the language: one that lacks it shows its first.
  function show(name) {
    languages.forEach(function (select) { select(name); });
  }
  show(query.get('lang') || stored());

  if (formats.length > 1) {
    var select = tabs(formats, 'Format', 'run-', formats[0], function (name) {
      address('format', name);
      select(name);
    });
    select(query.get('format'));
  }

  // A copy button on each block.
  if (navigator.clipboard) {
    Array.prototype.forEach.call(root.querySelectorAll('pre'), function (pre) {
      var block = document.createElement('div');
      block.className = 'run-block';
      pre.parentNode.insertBefore(block, pre);
      block.appendChild(pre);
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'run-copy';
      button.textContent = 'Copy';
      button.setAttribute('aria-label', 'Copy ' + pre.dataset.copy);
      var said = document.createElement('span');
      said.setAttribute('role', 'status');
      said.className = 'run-said';
      button.addEventListener('click', function () {
        navigator.clipboard.writeText(pre.textContent).then(function () {
          button.textContent = 'Copied';
          said.textContent = 'Copied';
        }, function () {
          button.textContent = 'Not copied';
          said.textContent = 'Not copied';
        }).then(function () {
          setTimeout(function () { button.textContent = 'Copy'; said.textContent = ''; }, 2000);
        });
      });
      block.appendChild(button);
      block.appendChild(said);
    });
  }
})();
