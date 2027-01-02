// `web/run-tabs.js` on rendered model pages, in Chrome:
// `dart test -p chrome test/run_tabs_browser_test.dart`.
@TestOn('browser')
library;

import 'dart:async';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'package:test/test.dart';
import 'package:web/web.dart';

const _lfm =
    'lfm2-5-350m'; // .litertlm in six languages, ONNX without TypeScript
const _functions = 'functiongemma-270m'; // ONNX without Dart
const _embedding = 'embeddinggemma-2'; // one format

void main() {
  late final Map<Object?, Object?> pages;
  final home = window.location.href;
  var copied = '';

  setUpAll(() async {
    final channel = spawnHybridUri(
      'run_tabs_pages.dart',
      message: [_lfm, _functions, _embedding],
    );
    pages = await channel.stream.first as Map<Object?, Object?>;
    // In place of the real clipboard, which a page without a user may not write.
    final clipboard = JSObject()
      ..['writeText'] = ((JSString text) {
        copied = text.toDart;
        return Future<JSAny?>.value().toJS;
      }).toJS;
    (globalContext['Object']! as JSObject).callMethod(
      'defineProperty'.toJS,
      window.navigator,
      'clipboard'.toJS,
      JSObject()
        ..['value'] = clipboard
        ..['configurable'] = true.toJS,
    );
  });

  /// Opens [slug]'s page at `/models/[slug]` with [query], as a reader with
  /// [remembered] as the language last chosen.
  void open(String slug, {String query = '', String? remembered}) {
    window.localStorage.clear();
    if (remembered != null) {
      window.localStorage.setItem('litetune-lang', remembered);
    }
    window.history.replaceState(null, '', '/models/$slug$query');
    final parsed = DOMParser().parseFromString(
      (pages[slug]! as String).toJS,
      'text/html',
    );
    document.body!.replaceChildren(
      document.importNode(parsed.querySelector('main')!, true),
    );
    document.body!.append(
      (document.createElement('script') as HTMLScriptElement)
        ..text = pages['script']! as String,
    );
  }

  tearDown(() {
    document.body!.textContent = '';
    window.history.replaceState(null, '', home);
  });

  List<HTMLElement> all(String selector) {
    final found = document.querySelectorAll(selector);
    return [
      for (var i = 0; i < found.length; i++) found.item(i)! as HTMLElement,
    ];
  }

  HTMLElement? visible(String selector) =>
      all(selector).where((e) => e.closest('[hidden]') == null).singleOrNull;

  /// The format and the language on screen.
  String shown() =>
      '${visible('.run-format')?.dataset['tab']} '
      '${visible('.run-language')?.dataset['tab']}';

  HTMLElement tab(String label) => all(
    '.run-it [role=tab]',
  ).singleWhere((e) => e.closest('[hidden]') == null && e.textContent == label);

  String? parameter(String name) =>
      URLSearchParams(window.location.search.toJS).get(name);

  /// What the address says, in [shown]'s words.
  String addressed() => '${parameter('format')} ${parameter('lang')}';

  HTMLAnchorElement contentsLink() => all(
    '.toc a',
  ).cast<HTMLAnchorElement>().singleWhere((a) => a.hash == '#run-it');

  group('opens', () {
    test('the first format and language', () {
      open(_lfm);
      expect(shown(), 'litertlm python');
      expect(window.location.search, '');
    });

    test('what the address names', () {
      open(_lfm, query: '?lang=dart&format=onnx', remembered: 'swift');
      expect(shown(), 'onnx dart');
    });

    test('the language last chosen on any page', () {
      open(_lfm, remembered: 'kotlin');
      expect(shown(), 'litertlm kotlin');
    });

    test('the first language, and says so, where the format lacks the one '
        'the address names', () {
      open(_functions, query: '?format=onnx&lang=dart');
      expect(shown(), 'onnx python');
      expect(addressed(), shown());
    });
  });

  group('the address is what is on screen', () {
    test('after a language', () {
      open(_lfm);
      tab('Swift').click();
      expect(shown(), 'litertlm swift');
      expect(addressed(), shown());
      expect(window.localStorage.getItem('litetune-lang'), 'swift');
    });

    test('after a format, the remembered language included', () {
      open(_lfm, remembered: 'kotlin');
      tab('ONNX folder').click();
      expect(shown(), 'onnx kotlin');
      expect(addressed(), shown());
    });

    test('after a format that lacks the language, and back', () {
      open(_lfm);
      tab('TypeScript').click();
      tab('ONNX folder').click();
      expect(shown(), 'onnx python');
      expect(addressed(), shown());
      expect(window.localStorage.getItem('litetune-lang'), 'typescript');
      tab('.litertlm').click();
      expect(shown(), 'litertlm typescript');
      expect(addressed(), shown());
    });

    test('on a page with one format', () {
      open(_embedding);
      tab('C++').click();
      expect(shown(), 'litertlm cpp');
      expect(addressed(), shown());
    });
  });

  test('a contents link keeps the format and the language', () {
    open(_lfm, query: '?format=onnx&lang=dart');
    for (final wanted in ['onnx dart', 'onnx swift']) {
      if (wanted == 'onnx swift') tab('Swift').click();
      // First, since a link to another address would leave this page.
      expect(contentsLink().search, window.location.search);
      contentsLink().click();
      expect(window.location.hash, '#run-it');
      expect(window.location.pathname, '/models/$_lfm');
      expect(addressed(), wanted);
      expect(shown(), wanted);
    }
  });

  group('Back and Forward', () {
    /// Goes one entry [back] or forward, and waits until the page is told.
    Future<void> go({required bool back}) async {
      final told = Completer<void>();
      final listener = ((Event _) => told.complete()).toJS;
      window.addEventListener('popstate', listener);
      back ? window.history.back() : window.history.forward();
      await told.future.timeout(const Duration(seconds: 10));
      window.removeEventListener('popstate', listener);
      await pumpEventQueue();
    }

    test('open what the address they bring back names', () async {
      open(_lfm, query: '?format=onnx&lang=dart');
      contentsLink().click();
      tab('Swift').click();
      expect(shown(), 'onnx swift');
      final entries = window.history.length;

      await go(back: true);
      expect(addressed(), 'onnx dart');
      expect(shown(), 'onnx dart');
      expect(window.location.hash, '');
      expect(contentsLink().search, window.location.search);

      await go(back: false);
      expect(addressed(), 'onnx swift');
      expect(shown(), 'onnx swift');
      expect(window.location.hash, '#run-it');
      expect(window.history.length, entries);
      await go(back: true);
    });

    test('open the format too, and what a page kept whole names', () async {
      open(_lfm, query: '?format=litertlm&lang=cpp');
      contentsLink().click();
      tab('ONNX folder').click();
      await go(back: true);
      expect(shown(), 'litertlm cpp');

      window.history.replaceState(null, '', '?format=onnx&lang=kotlin');
      window.dispatchEvent(
        PageTransitionEvent(
          'pageshow',
          PageTransitionEventInit(persisted: true),
        ),
      );
      expect(shown(), 'onnx kotlin');
      expect(addressed(), 'onnx kotlin');
    });
  });

  group('the keyboard', () {
    void press(String key) => document.activeElement!.dispatchEvent(
      KeyboardEvent(
        'keydown',
        KeyboardEventInit(key: key, bubbles: true, cancelable: true),
      ),
    );

    test('moves through the languages, round both ends', () {
      open(_lfm);
      tab('Python').focus();
      for (final (key, language) in [
        ('ArrowRight', 'dart'),
        ('ArrowLeft', 'python'),
        ('ArrowLeft', 'cpp'),
        ('ArrowRight', 'python'),
        ('End', 'cpp'),
        ('Home', 'python'),
      ]) {
        press(key);
        expect(shown(), 'litertlm $language', reason: key);
        expect(addressed(), shown(), reason: key);
        final focused = document.activeElement!;
        expect(focused.getAttribute('aria-selected'), 'true', reason: key);
      }
    });

    test('finds one tab of a list, whose panel it names', () {
      open(_lfm);
      final lists = all('.run-it [role=tablist]');
      expect(lists, hasLength(3), reason: 'the formats, and two of languages');
      for (final list in lists) {
        final tabs = [
          for (var i = 0; i < list.children.length; i++)
            list.children.item(i)! as HTMLElement,
        ];
        expect(tabs.where((t) => t.tabIndex == 0), hasLength(1));
        for (final t in tabs) {
          final panel = document.getElementById(
            t.getAttribute('aria-controls')!,
          )!;
          expect(panel.getAttribute('role'), 'tabpanel');
          expect(panel.getAttribute('aria-labelledby'), t.id);
          expect(
            (panel as HTMLElement).hidden.dartify(),
            t.getAttribute('aria-selected') != 'true',
          );
        }
      }
    });
  });

  test('Copy copies the block it stands on, whole', () async {
    open(_lfm, query: '?format=onnx&lang=kotlin');
    final blocks = all(
      '.run-block',
    ).where((e) => e.closest('[hidden]') == null).toList();
    expect(blocks, hasLength(3), reason: 'the download, the setup, the code');
    for (final block in blocks) {
      copied = '';
      (block.querySelector('.run-copy')! as HTMLElement).click();
      await pumpEventQueue();
      expect(copied, block.querySelector('pre')!.textContent);
      expect(copied.trim(), isNotEmpty);
      expect(block.querySelector('.run-copy')!.textContent, 'Copied');
    }
  });
}
