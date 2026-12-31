import 'package:jaspr/dom.dart';
import 'package:jaspr/jaspr.dart';

import '../measurements/homes.dart';
import '../theme/brand.dart';
import 'model_logos.dart';

/// One end-to-end run, as the card and its panel say it.
///
/// `revision` is null where the section a card links pins no base-model
/// commit, and the panel omits the line rather than showing an empty one or a revision
/// nobody wrote down. `anchor` is GitHub's own heading anchor for the section
/// that measured this model; `measured_cards_test.dart` checks that the
/// section still exists and still names this checkpoint.
///
/// `runtimes` is where the checkpoint has run, each with the anchor of a
/// section that names both the checkpoint and that runtime. Having run is all
/// an entry says: the NPU runs a panel links were not scored on the card's
/// checkpoint, and the panel's heading, "Where it has run", claims no more than that.
/// The panel lists them in [RunTarget] order whatever order they are written
/// in.
///
/// `slug` is the last segment of the run's own page, under its tab's path
/// ([MeasuredCards.pagePath]): `qwen3-0-6b` is `/models/qwen3-0-6b`. Written
/// out rather than derived from `name`, so renaming a card does not move a
/// page, and with no `.`: jaspr refuses a route whose last segment has a
/// suffix it was not told of, and writes one it was told of to a file of that
/// name rather than to `index.html` (jaspr 0.23.4 `server_handler.dart:83-92`,
/// jaspr_cli 0.23.1 `build_command.dart:320-325`). `formats` is what the
/// page's title says litetune converts the checkpoint to ([ModelFormat]);
/// `inputs` is what the model takes ([ModelInput]), in [ModelInput] order,
/// and `output` what it gives ([ModelOutput]); the two give its badge
/// ([ModelType.of]). They describe the model, not what litetune trains it on.
typedef MeasuredRun = ({
  String name,
  String slug,
  List<ModelFormat> formats,
  List<ModelInput> inputs,
  ModelOutput output,
  String what,
  String how,
  String hubId,
  String? revision,
  String anchor,
  List<RanOn> runtimes,
});

/// What litetune converts a checkpoint to, as its page's title names it.
///
/// What the code takes, not what a run measured: a language model is
/// [litertLm] by `convert litertlm` and [onnx] by `convert onnx` where
/// `onnx_convert.SIZES` names it (`measured_cards_test.dart` reads that
/// table); EmbeddingGemma 2 is a .litertlm, bge-small-en-v1.5 a .litertlm
/// and [onnx] (`embedding_models.ConvertPath.EXPORT`); a robot policy is
/// [litert] by `convert litertlm` and [onnx] by `convert onnx`; a Whisper is
/// [litertLm] (the `.litertlm` container) and [onnx].
enum ModelFormat {
  litertLm('LiteRT-LM'),
  litert('LiteRT'),
  onnx('ONNX');

  const ModelFormat(this.label);

  /// The name a title gives it.
  final String label;
}

/// What the model itself takes in, as its card's kind badge and its page's
/// "Takes → gives" line say -- the checkpoint, not what litetune trains it on
/// today.
///
/// For a language model and an embedding model, read from the checkpoint's
/// `config.json` at the card's revision: [images] where `vision_config` is
/// set, [audio] where `audio_config` is, and [text] always; [video] where it
/// has a vision tower and its `config.json`'s `video_token_id`, its
/// processor's files or its chat template say it takes video (litetune's
/// `inputs.video_evidence`). The fields are
/// pinned in `test/fixtures/model_configs.json`, which
/// `model_inputs_test.dart` checks every card against. For a robot policy,
/// read from the converted graph's inputs (`vla_convert.interface_block`,
/// `vla_groot._ROLES`, `vla_pi05.ROLES`): [text] for the instruction's token
/// ids, [images] for camera images, [robotState] for the robot's state, which
/// π0.5 takes as bins written into its prompt. For a Whisper, [audio] alone:
/// its converted file's `encode` signature takes the clip's mel spectrogram
/// (`stt_litert`).
enum ModelInput {
  text('Text'),
  images('Images'),
  audio('Audio'),
  video('Video'),
  robotState('Robot state');

  const ModelInput(this.label);

  /// The input's name on the page.
  final String label;
}

/// What the converted model gives back, as its page's "Takes → gives" line
/// names it: [text] for a language model and a speech-to-text model,
/// [vector] for an embedding model, [actions] for a robot policy, whose graph
/// gives a chunk of actions (`model_inputs_test.dart` reads each from the
/// code). [speech] is for a text-to-speech model; no card has one yet.
enum ModelOutput {
  text('Text'),
  vector('Vector'),
  actions('Actions'),
  speech('Speech');

  const ModelOutput(this.label);

  /// The output's name on the page.
  final String label;
}

/// The one badge a card and a page carry: what kind of model it is, read
/// off what it takes and gives ([of]), never written on a card, so a card
/// cannot carry a kind its inputs and output contradict.
///
/// [tts] and [embedding] are kinds no card is yet: a text-to-speech model,
/// an embedding model of text alone. [stt] is a Whisper's
/// (`SpeechModels`).
enum ModelType {
  llm('LLM', 'Large language model'),
  multimodal('Multimodal', 'Multimodal model'),
  vlm('VLM', 'Vision-language model'),
  vla('VLA', 'Vision-language-action model'),
  embedding('Embedding', 'Embedding model'),
  multimodalEmbedding('Multimodal Embedding', 'Multimodal embedding model'),
  stt('STT', 'Speech-to-text model'),
  tts('TTS', 'Text-to-speech model');

  const ModelType(this.label, this.spoken);

  /// The badge's text.
  final String label;

  /// What a screen reader is told in place of [label]: the abbreviation
  /// written out.
  final String spoken;

  /// The kind a model that takes [inputs] and gives [output] is, exactly as
  /// the switch below reads it:
  ///
  /// A video counts as pictures here: a checkpoint takes it through its
  /// vision tower, as frames.
  ///
  /// - text: refused with [ModelInput.robotState]; [stt] from sound alone;
  ///   [multimodal] from sound with text or pictures; [vlm] from pictures,
  ///   with text or without; [llm] from text alone; refused from nothing;
  /// - a vector: refused with the robot's state; [multimodalEmbedding] from
  ///   pictures or sound, with text or without; [embedding] from text alone;
  /// - actions: [vla] from text and pictures, with the robot's state or
  ///   without; refused otherwise, so a policy that takes no instruction
  ///   (ACT, Diffusion Policy) is not called a VLA;
  /// - speech: [tts] from text alone.
  ///
  /// Refused for a pairing no kind names, so a new card cannot go out with a
  /// badge that says something its inputs do not.
  static ModelType of(List<ModelInput> inputs, ModelOutput output) {
    final takes = inputs.toSet();
    final text = takes.contains(ModelInput.text);
    final images =
        takes.contains(ModelInput.images) || takes.contains(ModelInput.video);
    final audio = takes.contains(ModelInput.audio);
    final state = takes.contains(ModelInput.robotState);
    final kind = switch (output) {
      ModelOutput.text when state => null,
      ModelOutput.text when audio && !text && !images => stt,
      ModelOutput.text when audio => multimodal,
      ModelOutput.text when images => vlm,
      ModelOutput.text when text => llm,
      ModelOutput.vector when state => null,
      ModelOutput.vector when images || audio => multimodalEmbedding,
      ModelOutput.vector when text => embedding,
      ModelOutput.actions when images && text => vla,
      ModelOutput.speech when text && !images && !audio && !state => tts,
      _ => null,
    };
    if (kind == null) {
      throw StateError(
        'no ModelType takes ${[for (final i in inputs) i.label]} '
        'and gives ${output.label}',
      );
    }
    return kind;
  }

  /// [run]'s kind.
  static ModelType ofRun(MeasuredRun run) => of(run.inputs, run.output);

  /// "Text, Images → Text": what [run] takes and gives, for its page.
  static String takesAndGives(MeasuredRun run) =>
      '${[for (final input in run.inputs) input.label].join(', ')} '
      '→ ${run.output.label}';

  /// The id of the popover a model page's badge opens ([badge]); one badge a
  /// page. A card's badge opens one of its own ([cardPopoverId]).
  static const popoverId = 'kind-name';

  /// The CSS anchor name the badge whose popover is [id] gives itself: [id]
  /// with every character a dashed ident does not take (the `.` a Hub id
  /// can carry) made a hyphen.
  static String anchorOf(String id) =>
      '--${id.replaceAll(RegExp('[^A-Za-z0-9_-]'), '-')}';

  /// The badge, its abbreviation the only thing shown: a button that opens
  /// the written-out name ([spoken]) in the popover [id] (the HTML `popover`
  /// attribute, no script). A screen reader is told that name as the
  /// button's. On a card it sits outside the card's link, as a button inside
  /// a link is not valid HTML, and above the link's overlay ([MeasuredCards]).
  Component badge({String id = popoverId}) => span(classes: 'kind-wrap', [
    button(
      type: ButtonType.button,
      classes: 'kind',
      attributes: {
        'popovertarget': id,
        'style': 'anchor-name: ${anchorOf(id)}',
      },
      [
        span(
          attributes: const {'aria-hidden': 'true'},
          [Component.text(label)],
        ),
        span(classes: 'visually-hidden', [Component.text(spoken)]),
      ],
    ),
    span(
      classes: 'kind-name',
      attributes: {
        'id': id,
        'popover': '',
        'style': 'position-anchor: ${anchorOf(id)}',
      },
      [Component.text(spoken)],
    ),
  ]);

  /// [takesAndGives] as the page shows it: the arrow drawn and hidden from a
  /// screen reader, which is told "to" in its place.
  static List<Component> takesAndGivesComponents(MeasuredRun run) => [
    Component.text([for (final input in run.inputs) input.label].join(', ')),
    ...arrow('to'),
    Component.text(run.output.label),
  ];

  /// An arrow between two words, drawn and hidden from a screen reader, which
  /// is told [said] in its place, as the page's back link hides its ←.
  static List<Component> arrow(String said) => [
    span(attributes: const {'aria-hidden': 'true'}, [Component.text(' → ')]),
    span(classes: 'visually-hidden', [Component.text(' $said ')]),
  ];

  /// The badge's rules besides the pill it shares with the family label
  /// ([ModelFamily.styles]): the muted ink rather than a family's hue, so it
  /// does not read as a second family.
  static List<StyleRule> get styles => [
    css('.kind').styles(color: Brand.muted),
    // A page's badge is a button, drawn as the pill a card's span is.
    css('button.kind').styles(
      raw: const {'background': 'none', 'cursor': 'pointer', 'margin': '0'},
    ),
    css('button.kind:focus-visible').styles(
      raw: const {'outline': '2px solid currentColor', 'outline-offset': '2px'},
    ),
    // Under its badge where the browser anchors one element to another;
    // elsewhere the popover keeps the browser's default, centred on the
    // screen. Each badge names its own anchor in its `style`.
    StyleRule.supports(
      condition: '(anchor-name: --a)',
      styles: [
        css('.kind-name').styles(
          raw: const {
            'inset': 'auto',
            'top': 'anchor(bottom)',
            'left': 'anchor(left)',
            'margin': '0.3rem 0 0',
            'position-try-fallbacks': 'flip-block, flip-inline',
          },
        ),
      ],
    ),
    // The written-out name, shown only once the badge is pressed.
    css('.kind-name').styles(
      raw: const {
        'padding': '0.35rem 0.6rem',
        'border': '1px solid var(--lt-line)',
        'border-radius': '6px',
        'background': 'var(--lt-surface)',
        'color': 'var(--lt-body)',
        'font-size': '0.85rem',
      },
    ),
    // Read by a screen reader, not shown: the card's badge in words.
    css('.visually-hidden').styles(
      raw: const {
        'position': 'absolute',
        'width': '1px',
        'height': '1px',
        'margin': '-1px',
        'padding': '0',
        'overflow': 'hidden',
        'clip': 'rect(0 0 0 0)',
        'white-space': 'nowrap',
        'border': '0',
      },
    ),
    css('.model-tags').styles(
      display: Display.flex,
      flexWrap: FlexWrap.wrap,
      alignItems: AlignItems.center,
      gap: Gap.all(0.35.rem),
    ),
  ];
}

/// A card's or a page's family label and its kind ([ModelType]), on one line.
/// [popover] is the id the kind badge's popover takes.
Component modelTags(
  MeasuredRun run, {
  bool hidden = false,
  String popover = ModelType.popoverId,
}) => div(classes: 'model-tags', [
  ModelFamily.of(run).tag(hidden: hidden),
  ModelType.ofRun(run).badge(id: popover),
]);

/// The family a card's label names, read off the card's name.
///
/// A label is text, coloured by [Brand.familyColors] under the label's CSS
/// name; no vendor's logo. EmbeddingGemma and FunctionGemma are Gemmas;
/// Nemotron 3.5 Bolt, though NVIDIA post-trained it from Gemma 4, is labelled
/// by its own name, which is the one the card shows, and so are SmolVLM2 and
/// InternVL3, whose text decoders are a Llama's and a Qwen2's; LFM2.5-VL is an
/// LFM.
enum ModelFamily {
  gemma('Gemma'),
  qwen('Qwen'),
  lfm('LFM'),
  nemotron('Nemotron'),
  granite('Granite'),
  minicpm('MiniCPM'),
  smolvlm('SmolVLM'),
  internvl('InternVL'),
  smolvla('SmolVLA'),
  groot('GR00T'),
  pi05('π0.5'),
  bge('BGE'),
  whisper('Whisper');

  const ModelFamily(this.label);

  /// The label's text.
  final String label;

  /// The family of [run], by the first word of its card name. Refused for a
  /// name no family claims, so a new card cannot go out unlabelled.
  static ModelFamily of(MeasuredRun run) {
    final first = run.name.split(' ').first;
    for (final (prefix, family) in const [
      ('FunctionGemma', gemma),
      ('EmbeddingGemma', gemma),
      ('Gemma', gemma),
      ('Qwen', qwen),
      ('LFM', lfm),
      ('Nemotron', nemotron),
      ('Granite', granite),
      ('MiniCPM', minicpm),
      ('SmolVLM', smolvlm),
      ('InternVL', internvl),
      ('SmolVLA', smolvla),
      ('GR00T', groot),
      ('π0.5', pi05),
      ('bge', bge),
      ('Whisper', whisper),
    ]) {
      if (first.startsWith(prefix)) return family;
    }
    throw StateError('${run.name} belongs to no ModelFamily; add one');
  }

  /// The label as a component: `<span class="family family-<name>">`.
  ///
  /// [hidden] keeps it out of the accessible name of the card link it sits
  /// in, where the model's own name, which says the family, follows it.
  Component tag({bool hidden = false}) => span(
    classes: 'family family-$name',
    attributes: hidden ? const {'aria-hidden': 'true'} : null,
    [Component.text(label)],
  );

  /// The label's rules, one hue per family ([Brand.familyColors]). Shared by
  /// the cards and the model pages.
  static List<StyleRule> get styles => [
    // The pill, shared with the kind badge ([ModelType.styles]), which
    // takes the muted ink where a label takes its family's hue.
    css('.family, .kind').styles(
      fontFamily: Brand.fontMono,
      fontSize: 0.72.rem,
      letterSpacing: 0.04.em,
      padding: Padding.symmetric(horizontal: 0.45.rem, vertical: 0.05.rem),
      raw: const {
        'border': '1px solid currentColor',
        'border-radius': '999px',
        'align-self': 'flex-start',
        'line-height': '1.5',
      },
    ),
    for (final family in values)
      css(
        '.family-${family.name}',
      ).styles(raw: {'color': 'var(--lt-family-${family.name})'}),
  ];
}

/// One runtime a checkpoint has run on, and the section that says so.
typedef RanOn = ({RunTarget target, String anchor});

/// The runtime a [RunTarget] names, as a page says it: LiteRT-LM runs a
/// language model's and an embedding model's `.litertlm`, ONNX Runtime GenAI
/// a language model's and a Whisper's ONNX folder. A robot policy's files are
/// a plain LiteRT model and an ONNX graph, so on its page the same two read as
/// LiteRT and ONNX Runtime; a Whisper's LiteRT files are plain LiteRT models
/// too. An embedding model's ONNX file is one graph onnxruntime itself runs
/// (bge-small-en-v1.5's `verify`), so its ONNX reads as ONNX Runtime
/// ([labelFor]).
enum RunRuntime {
  litert('LiteRT-LM', 'LiteRT'),
  onnx('ONNX Runtime GenAI', 'ONNX Runtime');

  const RunRuntime(this.label, this.policyLabel);

  /// Its name beside a language model, and an embedding model's `.litertlm`.
  final String label;

  /// Its name beside a robot policy, and an embedding model's ONNX graph.
  final String policyLabel;

  /// Its name beside [run]: a robot policy is converted to [ModelFormat.litert];
  /// a Whisper's `.litertlm` is a container the app reads the graph out of and
  /// runs on LiteRT's CompiledModel, so its LiteRT-LM target reads as LiteRT; a
  /// Whisper's ONNX folders, which give [ModelOutput.text], are
  /// onnxruntime-genai's, a robot policy's graph and an embedding model's,
  /// which do not, are onnxruntime's.
  String labelFor(MeasuredRun run) {
    if (run.formats.contains(ModelFormat.litert)) return policyLabel;
    if (run.inputs case [ModelInput.audio] when this == litert) {
      return policyLabel;
    }
    if (this == onnx && run.output != ModelOutput.text) return policyLabel;
    return label;
  }
}

/// Where a panel says a checkpoint has run: a runtime and a device, named
/// apart, so "CPU" never stands for one runtime and "ONNX (CPU)" for
/// another. Listed in this order, by runtime and then by device.
enum RunTarget {
  cpu(RunRuntime.litert, 'CPU'),
  windowsCpu(RunRuntime.litert, 'Windows CPU'),
  macGpu(RunRuntime.litert, 'Mac GPU'),
  windowsGpu(RunRuntime.litert, 'Windows GPU'),
  linuxGpu(RunRuntime.litert, 'Linux GPU'),
  qualcommNpu(RunRuntime.litert, 'Qualcomm NPU (SM8750)'),
  intelNpu(RunRuntime.litert, 'Intel NPU'),
  onnxCpu(RunRuntime.onnx, 'CPU'),
  onnxWindowsCpu(RunRuntime.onnx, 'Windows CPU'),
  onnxMacGpu(RunRuntime.onnx, 'Mac GPU (WebGPU)'),
  onnxLinuxGpu(RunRuntime.onnx, 'Linux GPU (CUDA)');

  const RunTarget(this.runtime, this.label);

  /// The runtime it ran in.
  final RunRuntime runtime;

  /// The device, as the link's text says it.
  final String label;
}

/// [runs] grouped by runtime, each group in [RunTarget] order: what a panel
/// and a page list under "Where it has run", one line per runtime.
List<(RunRuntime, List<RanOn>)> runsByRuntime(List<RanOn> runs) => [
  for (final runtime in RunRuntime.values)
    if (MeasuredCards.inOrder([
          for (final ran in runs)
            if (ran.target.runtime == runtime) ran,
        ])
        case final mine when mine.isNotEmpty)
      (runtime, mine),
];

/// "Where it has run" as components: a line per runtime, its name and then
/// its devices, each device a link to [hrefOf] its section.
List<Component> whereItHasRun(
  MeasuredRun run,
  String Function(String anchor) hrefOf,
) => [
  for (final (runtime, runs) in runsByRuntime(run.runtimes))
    span(classes: 'ran-on', [
      span(classes: 'ran-on-runtime', [
        Component.text('${runtime.labelFor(run)}: '),
      ]),
      for (final (i, ran) in runs.indexed) ...[
        if (i > 0) Component.text(' · '),
        a(href: hrefOf(ran.anchor), [Component.text(ran.target.label)]),
      ],
    ]),
];

/// The cards of measured runs, each a link to its model's own page.
///
/// One component for every tab of `/models`, so that a language model, an
/// embedding model and a robot policy are presented the same way.
///
/// A card links to its page (`model_page.dart`), which says what the panel
/// below says and shows the section of `MEASUREMENTS.md` that measured the
/// run. The card itself still carries no score. Until the pages existed a card
/// opened a panel, at `<page>#measured-<id>`, and those addresses were shared;
/// the panels are kept, reachable by that fragment alone, so an old link
/// opens what it opened before, with a link to the page added.
///
/// A panel says what the model is and what it is for,
/// names the checkpoint the run actually used -- the Hub id and, where
/// `MEASUREMENTS.md` pins one, the revision -- lists where that checkpoint has
/// run, each runtime a link to the section that ran it, and links to the
/// model on the Hub and to the section that measured it. It
/// carries no score either, for the reason the face of the card carries none:
/// a panel one click deep is still the shortest place there is to quote a
/// verdict, and a reader who wants the number is one link from the table with
/// its interval, its sample size and its refusals next to it.
///
/// The panel opens over the page rather than under the card, and it does it
/// with `:target` -- an old link names the panel's own id, and CSS shows
/// that panel while the URL names it. No `@client` component, no island, no
/// script: the site builds in `static` mode and this page is not the one that
/// ends that. `<dialog>` would have been the semantically right element and
/// needs `showModal()` to behave as one, which is the trade this makes.
///
/// What that costs, said plainly. There is no focus trap and no
/// Escape-to-close, because both are JavaScript; closing is a link, of which
/// there are two -- the scrim behind the panel and the × in its corner -- and
/// both are reachable from the keyboard. Opening a panel puts a fragment in
/// the URL, so a reader who opened one and shared the address shares it open.
/// On paper nothing is open, as before.
///
/// `role="dialog"` labels the element. `aria-modal="true"` does not describe
/// the styling -- it tells assistive tech to treat everything outside as
/// inert, which nothing here makes true; it is set as the same trade as the
/// missing focus trap. `tabindex="-1"` is what makes the panel a focusable
/// area, so navigating to the fragment lands focus on it rather than leaving
/// it on the card behind.
class MeasuredCards extends StatelessComponent {
  const MeasuredCards({
    required this.page,
    required this.label,
    required this.runs,
    super.key,
  });

  /// The path of the page the cards are on. Every page carries
  /// `<base href="/">` (jaspr's `Document.base` default, which the CSP in
  /// firebase.json relies on), so a bare `#fragment` resolves against `/`
  /// and would leave the page; the fragments are prefixed with this.
  final String page;

  /// The line above the cards, saying what they are a list of.
  final String label;

  /// The runs, in the order the cards show them.
  final List<MeasuredRun> runs;

  @override
  Component build(BuildContext context) {
    return div(
      classes: 'measured',
      attributes: const {'id': closeTarget},
      [
        h2(classes: 'measured-label', [Component.text(label)]),
        div(classes: 'measured-cards', [for (final run in runs) _card(run)]),
        for (final run in runs) _modal(run),
      ],
    );
  }

  static const _newTab = {'target': '_blank', 'rel': 'noopener'};

  /// Where both close links point, and the id of the block they land on.
  /// A literal in three places was three chances for a panel that cannot be
  /// closed: `:target` stops matching when the fragment names nothing, so a
  /// renamed container leaves the × and the scrim pointing at dead air while
  /// every test still passes.
  static const closeTarget = 'measured';

  /// The panel's id, and what the card links to. Taken from the Hub id rather
  /// than the display name: the last segments are already unique and are
  /// the thing that identifies the run, while two cards could one day differ
  /// in name alone. The `.` some ids carry is legal in an id and in a
  /// fragment, and is inert only because nothing selects these by id -- the
  /// stylesheet matches on class.
  static String slugFor(MeasuredRun model) =>
      'measured-${model.hubId.split('/').last.toLowerCase()}';

  /// The id the popover of [model]'s card badge takes: unique on the page,
  /// as each card is.
  static String cardPopoverId(MeasuredRun model) => '${slugFor(model)}-kind';

  /// A card: its labels, then the link to its page, which a `::after`
  /// stretches over the whole card so a click anywhere on it follows the
  /// link. The kind badge is a button and so cannot sit inside the link; it
  /// sits before it, above the overlay, and opens its own popover. The link's
  /// name is what it was when the whole card was the link: the model, its
  /// kind written out, what was measured, and what opening it gets you.
  Component _card(MeasuredRun model) => article(classes: 'measured-card', [
    modelTags(model, hidden: true, popover: cardPopoverId(model)),
    a(classes: 'measured-card-link', href: pagePath(page, model), [
      // The family's logo, or its maker's ([ModelLogo]), beside the name.
      // A wordmark is as wide as a name, so it goes above the name, which
      // then keeps one line as it does beside a square logo.
      span(
        classes: ModelLogo.of(model).isWordmark
            ? 'measured-card-head measured-card-head-stacked'
            : 'measured-card-head',
        [
          ModelLogo.of(model).image(classes: 'measured-card-logo'),
          span(classes: 'measured-card-model', [Component.text(model.name)]),
        ],
      ),
      // The badge is outside the link; this says the kind in its name.
      span(classes: 'visually-hidden', [
        Component.text(', ${ModelType.ofRun(model).spoken}'),
      ]),
      span(classes: 'measured-card-how', [Component.text(model.how)]),
      // What opening it gets you. It used to read `checkpoint`, which named
      // one row of the panel rather than the reason to open it.
      span(classes: 'measured-card-more', [
        Component.text('what it is, and what was measured'),
      ]),
    ]),
  ]);

  /// Where [run]'s own page is, for a card on the page at [page]:
  /// `/models/<slug>`, `/models/embeddings/<slug>`, `/models/robots/<slug>`,
  /// `/models/speech/<slug>`.
  static String pagePath(String page, MeasuredRun run) => '$page/${run.slug}';

  /// [runs] in [RunTarget] order, so every panel lists CPUs, then GPUs, then
  /// NPUs, however a card wrote them.
  static List<RanOn> inOrder(List<RanOn> runs) =>
      [...runs]..sort((x, y) => x.target.index.compareTo(y.target.index));

  Component _modal(MeasuredRun model) => div(
    classes: 'measured-modal',
    attributes: {
      'id': slugFor(model),
      'role': 'dialog',
      'aria-modal': 'true',
      // Without this the div is not a focusable area, so the browser's
      // navigate-to-fragment focusing step falls through to the viewport and
      // a screen reader is told a dialog opened while the cursor stays outside
      // it.
      'tabindex': '-1',
      'aria-label':
          '${model.name}: what it is, and the checkpoint this run used',
    },
    [
      a(
        classes: 'measured-modal-scrim',
        href: '$page#$closeTarget',
        attributes: const {'aria-label': 'Close'},
        const [],
      ),
      div(classes: 'measured-modal-box', [
        div(classes: 'measured-modal-head', [
          span(classes: 'measured-modal-title', [Component.text(model.name)]),
          a(
            classes: 'measured-modal-close',
            href: '$page#$closeTarget',
            attributes: const {'aria-label': 'Close'},
            [Component.text('\u00d7')],
          ),
        ]),
        p(classes: 'measured-modal-what', [Component.text(model.what)]),
        div(classes: 'measured-card-fact', [
          span(classes: 'measured-card-key', [Component.text('Checkpoint')]),
          span(classes: 'measured-card-id', [Component.text(model.hubId)]),
        ]),
        if (model.revision case final revision?)
          div(classes: 'measured-card-fact', [
            span(classes: 'measured-card-key', [Component.text('Revision')]),
            span(classes: 'measured-card-id', [Component.text(revision)]),
          ]),
        if (model.runtimes.isNotEmpty)
          div(classes: 'measured-card-fact', [
            span(classes: 'measured-card-key', [
              Component.text('Where it has run'),
            ]),
            span(
              classes: 'measured-card-runs',
              whereItHasRun(
                model,
                (anchor) => siteHomes.hrefFrom(model.slug, anchor),
              ),
            ),
          ]),
        div(classes: 'measured-card-links', [
          a(href: pagePath(page, model), [Component.text('Its page')]),
          a(
            href: 'https://huggingface.co/${model.hubId}',
            attributes: _newTab,
            [Component.text('On Hugging Face')],
          ),
          a(href: siteHomes.hrefFrom(model.slug, model.anchor), [
            Component.text('Scores and intervals for this run'),
          ]),
        ]),
      ]),
    ],
  );

  // Every class here carries the `measured-` prefix, including the
  // cards. jaspr collects each component's `@css` into one stylesheet, so a
  // class name is global: `where_to_run.dart` also styles `.cards` and
  // `.card`, and the two rules landed on the same elements -- whichever the
  // bundle emitted second won each property, which is why that section's
  // cards were drawn with this one's 1rem padding rather than their own
  // 1.4rem. Scoping the names here ends that for these elements, and the
  // `<details>` makes it matter more than it did: the other rule sets
  // `display: flex` and `flex: 1 1 240px`, which would otherwise apply to a
  // disclosure that wants neither.
  @css
  static List<StyleRule> get styles => [
    ...ModelFamily.styles,
    ...ModelType.styles,
    // The page's `<h2>`, drawn as the plain line it was as a `<div>`.
    css('.measured-label').styles(
      color: Brand.muted,
      fontSize: 0.9.rem,
      fontWeight: FontWeight.w400,
      margin: Margin.only(top: Unit.zero, bottom: 0.75.rem),
    ),
    css('.measured-cards').styles(
      display: Display.grid,
      gap: Gap.all(0.75.rem),
      raw: const {
        // auto-fill keeps the empty tracks, so a list of one card is one column
        // wide instead of the page's width.
        'grid-template-columns': 'repeat(auto-fill, minmax(16rem, 1fr))',
      },
    ),
    css('.measured-card').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(0.3.rem),
      padding: Padding.all(1.rem),
      backgroundColor: Brand.surface,
      radius: BorderRadius.circular(0.6.rem),
      border: Border.all(color: Brand.line, width: 1.px),
      cursor: Cursor.pointer,
      raw: const {'position': 'relative'},
    ),
    // The link, laid out as the card's lines were, and stretched over the
    // card by its `::after`, so the whole card follows it.
    css('.measured-card-link').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(0.3.rem),
      raw: const {'text-decoration': 'none', 'color': 'inherit'},
    ),
    css('.measured-card-link::after').styles(
      raw: const {
        'content': "''",
        'position': 'absolute',
        'inset': '0',
        'border-radius': 'inherit',
      },
    ),
    css(
      '.measured-card-link:focus-visible',
    ).styles(raw: const {'outline': 'none'}),
    css('.measured-card:has(.measured-card-link:focus-visible)').styles(
      raw: const {
        'outline': '2px solid var(--lt-muted)',
        'outline-offset': '2px',
      },
    ),
    // The kind badge above the link's overlay, so a press opens the name
    // rather than the page.
    css(
      '.measured-card .kind',
    ).styles(raw: const {'position': 'relative', 'z-index': '1'}),
    // The affordance, as a line of the card rather than a generated
    // `::after`: the old one hung off `summary` and its text was read out on
    // top of the platform's own expanded/collapsed announcement. A link needs
    // no such announcement, so the word can simply be in the card.
    css('.measured-card-more').styles(color: Brand.muted, fontSize: 0.85.rem),
    // The convention the rest of the site uses for a clickable card
    // (`where_to_run.dart`, `nav_bar.dart`, `site_footer.dart`): the border
    // brightens. Without it the only cue that a card is a link was a muted
    // caption -- which is the line this change is about.
    css('.measured-card:hover').styles(
      border: Border.all(color: Brand.muted, width: 1.px),
    ),
    css('.measured-card:hover .measured-card-more').styles(color: Brand.ink),
    // Hidden until the URL names it. `:target` is the whole mechanism -- see
    // the class docstring for what that buys and what it costs.
    css('.measured-modal').styles(raw: const {'display': 'none'}),
    css('.measured-modal:target').styles(
      raw: const {
        'display': 'flex',
        'position': 'fixed',
        'inset': '0',
        'z-index': '50',
        'align-items': 'center',
        'justify-content': 'center',
        'padding': '1.5rem',
      },
    ),
    // The scrim is a link, so clicking beside the panel closes it. It is
    // drawn behind the box by source order, which is why the box is `relative`
    // rather than the scrim being negatively stacked.
    css('.measured-modal-scrim').styles(
      raw: const {
        'position': 'absolute',
        'inset': '0',
        'background': 'rgba(0, 0, 0, 0.45)',
      },
    ),
    css('.measured-modal-box').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(0.6.rem),
      padding: Padding.all(1.25.rem),
      backgroundColor: Brand.surface,
      radius: BorderRadius.circular(0.7.rem),
      border: Border.all(color: Brand.line, width: 1.px),
      raw: const {
        'position': 'relative',
        'width': 'min(30rem, 100%)',
        'max-height': '80dvh',
        'overflow-y': 'auto',
      },
    ),
    // Sticky, because the box scrolls and the head carries the only explicit
    // way out. A one-line description fitted without scrolling; a paragraph
    // does not, and on a short viewport the visitor would have scrolled the
    // close control off the top of the thing they were trying to close. The
    // background is the box's own, so the text passes under it rather than
    // through it.
    css('.measured-modal-head').styles(
      display: Display.flex,
      alignItems: AlignItems.center,
      gap: Gap.all(1.rem),
      backgroundColor: Brand.surface,
      padding: Padding.only(bottom: 0.4.rem),
      raw: const {
        'justify-content': 'space-between',
        'position': 'sticky',
        'top': '0',
      },
    ),
    css(
      '.measured-modal-title',
    ).styles(color: Brand.ink, fontSize: 1.05.rem, fontWeight: FontWeight.w500),
    css('.measured-modal-close').styles(
      color: Brand.muted,
      fontSize: 1.3.rem,
      lineHeight: 1.em,
      raw: const {'text-decoration': 'none'},
    ),
    css(
      '.measured-card-model',
    ).styles(color: Brand.ink, fontSize: 1.05.rem, fontWeight: FontWeight.w500),
    css('.measured-card-head').styles(
      display: Display.flex,
      alignItems: AlignItems.center,
      gap: Gap.all(0.6.rem),
    ),
    css('.measured-card-head-stacked').styles(
      flexDirection: FlexDirection.column,
      alignItems: AlignItems.start,
      gap: Gap.all(0.4.rem),
    ),
    // 32 px files shown at 24 px: a square avatar or a wordmark, its own
    // width at that height.
    css(
      '.model-logo-tile',
    ).styles(raw: const {'background': '#fff', 'padding': '0.15rem'}),
    css('.measured-card-logo').styles(
      raw: const {
        'height': '1.5rem',
        'width': 'auto',
        'max-width': '7rem',
        'border-radius': '0.3rem',
        'flex': 'none',
      },
    ),
    css('.measured-modal-what').styles(
      color: Brand.body,
      fontSize: 0.95.rem,
      // Both sides, not just the bottom. Nothing on this page resets `p`, so
      // the UA's `margin-block-start: 1em` applied -- and inside a flex column
      // margins do not collapse, so the paragraph sat further from the title
      // than from the row under it, which is backwards.
      margin: Margin.only(top: 0.px, bottom: 0.4.rem),
      raw: const {'line-height': '1.55'},
    ),
    css('.measured-card-how').styles(color: Brand.body, fontSize: 0.9.rem),
    css('.measured-card-fact').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      gap: Gap.all(0.1.rem),
    ),
    css('.measured-card-key').styles(color: Brand.muted, fontSize: 0.75.rem),
    css('.measured-card-id').styles(
      color: Brand.body,
      fontFamily: Brand.fontMono,
      fontSize: 0.85.rem,
      raw: const {'overflow-wrap': 'anywhere'},
    ),
    css('.measured-card-runs').styles(
      display: Display.flex,
      flexDirection: FlexDirection.column,
      color: Brand.muted,
      fontSize: 0.85.rem,
    ),
    css('.ran-on-runtime').styles(color: Brand.muted),
    css('.measured-card-runs a').styles(color: Brand.body),
    css('.measured-card-links').styles(
      display: Display.flex,
      flexWrap: FlexWrap.wrap,
      gap: Gap.all(0.9.rem),
      margin: Margin.only(top: 0.25.rem),
      fontSize: 0.85.rem,
    ),
    css('.measured-card-links a').styles(color: Brand.body),
  ];
}
