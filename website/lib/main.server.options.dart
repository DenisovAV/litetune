// dart format off
// ignore_for_file: type=lint

// GENERATED FILE, DO NOT MODIFY
// Generated with jaspr_builder

import 'package:jaspr/server.dart';
import 'package:litetune_website/changelog/changelog_page.dart'
    as _changelog_page;
import 'package:litetune_website/docs/docs_overview.dart' as _docs_overview;
import 'package:litetune_website/docs/docs_page.dart' as _docs_page;
import 'package:litetune_website/landing/sections/formats.dart' as _formats;
import 'package:litetune_website/landing/sections/hero.dart' as _hero;
import 'package:litetune_website/landing/sections/nav_bar.dart' as _nav_bar;
import 'package:litetune_website/landing/sections/quick_start.dart'
    as _quick_start;
import 'package:litetune_website/landing/sections/runtimes.dart' as _runtimes;
import 'package:litetune_website/landing/sections/site_footer.dart'
    as _site_footer;
import 'package:litetune_website/landing/sections/what_it_does.dart'
    as _what_it_does;
import 'package:litetune_website/landing/sections/where_to_run.dart'
    as _where_to_run;
import 'package:litetune_website/landing/sections/why_it_exists.dart'
    as _why_it_exists;
import 'package:litetune_website/landing/landing_page.dart' as _landing_page;
import 'package:litetune_website/measurements/measurements_page.dart'
    as _measurements_page;
import 'package:litetune_website/models/measured_cards.dart' as _measured_cards;
import 'package:litetune_website/models/model_page.dart' as _model_page;
import 'package:litetune_website/models/models_page.dart' as _models_page;
import 'package:litetune_website/models/run_it.dart' as _run_it;
import 'package:litetune_website/not_found/not_found_page.dart'
    as _not_found_page;

/// Default [ServerOptions] for use with your Jaspr project.
///
/// Use this to initialize Jaspr **before** calling [runApp].
///
/// Example:
/// ```dart
/// import 'main.server.options.dart';
///
/// void main() {
///   Jaspr.initializeApp(
///     options: defaultServerOptions,
///   );
///
///   runApp(...);
/// }
/// ```
ServerOptions get defaultServerOptions => ServerOptions(
  clientId: 'main.client.dart.js',
  styles: () => [
    ..._changelog_page.ChangelogPage.styles,
    ..._docs_overview.DocsOverview.styles,
    ..._docs_page.DocsPage.styles,
    ..._landing_page.LandingPage.styles,
    ..._formats.Formats.styles,
    ..._hero.Hero.styles,
    ..._nav_bar.NavBar.styles,
    ..._quick_start.QuickStart.styles,
    ..._runtimes.RuntimesStrip.styles,
    ..._site_footer.SiteFooter.styles,
    ..._what_it_does.WhatItDoes.styles,
    ..._where_to_run.WhereToRun.styles,
    ..._why_it_exists.WhyItExists.styles,
    ..._measurements_page.MeasurementsPage.styles,
    ..._measured_cards.MeasuredCards.styles,
    ..._model_page.ModelPage.styles,
    ..._models_page.ModelsPage.styles,
    ..._run_it.RunIt.styles,
    ..._not_found_page.NotFoundPage.styles,
  ],
);
