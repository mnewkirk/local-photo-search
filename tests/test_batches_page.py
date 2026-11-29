"""The /batches page and the pure module it depends on must both be served.

`batch-flow.js` is a separate file precisely so it can be unit-tested (see
frontend/__tests__/batch-flow.test.js). That split only works if the page can
actually load it, and it goes out through web.py's static catch-all rather than
a route of its own — so a change to that catch-all would break the page
silently. Hence the second test.
"""


def test_batches_page_serves(client):
    r = client.get("/batches")
    assert r.status_code == 200
    assert "Ingest batches" in r.text
    # It must pull in the module, not inline a second copy of the logic.
    assert '<script src="/batch-flow.js">' in r.text
    assert r.headers["cache-control"] == "no-cache"


def test_batch_flow_module_is_served(client):
    r = client.get("/batch-flow.js")
    assert r.status_code == 200
    assert "PS.BatchFlow" in r.text
    # Stale JS on a status page would show a stale pipeline.
    assert r.headers["cache-control"] == "no-cache"


def test_maintenance_page_links_to_the_per_batch_view(client):
    assert 'href: \'/batches\'' in client.get("/admin/maintenance").text


def _page(client):
    return client.get("/batches").text


def test_batches_page_has_catchup_card(client):
    html = _page(client)
    for needle in (
        "CatchupCard",
        "Catch-up running",
        "need a fleet",
        "/api/batches/catchup",
        "/api/admin/batch-catchup",
        "Nothing to catch up",
        "not checked yet",
        "catch-up covers all",
    ):
        assert needle in html, needle


def test_catchup_card_polls_with_ps_poll_not_setinterval(client):
    html = _page(client)
    assert "PS.poll(loadCatchup, 30000)" in html
    assert "setInterval(" not in html


def test_catchup_poll_and_launch_errors_are_separate(client):
    html = _page(client)
    assert "setPollErr(null)" in html  # a good poll clears the poll error
    assert "setLaunchErr(null)" in html  # a launch clears the launch error
    assert "setCatchupErr" not in html
    assert html.count("// Page\n") == 1


def test_catchup_launch_reports_kick_only_and_kick_failure(client):
    html = _page(client)
    assert "No worker passes needed — ran the NAS advance only." in html
    assert "NAS advance not started: " in html
    assert "fleet === null" in html and "kick.started === false" in html


def _catchup_card_src(html):
    start = html.index("function CatchupCard(")
    return html[start:html.index("// Page\n", start)]


def test_catchup_card_draws_the_aggregated_flow(client):
    card = _catchup_card_src(_page(client))
    assert "e(Flow," in card and "e(Legend," in card
    assert "BF.applyLiveOverlay(" in card
    assert "'Catch-up — '" in card and "' batches · '" in card and "' ready'" in card
    assert "Last NAS check " in card
    assert "' blocked batches '" in card and "▸" in card
    assert "onSelectBatch(" in card


def test_catchup_live_overlay_polls_with_ps_poll(client):
    html = _page(client)
    assert "/api/batches/catchup/live" in html
    assert "PS.poll(loadCatchupLive, 60000)" in html
    assert "return fetch('/api/batches/catchup/live'" in html
    assert "onSelectBatch: select" in html


def test_catchup_card_draws_live_boxes_and_fleet_queued(client):
    card = _catchup_card_src(_page(client))
    assert "BF.liveOnlySteps(" in card
    assert "NAS steps appear after the next catch-up check." in card
    assert "BF.markFleetQueued(" in card and "d.run.passes" in card


def test_catchup_card_opens_an_all_batches_blocked_panel(client):
    html = _page(client)
    card = _catchup_card_src(html)
    assert "onInspect: props.onInspect" in card
    assert "onInspect: setCatchupInspect" in html
    assert "catchup: true" in html
    panel = html[html.index("function BlockedPanel("):html.index("function CatchupCard(")]
    assert "'/api/batches/catchup'" in panel
    # A re-run asks the NAS for a catch-up check instead of waiting for cron.
    assert "/api/admin/batch-catchup-kick" in panel
    assert "p.batch_id" in panel
