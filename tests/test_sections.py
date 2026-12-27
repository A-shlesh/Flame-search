"""Short pages, tiny sections and site headers, and the order the first section comes in."""

import asyncio
import time
from dataclasses import replace

import pytest

from engine import rerank
from engine.extract import extract
from engine.models import Document, EngineError, FetchedPage, Hit, Slice
from engine.rank import named_rows, placed_rows
from engine.search import search_for_role
from engine.sections import content, edition, find, outline, tidy, whole_tables

LONG = "The harbour office keeps a record of every crossing and its weather. " * 12


def page(body):
    return tidy(extract(FetchedPage("https://site.test/page", 200, "text/html", body)))


def texts(doc):
    return [item.text for item in doc.slices]


# --- joining ---


def test_short_page_is_one_section_with_its_table():
    table = "<table><tr><th>Day</th><th>Fare</th></tr><tr><td>Sunday</td><td>4</td></tr></table>"
    doc = page(f"<h1>Ferry</h1><p>It sails daily.</p><h2>Fares</h2>{table}<h2>Dogs</h2><p>Free.</p>")
    assert texts(doc) == ["It sails daily.\nFares\nDay | Fare\nSunday | 4\nDogs\nFree."]
    assert (doc.slices[0].kind, doc.slices[0].title) == ("section", "Ferry")


def test_tiny_neighbours_are_joined_and_long_sections_are_not():
    long = f"<h2>History</h2><p>{LONG}</p><h2>Weather</h2><p>{LONG}</p><h2>Storms</h2><p>{LONG}</p>"
    doc = page(f"<h1>Port</h1>{long}<h2>Phone</h2><p>Call 555.</p><h2>Post</h2><p>Box 7.</p>")
    assert [item.title for item in doc.slices] == ["History", "Weather", "Storms, Phone, Post"]
    assert doc.slices[-1].text.endswith("\nPhone\nCall 555.\nPost\nBox 7.")


def test_tables_of_a_longer_page_stay_apart():
    table = "<table><tr><th>Day</th><th>Fare</th></tr><tr><td>Sunday</td><td>4</td></tr></table>"
    doc = page(f"<h1>Port</h1><p>{LONG * 4}</p><h2>Fares</h2><p>In pounds.</p>{table}")
    assert next(item for item in doc.slices if item.kind == "table").text.startswith("Day | Fare")


def test_long_headings_count_as_text():
    body = "".join(f"<h2>{'Harbour ' * 25}{i}</h2><p>Text {i}.</p>" for i in range(200))
    assert len(page(body).slices) > 20


# --- site headers ---


@pytest.mark.parametrize("tag", ["header", "div"])
def test_site_header_is_hidden_and_the_article_comes_first(tag):
    header = f"<{tag}><a href='/'>Shop</a> <a href='/in'>Sign in</a></{tag}>"
    body = f"{header}<main><h1>Kettle</h1><p>{LONG}</p></main><p>Shop</p>"
    doc = page(body)
    assert [item.title for item in doc.slices] == ["Kettle"]
    assert "Shop" in doc.hidden_text and "Sign in" in doc.hidden_text


def test_notices_and_sentences_around_the_article_stay():
    around = "<div>Sign in to view replies</div><div>This page is archived.</div>"
    doc = page(f"{around}<main><h1>Kettle</h1><p>{LONG}</p></main>")
    everything = "\n".join(texts(doc))
    assert "Sign in to view replies" in everything and "archived" in everything


def test_text_outside_the_article_is_never_joined_into_it():
    around = "<div>Our autumn offers end on Sunday night at the main shop.</div>"
    doc = page(f"{around}<main><h1>Kettle</h1><p>Boil water first. {LONG}</p></main>")
    article = next(item for item in doc.slices if "Boil water" in item.text)
    assert "autumn offers" not in article.text and article.title == "Kettle"


def test_a_page_of_only_loose_words_keeps_them():
    assert "Shop" in "\n".join(texts(page("<div>Shop</div><div>Sign in</div>")))


# --- what comes first ---


def section(name, title, text, top="Smith v. Harbour Board"):
    return Slice(name, "section", title, (top, title), text)


OPINION = [
    section("cite", "Smith v. Harbour Board", "Smith v. Harbour Board, 536 F.3d 853 (8th Cir. 2008)"),
    section("refs", "References", "Smith v. Harbour Board, 536 F.3d 853. Pilots and licence law, 12 L. Rev."),
    section("masthead", "Court", "Smith v. Harbour Board was argued in March before three judges."),
    section("holding", "Opinion", "We hold that a pilot may not steer the vessel without a licence."),
]
CASE = "Smith v. Harbour Board, 536 F.3d 853 (8th Cir. 2008) may a pilot steer without a licence"


@pytest.fixture(params=["model", "no model"])
def reader(request, monkeypatch):
    if request.param == "no model":
        monkeypatch.setattr(rerank, "model", lambda: None)
    elif rerank.model() is None:
        pytest.skip("the model is not on this computer")


def test_the_holding_comes_before_titles_citations_and_references(reader):
    ranked = [item.slice_id for item in rerank.order_slices(OPINION, CASE)]
    assert ranked[0] == "holding" and set(ranked[-2:]) == {"cite", "refs"}


def test_a_short_answer_with_a_number_is_not_held_back(reader):
    born = section("born", "Early life", "Born in 1806.", top="John Roebling")
    title = section("title", "John Roebling", "John Roebling", top="John Roebling")
    assert rerank.order_slices([title, born], "birth year of John Roebling")[0] is born


def test_matching_table_row_stays_first(reader):
    rows = "\n".join(f"Item {i} | {i} | {i}" for i in range(50))
    sheet = Slice("t", "table", "Balance Sheets", ("Report", "Balance Sheets"),
                  f" | May 31, 2021\n{rows}\nTotal assets | 377")
    prose = section("p", "Assets", "Our total assets grew in 2021, as we bought ports.", "Report")
    assert rerank.order_slices([prose, sheet], "total assets May 31, 2021")[0] is sheet


# --- only what matters ---


def asked(item, question, *others):
    """What is opened first for a question, on a page with this slice."""
    ranked = rerank.score_slices([item, *others], question)
    return outline(ranked, question)[0]


def table(name, rows, header="Country | Gold | Silver", top="Games"):
    return Slice("t-0123456789", "table", name, (top, name), "\n".join((header, *rows)))


COUNTRIES = [f"{i} | Land{chr(65 + i)} (LN{i}) | {i} | {i + 5}" for i in range(25)]
SHEET = [
    "Current assets: |  | ", "Cash | 1 | 2", "Inventories | 30 | 40", "Total current assets | 50 | 60",
    "Goodwill | 7 | 8", "Total assets | 70 | 80", "Current liabilities: |  | ", *(f"Loan {i} | {i} | {i}" for i in range(30)),
]


def test_only_the_rows_asked_for_with_their_columns_and_group(reader):
    medals = table("Medal table", COUNTRIES, "Rank | Country | Gold | Silver")
    found = asked(medals, "medal table silver for LandC and LandF").text
    assert found == "\n".join(("Rank | Country | Gold | Silver", COUNTRIES[2], COUNTRIES[5]))
    sheet = table("Balance Sheets", SHEET, "(In millions) | May 31, 2021 | May 31, 2020")
    found = asked(sheet, "balance sheets inventories total current assets May 31, 2021").text
    assert found.split("\n") == [sheet.text.split("\n")[0], SHEET[0], SHEET[2], SHEET[3]]


def test_the_table_asked_for_comes_before_tables_with_a_similar_name(reader):
    medals = table("2004 Games medal table", COUNTRIES, "Rank | Country | Gold | Silver")
    changes = table("List of changes by country", ["LandC | +1 | -1", "LandF | 0 | +1"])
    changes = replace(changes, slice_id="t-9999999999")
    assert asked(changes, "2004 Games overall medal table LandC LandF silver", medals).title == medals.title


def test_split_table_is_searched_as_one():
    header = "Name | Number"
    parts = [
        Slice("t-0123456789" + (f"-{n + 1}" if n else ""), "table", f"Codes: {n}", ("Codes",),
              "\n".join((header, *(f"CODE-{n}{i}X | {n}{i}" for i in range(9)))))
        for n in range(4)
    ]
    whole, = whole_tables(parts)
    found = asked(whole, "numbers of CODE-12X and CODE-35X")
    assert found.text == f"{header}\nCODE-12X | 12\nCODE-35X | 35"
    assert found.slice_id == "t-0123456789~0.12.33"


def test_long_section_is_cut_to_whole_paragraphs_on_a_long_page(reader):
    lines = [f"The office keeps record {i} of every crossing and its weather all year." for i in range(18)]
    lines[11] = "A lapsed mooring licence can be renewed within 45 days."
    long = section("s", "Records", "\n".join(lines), top="Port")
    rest = [section(f"r{i}", f"Part {i}", LONG * 4, top="Port") for i in range(12)]
    found = asked(long, "renew a lapsed mooring licence", *rest)
    assert lines[11] in found.text.split("\n") and len(found.text) < 800
    assert set(found.text.split("\n")) <= set(lines)


RELEASES = [
    "Tool 4.0.0 | 2026-02-01", "Tool 3.6.0-rc1 | 2025-02-20", "Tool 3.5.2 | 2025-02-10",
    "Tool 3.5.0 | 2025-01-05", "Tool 3.4.9 | 2024-12-30", "Tool 3.4.0 | 2024-06-01",
    *(f"Tool 2.{i}.0 | 2020-01-0{i}" for i in range(9, 0, -1)),
]


def test_newest_releases_come_newest_first():
    question = "newest Tool 3.x series initial release as of March 1 2025"
    listing = table("Releases", RELEASES, "Version | Release date")
    found = asked(listing, question)
    assert found.text.split("\n") == ["Version | Release date", RELEASES[3], RELEASES[5]]
    notes = [
        section(line, line.replace(" | ", " (released ") + ")", "Notes on what is new.", top="News")
        for line in RELEASES
    ]
    ranked = rerank.score_slices(notes, question)
    assert [item.slice_id for item in outline(ranked, question)[:2]] == [RELEASES[3], RELEASES[5]]
    assert outline(ranked, f"previous to {question}")[0].slice_id == RELEASES[5]


def test_a_summary_and_a_dissent_come_after_the_opinion(reader):
    top = "Doe v. Port"
    case = [
        section("syllabus", "Syllabus", "Held: a pilot must have a licence to steer the vessel.", top),
        section("start", "Opinion", "Justice Roe delivered the opinion of the Court.", top),
        section("ruling", "II", "We hold that no pilot may steer the vessel without a licence.", top),
        section("dissent", "Roe, dissenting", "A pilot may steer the vessel without a licence.", top),
    ]
    question = "Doe v. Port majority opinion pilot steer vessel licence holding"
    assert rerank.order_slices(case, question)[0].slice_id == "ruling"


def test_the_plans_own_price_table_comes_with_its_base_price(reader):
    head, note = "<h1>Pricing</h1>", "<p>The Harbour paid plan has a minimum charge of $5 per month.</p>"
    own = "<h2>Harbour</h2><table><tr><th></th><th>Requests</th></tr><tr><td>Standard</td><td>10 million, then $0.30 per million</td></tr></table>"
    side = "<h2>Lantern logs</h2><table><tr><th></th><th>Harbour paid plan</th></tr><tr><td>Lines</td><td>$0.05 per million</td></tr></table>"
    fine = f"<h2>Fine print</h2><p>The Harbour paid plan is separate from any other plan. {LONG}</p>"
    body = f"<title>Harbour pricing</title>{head}{note}{own}{side}{fine}<h2>Billing</h2><p>{LONG * 9}</p>"
    raw = extract(FetchedPage("https://site.test/page", 200, "text/html", body))
    question = "Harbour paid plan"
    first = outline(rerank.score_slices(whole_tables(tidy(raw).slices), question, raw.title), question, raw.title)[0]
    assert "$5 per month" in first.text and "$0.30 per million" in first.text and "$0.05" not in first.text
    assert find(raw, first.slice_id) == first
    assert find(raw, first.slice_id + "+t-0") is None


@pytest.mark.parametrize("question, row", [
    ("Tarn Bridge opening year history", "Opened | 30 June 1894"),
    ("birth year of the engineer Ada Tarn", "Born | 1815 in Dorn"),
    ("When did Tarn Bridge open?", "Opened | 30 June 1894"),
])
def test_year_of_an_event_is_found_in_the_facts_table(reader, question, row):
    rows = ["Tarn | Tarn", "Opened | 30 June 1894", "Born | 1815 in Dorn", "Height | 120 m (394 ft)", *(f"Fact {i} | {'x' * 30}" for i in range(20))]
    facts = table("Tarn", rows, "Name | Value", top="Tarn")
    prose = section("p", "Visits", "The history show opens each year on 9 May and closes at night.", "Tarn")
    assert asked(facts, question, prose).text.split("\n") == ["Name | Value", row]


def test_a_setting_comes_with_everything_said_about_it():
    first = section("s-0123456789", "Settings", "MIN_WAIT (0x01):\nThe shortest wait.\nMAX_SAIL (0x02):\nThe largest sail.")
    more = section("s-0123456789-2", "Settings", "The initial value is 16.\nOther values are an error.\nMAX_CREW (0x03):\nPeople.")
    found = asked(more, "MAX_SAIL initial value and error", first)
    assert found.text == "MAX_SAIL (0x02):\nThe largest sail.\nThe initial value is 16.\nOther values are an error."
    assert found.slice_id == "s-0123456789~2-3+s-0123456789-2~0-1"


def article(name, lead, more):
    """An article with a facts table: the page before tidy() and its title."""
    facts = "<table><tr><th colspan=2>NAME</th></tr><tr><th>Born</th><td>12 June 1806 Dorn</td></tr><tr><th>Children</th><td>3</td></tr></table>"
    top = "<div>61 languages</div><div>Edit links</div><div>From Harbourpedia, the free encyclopedia</div>"
    body = f"<title>{name} - Encyclopedia</title><h1>{name}</h1>{top}{facts.replace('NAME', name)}<p>{lead}</p>{more}<h2>Legacy</h2><p>{LONG * 9}</p>"
    return extract(FetchedPage("https://site.test/page", 200, "text/html", body))


def first_of(raw, question):
    slices = whole_tables(tidy(raw).slices)
    first = outline(rerank.score_slices(slices, question, raw.title), question, raw.title, slices)[0]
    assert find(raw, first.slice_id) == first
    return content(first)


def test_an_article_opens_with_its_first_paragraph_the_fact_and_no_page_header(reader):
    lead = "Ada Tarn (12 June 1806 – 1 May 1869) was a Dornish engineer who designed the Tarn Bridge and other works."
    more = "<h2>Naming</h2><p>The Tarn Observatory was launched on 9 May 1950 and is named after her, as the port decided.</p>"
    opened = first_of(article("Ada Tarn", lead, more), "biography birth year of the engineer and launch of the observatory")
    assert opened.startswith(f"Ada Tarn\n\n{lead}\nBorn | 12 June 1806 Dorn")
    assert "launched on 9 May 1950" in opened
    assert "languages" not in opened and "Edit links" not in opened and "Children" not in opened


def test_empty_cells_never_move_a_value_to_another_column():
    sheet = table("Balance Sheet", ["Current assets |  | ", "Inventories | 30 | 40", "Loans |  | 9"], " | Oct 1, 2023 | Oct 2, 2022")
    assert content(sheet).split("\n")[2:] == [
        "Balance Sheet | Oct 1, 2023 | Oct 2, 2022", "Current assets", "Inventories | 30 | 40", "Loans | (blank) | 9",
    ]
    codes = table("Codes", [" | CODE-A | 10 | ", " | CODE-B | 11 | "], "Alias | Name | Number | Note")
    assert content(codes).split("\n")[2:] == ["Name | Number", "CODE-A | 10", "CODE-B | 11"]


def test_the_courts_conclusion_comes_before_what_a_party_argues(reader):
    top = "Doe v. Port"
    case = [
        section("start", "Opinion", "Justice Roe delivered the opinion of the Court.", top),
        section("claim", "I", "The pilots contend that separate harbour schools for pilots cannot be equal.", top),
        section("ruling", "II", "We conclude that separate harbour schools for pilots have no place.", top),
    ]
    question = "Doe v. Port majority opinion separate harbour schools pilots equal holding"
    assert rerank.order_slices(case, question)[0].slice_id == "ruling"


def test_a_named_section_that_was_split_opens_whole(reader):
    first = section("s-0123456789", "Setting sail", "A master may set sail at dawn. " + LONG, "Port")
    more = section("s-0123456789-2", "Setting sail", "The usual share of sail is 10%.", "Port")
    rest = [section(f"r{i}", f"Part {i}", LONG * 4, top="Port") for i in range(12)]
    page_order = [first, more, *rest]
    ranked = rerank.score_slices(page_order, "setting sail share")
    found = outline(ranked, "setting sail share", "", page_order)[0]
    assert found.text == f"{first.text}\n{more.text}"


def site(title, body):
    return extract(FetchedPage("https://site.test/page", 200, "text/html", f"<title>{title}</title>{body}"))


def test_the_date_asked_for_is_added_to_a_long_first_paragraph(reader):
    lead = "The Tarn Museum is a museum in Dorn, housed in a station built from 1898 to 1900. " + "It holds many paintings. " * 40
    more = f"<h2>Collection</h2><p>In 1952 a store opened nearby. {LONG}</p><h2>History</h2><p>Work took years. The museum was officially opened in December 1986 by the mayor. {LONG}</p>"
    opened = first_of(article("Tarn Museum", lead, more), "Tarn Museum officially opened as museum year history")
    assert "The museum was officially opened in December 1986 by the mayor." in opened
    assert len(opened) < 1100 and "In 1952" not in opened


def test_an_announcement_comes_before_a_list_of_other_news(reader):
    news = "".join(f"<p>Tool {v}.0.0 Released. Posted on {d} Dec 2026.</p>" for v, d in ((4, 1), (5, 2), (6, 3)))
    raw = site("Tool 3.3.0 Released", f"<h1>Tool 3.3.0 Released</h1><p>Posted on 25 Dec 2023</p><p>We are pleased to announce Tool 3.3.0. {LONG}</p><h2>Recent News</h2>{news}<h2>Fixes</h2><p>{LONG * 9}</p>")
    opened = first_of(raw, "previous to newest Tool 3.x initial stable release as of January 31 2025")
    assert "25 Dec 2023" in opened and "2026" not in opened


def test_what_holds_from_which_version_is_shown_together(reader):
    raw = site("Generic lists", f"<h1>Generic lists</h1><p>{LONG * 9}</p><h2>Annotations</h2><p>{LONG} Starting with Harbour 3.7, annotations can name list types directly. {LONG}</p><h2>Runtime</h2><p>{LONG} Starting with Harbour 3.9, list types work at runtime. {LONG}</p>")
    opened = first_of(raw, "generic list types runtime version and annotations")
    assert "Harbour 3.7" in opened and "Harbour 3.9" in opened and len(opened) < 400


def test_a_general_question_gets_the_main_limits_prices_or_safeguards(reader):
    rows = lambda *lines: "<table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in line) + "</tr>" for line in lines) + "</table>"
    limits = site("Pier quotas", f"<h1>Pier quotas</h1><h2>Micro piers</h2>{rows(('Resource', 'Quota'), ('Memory allocated across all micro piers', '800 GB'), ('Longest name', '9 letters'))}<h2>Functions</h2>{rows(('Resource', 'Quota'), ('Function memory', '10 GB'), ('Function timeout', '15 minutes'), ('Tags', '50'))}<p>{LONG * 9}</p>")
    opened = first_of(limits, "Pier launch review")
    assert "Function memory | 10 GB" in opened and "Function timeout | 15 minutes" in opened and "micro" not in opened
    prices = site("Pier pricing", f"<h1>Pier pricing</h1><p>Pay for what you use. {LONG}</p><h2>Example 1</h2><p>The request price is $0.20 per million requests and the free tier provides 1 million requests per month.</p><p>{LONG * 9}</p>")
    assert "$0.20 per million requests" in first_of(prices, "Pier launch review")
    safety = site("Pier security", f"<h1>Pier security</h1><p>{LONG * 9}</p><h2>Design</h2><p>Each customer runs in an isolated process of its own.</p><h2>Updates</h2><p>We apply security patches within 24 hours.</p>")
    opened = first_of(safety, "Pier launch review")
    assert "isolated process" in opened and "within 24 hours" in opened


def test_a_measure_is_found_in_a_sentence(reader):
    lead = "The Tarn Tower is a tower in Dorn. " + "It is a well known sight. " * 40
    more = f"<h2>Works</h2><p>{LONG} The tower is 120 m tall. {LONG}</p><h2>Rivals</h2><p>Many people like how it looks. {LONG}</p>"
    assert "The tower is 120 m tall." in first_of(article("Tarn Tower", lead, more), "How tall is Tarn Tower?")


def test_the_sentence_that_links_two_people_is_shown(reader):
    lead = "The Tarn Bridge is a bridge in Dorn. " + "It is a well known sight. " * 40
    more = f"<h2>Works</h2><p>{LONG} Plans led to a bridge designed by Ada Fern. The chief engineer, her son Tom Fern, finished it. {LONG}</p>"
    opened = first_of(article("Tarn Bridge", lead, more), "Tarn Bridge original designer mother of chief engineer")
    assert "designed by Ada Fern. The chief engineer, her son Tom Fern, finished it." in opened


def test_free_amounts_come_from_the_section_that_covers_most(reader):
    plans = (f"<h2>Reserved</h2><p>CPU - First 900 vCPU-seconds free per month</p><p>{LONG * 6}</p>"
             f"<h2>On demand</h2><p>CPU - First 500 vCPU-seconds free per month</p><p>Requests - 7 million requests free per month</p><p>{LONG * 6}</p>")
    page = site("Pier pricing", f"<h1>Pier pricing</h1>{plans}<h2>Rates</h2><p>The price is $0.20 per million requests.</p><p>{LONG * 9}</p>")
    opened = first_of(page, "Pier launch review")
    assert "7 million requests" in opened and "First 500" in opened and "First 900" not in opened and "$0.20 per million" in opened


def test_safeguards_name_the_real_barrier_and_whose_keys_encrypt(reader):
    page = site("Pier security", f"<h1>Pier security</h1><p>{LONG * 9}</p><h2>Design</h2><p>The sandbox isolates code from other customers.</p>"
                "<p>Each instance of a workload is sandboxed by a virtual machine monitor.</p><h2>Keys</h2><p>Encryption at rest, customer managed keys, audits</p>"
                "<p>You can optionally use a customer managed key to encrypt your data at rest.</p>")
    opened = first_of(page, "Pier launch review")
    assert "virtual machine monitor" in opened and "You can optionally use a customer managed key" in opened


def test_whose_key_comes_with_what_it_encrypts(reader):
    page = site("Pier security", f"<h1>Pier security</h1><p>{LONG * 9}</p><h2>Keys</h2><p>{LONG} Ship logs are encrypted at rest. "
                f"You can give a key for those logs. This customer managed key can be set at any time. {LONG}</p>")
    assert "Ship logs are encrypted at rest. You can give a key for those logs. This customer managed key" in first_of(page, "Pier launch review")


def test_a_companys_results_table_beats_prose_about_it(reader):
    top = "Fern Corp annual report 2024"
    prose = [section(f"p{i}", "Risks", f"How much revenue we report in fiscal 2024 may differ from fiscal 2023. {LONG}", top) for i in range(4)]
    results = table("SUMMARY RESULTS OF OPERATIONS", ["Revenue | $245 | $211", "Operating income | 109 | 88"], "(In millions) | 2024 | 2023", top)
    parts = table("SEGMENT RESULTS OF OPERATIONS", ["Operating income |  | ", "Pumps | 49 | 37", "Valves | 40 | 34"], "(In millions) | 2024 | 2023", top)
    best = lambda question: rerank.score_slices([*prose, results, parts], question, top)[0].item.title
    assert best("How much more revenue did Fern report in fiscal 2024 than in fiscal 2023?") == results.title
    assert best("Which Fern business segment earned the most operating income in fiscal 2024?") == parts.title


def test_an_event_keeps_the_day_on_the_line_above(reader):
    lines = "".join(f"<p>May {n} 2024</p><p>Brief number {n} of the harbour pilots was filed with the clerk.</p>" for n in range(10, 28))
    page = site("Docket 24-1", f"<h1>Docket 24-1</h1>{lines}<p>Jun 28 2024</p><p>Judgment reversed by the court.</p><p>{LONG * 9}</p>")
    opened = first_of(page, "judgment reversed by the court")
    assert "Jun 28 2024" in opened


def test_the_passage_the_web_search_found_is_added_to_the_first_section(reader):
    from engine.sections import best_lines, with_told
    page = site("Fern Tower", f"<h1>Fern Tower</h1><p>{LONG * 9}</p><h2>Works</h2><p>The tower cost 4,120 crowns to build in Dorn harbour. {LONG}</p>")
    slices = tidy(page).slices
    told = "The tower cost 4,120 crowns to build in Dorn harbour."
    first = with_told([slices[0]], slices, told, "Fern Tower cost")[0]
    assert "4,120 crowns" in first.text and find(page, first.slice_id) == first
    copy = Slice("w-1", "section", "Passage", ("Passage",), "It has 77 steps in all.")
    assert "77 steps" in with_told([slices[0]], slices, copy.text, "Fern Tower steps", copy)[0].text
    long = " ".join(f"Room {n} has a window over the harbour." for n in range(80)) + " The bell weighs 900 kg."
    assert "900 kg" in best_lines(long, "how much does the bell weigh") and len(best_lines(long, "bell weigh")) <= 1100


# --- the model ---


def test_model_that_fails_or_is_slow_leaves_the_usual_order(monkeypatch):
    class Broken:
        def score(self, *_):
            raise RuntimeError

    monkeypatch.setattr(rerank, "model", lambda: None)
    usual = rerank.order_slices(OPINION, CASE)
    monkeypatch.setattr(rerank, "model", Broken)
    assert rerank.order_slices(OPINION, CASE) == usual
    if rerank._load():
        monkeypatch.setattr(rerank, "model", rerank._load)
        monkeypatch.setattr(rerank, "SECONDS", 0)
        assert rerank.order_slices(OPINION, CASE) == usual


def test_missing_model_file_turns_the_reranker_off(monkeypatch, tmp_path):
    monkeypatch.setattr(rerank, "FOLDER", tmp_path)
    rerank._load.cache_clear()
    try:
        assert rerank.model() is None and rerank.order_slices(OPINION, CASE)
    finally:
        rerank._load.cache_clear()


def test_words_are_split_like_the_model_expects(tmp_path):
    words = ["[UNK]", "[CLS]", "[SEP]", "cafe", "un", "##known", "$", "5", "日", "本"]
    (tmp_path / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    vocabulary = rerank._Vocabulary(tmp_path / "vocab.txt")
    assert vocabulary.encode("Café un\u00adknown $5 日本 zzz", 99) == [3, 4, 5, 6, 7, 8, 9, 0]
    assert vocabulary.encode("cafe cafe cafe", 2) == [3, 3]


# --- searching again ---


def search(answers, role=None):
    """Run a search whose tries give `answers` in turn. An exception is raised, "slow" hangs."""
    asked = []

    async def lookup(query):
        asked.append(query)
        answer = answers[min(len(asked), len(answers)) - 1]
        if answer == "slow":
            await asyncio.sleep(9)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return asyncio.run(search_for_role(lookup, "ferry", role, timeout=0.1)), asked


HITS = [Hit("https://a.test/", "Ferry")]


@pytest.mark.parametrize("first", ["slow", EngineError("internal", "Busy.")])
def test_failed_search_is_tried_once_more(first):
    assert search([first, HITS]) == (HITS, ["ferry", "ferry"])


def test_refused_search_is_not_repeated():
    with pytest.raises(EngineError):
        search([EngineError("blocked", "No."), HITS])


def test_other_variants_are_used_when_one_times_out():
    hits, asked = search(["slow", HITS, HITS], role="engineer")
    assert hits == HITS and len(asked) == 3


def test_search_that_keeps_failing_gives_the_error_in_time():
    started = time.monotonic()
    with pytest.raises(EngineError):
        search(["slow"])
    assert time.monotonic() - started < 1


# --- court cases and grouped tables ---


def test_a_docket_starts_with_its_decisive_steps():
    def step(day, text):
        return f"<p>{day}</p><p>{text}</p>"

    briefs = "".join(step(f"Feb {n:02} 2031", f"Brief amicus curiae of Fern {n} filed. {LONG}") for n in range(1, 9))
    head = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in (
        ("No. 30-7", "No. 30-7"), ("Title:", "Alder v. Beacon"), ("Docketed:", "January 9, 2031"), ("Lower Ct:", "Court of Dunes")))
    doc = page(f"<h1>Docket for 30-7</h1><table>{head}</table>" + step("Jan 07 2031", "Petition for a writ of certiorari filed.")
               + briefs + step("Mar 03 2031", "Argued. For petitioners: A. Oak.") + step("Jun 05 2031", "Judgment AFFIRMED. Elm, J., delivered the opinion.")
               + step("Jul 07 2031", "Judgment Issued."))
    first = outline(rerank.score_slices(doc.slices, "When was judgment issued?", doc.title), "When was judgment issued?", doc.title, doc.slices)[0]
    for told in ("Court of Dunes", "Jan 07 2031\nPetition", "Mar 03 2031\nArgued", "Jun 05 2031\nJudgment", "Jul 07 2031\nJudgment Issued."):
        assert told in first.text
    assert "amicus" not in first.text and find(doc, first.slice_id).text == first.text


def test_the_rows_of_a_group_named_in_the_question():
    rows = "".join(f'<tr><th colspan="3">{name}</th></tr><tr><td>Seats</td><td>{n}</td><td>{n + 1}</td></tr>'
                   f"<tr><td>Change in seats</td><td>{n + 40}</td><td>0</td></tr>" for n, name in enumerate(
                       ("Alderland", "Beechland", "Cedarland", "Fernland", "West Fernland", "Heathland", "Ivyland", "Larchland"), 10))
    doc = page(f"<h1>Seats</h1><p>{LONG * 4}</p><table><tr><th>State</th><th>2030</th><th>2020</th></tr>{rows}</table>")
    query = "How many seats did Fernland get in 2030?"
    first = outline(rerank.score_slices(doc.slices, query, doc.title), query, doc.title, doc.slices)[0]
    assert "Fernland" in first.text and "Seats | 13 | 14" in first.text and "Cedarland" not in first.text and "West" not in first.text


# --- facts a reader needs to be sure ---


def shown_first(body, question):
    raw = extract(FetchedPage("https://site.test/page", 200, "text/html", body))
    slices = whole_tables(tidy(raw).slices)
    first = outline(rerank.score_slices(slices, question, raw.title), question, raw.title, slices)[0]
    assert content(find(raw, first.slice_id)) == content(first)
    return content(first)


def test_official_page_starts_with_the_launch():
    results = "Results of the Marlow Telescope are told in many launch year papers on the mission history. "
    body = (
        "<title>Marlow Telescope</title><h1>Marlow Telescope</h1><h2>About</h2>"
        "<p>The Marlow Telescope (formerly DUSK) was launched into space from Port Fern on 3 May 2031.</p>"
        f"<h2>Results</h2><p>{results}{LONG}</p><p>{LONG}</p><h2>Visits</h2>" + f"<p>{LONG}</p>" * 9
    )
    assert "3 May 2031" in shown_first(body, "Marlow Telescope launch year mission history")


def test_a_line_of_a_timeline_is_no_first_paragraph():
    body = (
        "<title>A timeline of Marlow</title><h1>A timeline of Marlow</h1><h2>1700s</h2>"
        f"<p>1764: The old Marlow hall burns down, and a new one was built in its place.</p><p>{LONG}</p>"
        "<h2>1600s</h2><p>1636: Marlow is founded by a vote of the town, the first year in its history.</p>"
        + f"<h2>Other</h2><p>{LONG}</p>" * 9
    )
    assert "1636" in shown_first(body, "Marlow year founded history")


@pytest.mark.parametrize("value", ["10.2 m (33 ft)", "0.5 arcsec[2]", "4 kg (9 lb)[11]"])
def test_a_measure_is_no_heading(value):
    assert content(Slice("s-1", "section", value, ("Marlow", value), "Text.")) == "Marlow\n\nText."
    assert content(Slice("s-1", "section", "3 Results", ("Marlow", "3 Results"), "Text.")).startswith("3 Results")


def test_limits_come_with_the_sentence_that_raises_them():
    body = (
        "<title>Limits - Fernhost Jobs docs</title><h1>Limits</h1><table><tr><th>Feature</th><th>Free</th><th>Paid</th></tr>"
        "<tr><td>CPU time</td><td>5 ms</td><td>7 min</td></tr><tr><td>Memory</td><td>64 MB</td><td>96 MB</td></tr></table>"
        f"<h2>Time</h2><p>Jobs stop after 20 seconds. You can raise this limit to 7 minutes.</p><p>{LONG}</p>"
        + f"<h2>Other</h2><p>{LONG}</p>" * 9
    )
    shown = shown_first(body, "Fernhost Jobs paid plan")
    assert "CPU time | 5 ms | 7 min" in shown and "Jobs stop after 20 seconds. You can raise this limit to 7 minutes." in shown


def test_encryption_page_gives_whose_key_it_is():
    body = (
        "<title>Data encryption at rest for Fernhost</title><h1>Data encryption at rest for Fernhost</h1>"
        f"<p>Fernhost always encrypts files.</p><p>{LONG}</p>"
        f"<p>You can optionally use a customer managed key to encrypt your notes.</p><p>{LONG * 3}</p>"
    )
    shown = shown_first(body, "Fernhost launch review")
    assert "customer managed key to encrypt your notes" in shown and "harbour" not in shown


@pytest.mark.parametrize("title, cover, name", [
    ("Proceedings of the Fern Meeting (FERN 2031)", "Welcome", "FERN 2031"),
    ("Proceedings of the 9th Meeting", "Interfern 2031", "Interfern 2031"),
    ("Proceedings of the 9th Meeting", "May 2031", ""),
    ("Proceedings of the 9th Meeting", "Published in Fern 2031 by us", ""),
])
def test_part_of_a_yearly_pdf_names_its_edition(title, cover, name):
    part = Slice("s-p2-1", "section", "Papers", ("Papers", "page 2"), "In total 40 papers, more than at FERN 2030.")
    doc = Document("https://a.test/x.pdf", 200, title, None, (Slice("s-p1-1", "section", "", (), cover), part), is_pdf=True)
    assert edition(doc) == name
    assert content(part, edition(doc)).split("\n")[0] == " > ".join(filter(None, (name, "Papers (page 2)")))
    assert edition(replace(doc, is_pdf=False)) == ""


# --- places in a ranking ---

RANKING = ["Pos. | Pilot | Team | Pts", *(f"{n} | {name} | {team} | {90 - n * 5.5}" for n, (name, team) in enumerate([
    ("Ada FernFER", "Oak"), ("Tom Reed", "Elm"), ("José Peña", "Oak"), ("Ida Moss", "Ash"), ("Kai Birch", "Elm"),
    ("Lea Thorn", "Ash"), ("Max Sedge", "Yew")], 1)), "Pos. | Pilot | Team | Pts"]


@pytest.mark.parametrize("question, rows", [
    ("How many points did the runner-up earn?", {0, 1, 2, 3}),
    ("Who placed third in the 2012 standings?", {0, 2, 3, 4}),
    ("Which Elm pilot finished fifth?", {0, 4, 5, 6}),
    ("Who finished directly ahead of Moss?", {0, 3, 4, 5}),
    ("Who finished right behind Jose Pena?", {0, 2, 3, 4}),
    ("Who finished between Reed and Birch?", {0, 2, 3, 4, 5}),
    ("What was the margin between first and second?", {0, 1, 2}),
    ("Who finished last?", {0, 6, 7}),
    ("How many points did Ida Moss earn?", set()),
    ("When did Oak win its first title in the First Division last year?", set()),
])
def test_a_place_in_words_gives_its_row_and_the_ones_next_to_it(question, rows):
    assert placed_rows(RANKING, question) == rows


def test_only_a_column_of_places_is_a_ranking():
    races = ["Round | Town", "1 | Oakham", "2 | Elmton", "3 | Ashby"]
    assert placed_rows(races, "Which town came third?") == set()


def test_accents_and_short_codes_do_not_hide_a_name():
    assert set(named_rows(RANKING, "points of Jose Pena")) == {3} and set(named_rows(RANKING, "points of Ada Fern")) == {1}


def test_the_ranking_comes_before_text_about_it():
    rows = "".join(f"<tr><td>{'</td><td>'.join(row.split(' | '))}</td></tr>" for row in RANKING[:-1])
    doc = page(f"<h1>Fern Cup</h1><h2>Pilots</h2><p>{LONG * 9}</p><table>{rows}</table>"
               f"<h2>Runner-up</h2><p>The runner-up of the standings earns points. {LONG}</p>")
    query = "How many points did the runner-up earn in the standings?"
    first = outline(rerank.score_slices(whole_tables(doc.slices), query), query)[0]
    assert first.kind == "table" and "Tom Reed" in first.text


def test_a_question_on_two_releases_shows_the_day_of_the_pages_own():
    doc = page(f"<h1>Fernlang 3.2.0</h1><p>Release date: Oct. 2, 2023</p><p>{LONG * 9}</p><h2>Changes since 3.1</h2><p>{LONG * 9}</p>")
    query = "How many days passed between Fernlang 3.1.0 and 3.2.0?"
    assert "Oct. 2, 2023" in outline(rerank.score_slices(doc.slices, query), query, "Fernlang 3.2.0", doc.slices)[0].text


def test_a_birth_is_shown_from_a_page_of_facts():
    body = (
        "<title>Ada Fern - Facts</title><h1>Ada Fern</h1><h2>Facts</h2><p>Ada Fern</p><p>Born: 8 May 1828, Dorn, Alderland</p><p>Prize share: 1/2</p>"
        f"<h2>Founder of the Moss Society</h2><p>The founder of the Moss Society had her birth town in mind. {LONG}</p>" + f"<h2>More</h2><p>{LONG}</p>" * 9
    )
    assert "Born: 8 May 1828" in shown_first(body, "Moss Society founder birth award year")


def test_a_section_of_many_parts_can_still_be_opened(reader):
    from engine.sections import MOST_PARTS, together, with_told
    page = site("Fern Tower", "<h1>Fern Tower</h1>" + "".join(f"<h2>Part {n}</h2><p>Room {n} of the tower holds {n}00 old maps of Dorn harbour. {LONG}</p>" for n in range(12)))
    slices = tidy(page).slices
    first = together(list(slices[: MOST_PARTS - 1]))
    told = " ".join(f"Room {n} of the tower holds {n}00 old maps of Dorn harbour." for n in range(9, 12))
    shown = with_told([first], slices, told, "old maps in room 10")[0]
    assert find(page, shown.slice_id) == shown


def test_the_known_day_of_a_release_is_shown_first():
    from engine import sources
    query = "newest Fernhost release as of March 1 2031 official announcement"
    sources._asked[query] = sources.Release("Fernhost", "4.2", "2031-02-20", "fernhost.test")
    body = ("<title>Fernhost blog</title><h1>Fernhost blog</h1>" + f"<h2>Older</h2><p>{LONG}</p>" * 9
            + "<h2>Fernhost 4.2 is here</h2><p>Feb. 20, 2031 by the Fernhost team</p><p>We are happy to announce Fernhost 4.2 today.</p>")
    assert "Feb. 20, 2031" in shown_first(body, query)


def test_an_opinion_shows_the_sentence_closest_to_the_claim(reader):
    query = "Oak v. Elm, 300 F.3d 100 (9th Cir. 2002) the operator materially helps those who copy maps"
    top = "Oak v. Elm"
    parts = [section(f"p{n}", f"Part {n}", f"The operator and the maps were discussed on day {n}. {LONG}", top) for n in range(6)]
    parts.append(section("key", "Holding", f"{LONG} We agree that the operator materially helps those who copy the maps. {LONG}", top))
    first = outline(rerank.score_slices(parts, query, top), query, top, parts)[0]
    assert "the operator materially helps those who copy the maps" in first.text


def test_the_row_of_the_host_comes_from_the_list_not_from_the_box():
    box = "<table><tr><td>Location</td><td>Dorn, Great Alder</td></tr><tr><td>Most gold medals</td><td>Beechland (46)</td></tr></table>"
    rows = "".join(f"<tr><td>{n}</td><td>{name}</td><td>{40 - n}</td><td>{n}</td><td>{n}</td></tr>" for n, name in enumerate(("Beechland", "Cedarland", "Great Alder*", "Dunes", "Elmland"), 1))
    body = f"<title>2031 Games medal table</title><h1>2031 Games medal table</h1>{box}<p>{LONG * 6}</p><h2>Medals</h2><table><tr><th>Rank</th><th>Nation</th><th>Gold</th><th>Silver</th><th>Bronze</th></tr>{rows}</table>"
    assert "3 | Great Alder* | 37" in shown_first(body, "2031 Dorn Games overall medal table Great Alder gold medals country row")


def test_the_version_at_the_top_of_a_proposal_is_shown():
    body = f"<title>FEP 7 - Named moss</title><h1>FEP 7 - Named moss</h1><p>Status:</p><p>Final</p><p>Fern-Version:</p><p>3.8</p><h2>Abstract</h2><p>This proposal names moss. {LONG}</p>" + f"<h2>More</h2><p>{LONG}</p>" * 9
    assert "Fern-Version:\n3.8" in shown_first(body, "accepted named moss proposal Fern version")


def test_a_short_page_lists_all_its_sections(reader):
    parts = [section(f"s{n}", f"Part {n}", f"Fact {n} about the harbour shop and its malt. " * 6, "Shop") for n in range(6)]
    assert len(outline(rerank.score_slices(parts, "harbour shop malt", "Shop"), "harbour shop malt", "Shop", parts)) == 6
