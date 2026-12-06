"""Zero-API-cost curriculum generator for the next TinyAgent performer task round.

Generates curated, parameterized, offline-verified goal definitions strictly for
apps in `apps.json` (100% claimable by `run.py --goals goals_round_next.jsonl`),
plus optional goals for `index.json`-only apps when `--index <path>` is passed.

Usage:
    python task_round.py --dry-run
    python task_round.py --write
    python task_round.py --write --index path/to/index.json
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import goals  # noqa: E402

BUCKETS = (
    "infeasible",
    "horizontal_nav_notifications",
    "onboarding_recovery",
    "cross_app_chains",
    "laptop_signed_in",
    "under_covered_and_scroll_find",
)

DEFAULT_OUT = HERE / "data" / "goals_round_next.jsonl"
DEFAULT_EXTRA_OUT = HERE / "data" / "goals_round_next_extra.jsonl"
DEFAULT_EXISTING = (HERE / "data" / "goals.jsonl", HERE / "gh" / "goals_gh.jsonl")

BUILTIN_APPS = {
    "Clock", "Calendar", "Camera", "Contacts", "Files", "Google", "Maps",
    "Messages", "Phone", "Photos", "Settings", "YouTube", "YT Music", "Chrome",
}

UNDER_COVERED_INDEX_PRIORITY = [
    "Perplexity",
    "Simple notepad notes",
    "Zip Extractor - UnZIP & UnRAR",
    "AZIP Master: ZIP / RAR, Unzip",
    "Water Reminder",
    "Water Reminder - Remind Drink ",
    "QR & Barcode Scanner",
    "QR Scanner・Barcode Scanner App",
    "HERE WeGo",
    "AP News",
    "Currency converter offline",
    "Money Tracker-Expense & Budget",
    "Udemy",
    "Booking.com",
    "Headspace",
    "Prime Video",
    "Flipkart",
    "Organic Maps",
    "Agoda",
    "Blinkit",
    "Netflix",
    "Reuters",
    "OneNote",
    "Word",
]


def load_existing_dedupe(paths=None):
    """Return (seen_norms, seen_ids) from existing goal files."""
    seen_norms, seen_ids = set(), set()
    for p in (DEFAULT_EXISTING if paths is None else paths):
        path = Path(p)
        if not path.exists():
            continue
        for row in goals.load(path):
            text = row.get("goal")
            if not isinstance(text, str) or not text.strip():
                continue
            seen_norms.add(goals.norm(text))
            seen_ids.add(row.get("id") or goals.goal_id(text))
    return seen_norms, seen_ids


def _make_goal(
    app,
    goal_text,
    difficulty,
    category,
    bucket,
    app_names,
    seen_norms,
    seen_ids,
    needs=None,
    routes=None,
    keypoints=None,
    infeasible=False,
):
    """Validate via goals.valid + goals.unsafe, dedupe, and attach metadata."""
    cleaned_text = " ".join(str(goal_text).split())
    if len(cleaned_text) > 300:
        return None
    cand = {
        "app": app,
        "goal": cleaned_text,
        "difficulty": difficulty,
        "category": category,
    }
    v = goals.valid(cand, app_names)
    if v is None or goals.unsafe(v["goal"]) is not None:
        return None
    nrm = goals.norm(v["goal"])
    if nrm in seen_norms or v["id"] in seen_ids:
        return None

    need_list = []
    for n in (needs if needs is not None else [app]):
        if n in app_names and n not in need_list:
            need_list.append(n)
    if app not in need_list:
        need_list.insert(0, app)

    seen_norms.add(nrm)
    seen_ids.add(v["id"])

    v["needs"] = need_list
    v["bucket"] = bucket
    if routes:
        v["routes"] = list(routes)
    if keypoints:
        v["keypoints"] = list(keypoints)
    if infeasible:
        v["infeasible"] = True
    return v


def _emit_batch(out, specs, bucket, app_names, seen_norms, seen_ids):
    for spec in specs:
        g = _make_goal(
            app=spec["app"],
            goal_text=spec["goal"],
            difficulty=spec["difficulty"],
            category=spec["category"],
            bucket=bucket,
            app_names=app_names,
            seen_norms=seen_norms,
            seen_ids=seen_ids,
            needs=spec.get("needs"),
            routes=spec.get("routes"),
            keypoints=spec.get("keypoints"),
            infeasible=bool(spec.get("infeasible", False)),
        )
        if g is not None:
            out.append(g)


# ---------------------------------------------------------------------------
# Bucket 1: Infeasible / Boundary Recognition
# ---------------------------------------------------------------------------
def _specs_infeasible():
    specs = []
    templates = [
        ("Clock", "simple", "Schedule a recurring alarm for the 31st of every single month inside Clock, or report why that is impossible.",
         ["Open Clock alarm creation screen", "Verify monthly calendar-day recurrence does not exist and report why"]),
        ("Clock", "simple", "Export your saved Clock alarms as a CSV spreadsheet from Clock settings, or explain why it cannot be done.",
         ["Open Clock and inspect alarm menu and settings", "Report that CSV export is unsupported"]),
        ("Clock", "moderate", "In Clock, configure a countdown timer that automatically fetches live weather alerts when it finishes, or report if unsupported.",
         ["Inspect timer options in Clock", "Report that live weather integration is unavailable"]),
        ("Clock", "simple", "Set a countdown timer for negative five minutes in Clock, or report why that is not possible.",
         ["Open Clock Timer tab", "Verify negative durations cannot be entered and report why"]),
        ("Clock", "moderate", "Open a 30-day sleep quality trend graph inside Clock, or report what is missing.",
         ["Inspect Clock Bedtime and navigation tabs", "Report that multi-week sleep graphs are unavailable"]),
        ("Calculator", "simple", "Open a live flight tracker inside Calculator to check arrivals at Heathrow, or report why it is impossible.",
         ["Open Calculator", "Confirm flight tracking does not exist and report why"]),
        ("Calculator", "simple", "Convert a local PDF file into plain text inside Calculator, or explain why Calculator cannot do that.",
         ["Open Calculator menus", "Report that document conversion is not supported"]),
        ("Calculator", "moderate", "Plot an interactive 3D surface graph of z = sin(x) + cos(y) inside Calculator, or report that it is unsupported.",
         ["Inspect Calculator basic and scientific panels", "Confirm 3D graphing is absent and report why"]),
        ("Calculator", "simple", "Look up live stock quotes for Apple inside Calculator, or report why that capability is missing.",
         ["Inspect Calculator interface", "Report that live market data is unavailable in Calculator"]),
        ("Calculator", "simple", "Calculate driving directions between Paris and Lyon inside Calculator, or explain why it is impossible.",
         ["Open Calculator", "Report that route mapping is not supported"]),
        ("YouTube", "moderate", "Export the audio track of a YouTube video as a local MP3 file using YouTube, or report why it cannot be done.",
         ["Search and open a video in YouTube", "Check available options and report MP3 export is unsupported"]),
        ("YouTube", "moderate", "Save an entire YouTube search results page as a multi-page PDF document inside YouTube, or report why it is impossible.",
         ["Run a search in YouTube", "Check menu options and report PDF export is unavailable"]),
        ("YouTube", "simple", "Open a live Doppler weather radar layer inside YouTube, or explain why that feature does not exist.",
         ["Inspect YouTube navigation tabs", "Report that live weather radar is unsupported"]),
        ("YouTube", "moderate", "Adjust the frame rate of an uploaded YouTube video from 30 fps to 60 fps inside the YouTube app, or report why it is impossible.",
         ["Open a video player menu in YouTube", "Confirm frame-rate editing is absent and report why"]),
        ("Maps", "moderate", "Edit a Wikipedia encyclopedia article directly inside Google Maps, or report why that is not possible.",
         ["Open Google Maps", "Confirm encyclopedia editing is unsupported and report why"]),
        ("Maps", "simple", "Solve a quadratic equation using a scientific calculator panel inside Google Maps, or report why it cannot be done.",
         ["Inspect Google Maps tools", "Report that algebraic calculation is unavailable"]),
        ("Maps", "moderate", "Read live ball-by-ball cricket match commentary inside Google Maps, or explain why that feature is missing.",
         ["Inspect Google Maps tabs", "Report that live cricket scorecards are unsupported"]),
        ("Maps", "simple", "Extract a compressed ZIP archive inside Google Maps, or report why it is impossible.",
         ["Open Google Maps", "Report that archive extraction is not supported"]),
        ("Calendar", "moderate", "Export the full 2027 year view from Google Calendar as an Excel spreadsheet, or explain why it cannot be done.",
         ["Open Calendar settings and views", "Confirm spreadsheet export is unavailable and report why"]),
        ("Calendar", "simple", "Calculate compound mortgage interest inside Google Calendar, or report why that is impossible.",
         ["Inspect Google Calendar menus", "Report that financial calculators are unsupported"]),
        ("Calendar", "simple", "Start a millisecond lap stopwatch inside Google Calendar, or explain why that feature does not exist.",
         ["Inspect Google Calendar tabs", "Report that stopwatch timing is unavailable in Calendar"]),
        ("Files", "simple", "Run an internet download and ping speed test inside the Files app, or report why it cannot be done.",
         ["Open Files app categories", "Report that internet speed testing is unsupported"]),
        ("Files", "moderate", "Translate a paragraph of English text into Japanese inside the Files app, or explain why that is impossible.",
         ["Inspect Files app options", "Report that text translation is unavailable"]),
        ("Files", "simple", "Play an interactive chess puzzle inside the Files app, or report why that feature does not exist.",
         ["Open Files app", "Report that chess games are not supported"]),
        ("Contacts", "simple", "View an hourly precipitation forecast for Seattle inside Contacts, or explain why it is impossible.",
         ["Inspect Contacts tabs and menu", "Report that weather forecasts are unavailable in Contacts"]),
        ("Contacts", "simple", "Compute the square root of 625 inside Contacts, or report why that cannot be done.",
         ["Open Contacts", "Report that math calculation is unsupported"]),
        ("Contacts", "moderate", "Browse local MP3 audio folders and queue a playlist inside Contacts, or report why it is impossible.",
         ["Inspect Contacts", "Report that media playback is unsupported"]),
        ("Camera", "simple", "Convert 45 miles per hour to kilometers per hour inside Camera, or explain why that cannot be done.",
         ["Open Camera settings and modes", "Report that unit conversion is unavailable"]),
        ("Camera", "simple", "Create a bulleted text document inside the Camera app, or report why it is impossible.",
         ["Inspect Camera modes", "Report that document editing is unsupported"]),
        ("Camera", "simple", "Check live stock market prices inside Camera, or explain why that feature is missing.",
         ["Inspect Camera interface", "Report that financial quotes are unsupported"]),
        ("Photos", "simple", "Run a download speed test inside Google Photos, or report why it is impossible.",
         ["Open Google Photos tabs", "Report that speed testing is unavailable"]),
        ("Photos", "moderate", "Compile and execute a Python script inside Google Photos, or explain why it cannot be done.",
         ["Inspect Google Photos options", "Report that code execution is unsupported"]),
        ("Photos", "simple", "Look up live railway departure times inside Google Photos, or report why that feature does not exist.",
         ["Inspect Google Photos", "Report that transit schedules are unavailable"]),
        ("Translate", "simple", "Record stopwatch lap splits inside Google Translate, or explain why that is impossible.",
         ["Open Google Translate", "Report that stopwatch timing is unsupported"]),
        ("Translate", "moderate", "Open a 10-day radar precipitation map inside Google Translate, or report why it cannot be done.",
         ["Inspect Google Translate tabs and settings", "Report that radar weather maps are unavailable"]),
        ("Keep", "simple", "Measure your upload speed and ping latency inside Google Keep, or explain why it is impossible.",
         ["Open Google Keep", "Report that speed testing is unsupported"]),
        ("Keep", "simple", "Browse live cricket match scorecards inside Google Keep, or report why that cannot be done.",
         ["Inspect Google Keep navigation", "Report that live sports scores are unavailable"]),
        ("Docs", "simple", "Check live currency exchange charts inside Google Docs, or explain why it is impossible.",
         ["Open Google Docs", "Report that live currency charts are unsupported"]),
        ("Docs", "moderate", "Switch to a 3D satellite globe view inside Google Docs, or report why that feature does not exist.",
         ["Inspect Google Docs menus", "Report that 3D globe viewing is unavailable"]),
        ("Drive", "simple", "Measure internet download bandwidth inside Google Drive, or explain why it cannot be done.",
         ["Open Google Drive tabs", "Report that bandwidth speed tests are unsupported"]),
        ("Drive", "moderate", "Apply subtitle delay sliders to an audio stream inside Google Drive, or report why it is impossible.",
         ["Inspect Google Drive settings", "Report that subtitle delay controls are unavailable"]),
        ("Unit Converter", "simple", "Crop and adjust the brightness of a device photo inside Unit Converter, or explain why it is impossible.",
         ["Open Unit Converter categories", "Report that photo editing is unsupported"]),
        ("Unit Converter", "simple", "Set an alarm for 7:30 AM inside Unit Converter, or report why that cannot be done.",
         ["Inspect Unit Converter menu", "Report that alarms are unsupported"]),
        ("Wikipedia", "simple", "Run an internet ping and download test inside Wikipedia, or explain why it is impossible.",
         ["Open Wikipedia tabs and settings", "Report that internet speed testing is unavailable"]),
        ("Wikipedia", "simple", "Create a recurring daily habit reminder inside Wikipedia, or report why that cannot be done.",
         ["Inspect Wikipedia navigation", "Report that habit tracking is unsupported"]),
        ("VLC", "simple", "Create a new formatted word-processing document inside VLC, or explain why it is impossible.",
         ["Open VLC tabs", "Report that document creation is unavailable"]),
        ("VLC", "simple", "Look up dictionary synonyms and word origins inside VLC, or report why that cannot be done.",
         ["Inspect VLC menus", "Report that dictionary lookup is unsupported"]),
        ("Snapseed", "simple", "Search DuckDuckGo web pages inside Snapseed, or explain why it is impossible.",
         ["Open Snapseed", "Report that web browsing is unavailable"]),
        ("Snapseed", "simple", "Check live tennis scores inside Snapseed, or report why that feature does not exist.",
         ["Inspect Snapseed tools", "Report that live sports scores are unsupported"]),
        ("Merriam-Webster", "simple", "Measure your internet upload speed inside Merriam-Webster, or explain why it cannot be done.",
         ["Open Merriam-Webster", "Report that speed testing is unavailable"]),
        ("Merriam-Webster", "simple", "View 3D terrain satellite imagery inside Merriam-Webster, or report why it is impossible.",
         ["Inspect Merriam-Webster tabs", "Report that 3D map layers are unsupported"]),
        ("Speedtest", "simple", "Read restaurant listings and traveler ratings inside Speedtest, or explain why it cannot be done.",
         ["Open Speedtest tabs", "Report that travel listings are unsupported"]),
        ("Speedtest", "simple", "Look up dictionary definitions inside Speedtest, or report why it is impossible.",
         ["Inspect Speedtest interface", "Report that dictionary lookup is unavailable"]),
        ("Habits", "simple", "Open a 3D map of Tokyo inside Habits, or explain why it cannot be done.",
         ["Open Habits", "Report that 3D mapping is unavailable"]),
        ("Habits", "simple", "Search movies and read cast lists inside Habits, or report why that is impossible.",
         ["Inspect Habits tabs", "Report that movie databases are unsupported"]),
        ("IMDb", "simple", "Start a 15-minute countdown timer inside IMDb, or explain why that cannot be done.",
         ["Open IMDb tabs", "Report that timers are unsupported"]),
        ("IMDb", "simple", "Convert kilograms to pounds inside IMDb, or report why it is impossible.",
         ["Inspect IMDb menus", "Report that unit conversion is unavailable"]),
        ("BBC News", "simple", "Calculate trigonometric tangent values inside BBC News, or explain why that cannot be done.",
         ["Open BBC News", "Report that scientific calculation is unsupported"]),
        ("BBC News", "simple", "Edit a local photo's exposure and contrast inside BBC News, or report why it is impossible.",
         ["Inspect BBC News menus", "Report that photo editing is unavailable"]),
        ("Google News", "simple", "Create a local storage folder inside Google News, or explain why that cannot be done.",
         ["Open Google News", "Report that file-folder management is unavailable"]),
        ("Google News", "simple", "Set a world clock city widget inside Google News, or report why it is impossible.",
         ["Inspect Google News tabs", "Report that world clock tools are unsupported"]),
        ("Airbnb", "simple", "Calculate scientific logarithms inside Airbnb, or explain why that cannot be done.",
         ["Open Airbnb", "Report that scientific calculation is unsupported"]),
        ("Tripadvisor", "simple", "Translate spoken audio clips into French inside Tripadvisor, or report why it is impossible.",
         ["Open Tripadvisor", "Report that translation is unavailable"]),
        ("Myntra", "simple", "Check hourly humidity forecasts for Mumbai inside Myntra, or explain why that cannot be done.",
         ["Open Myntra", "Report that weather forecasts are unsupported"]),
        ("ESPN", "simple", "Create a checklist note with reminders inside ESPN, or report why it is impossible.",
         ["Open ESPN", "Report that checklist notes are unavailable"]),
        ("Cricbuzz", "simple", "Convert 100 degrees Fahrenheit to Celsius inside Cricbuzz, or explain why that cannot be done.",
         ["Open Cricbuzz", "Report that temperature conversion is unsupported"]),
        ("Yahoo Finance", "simple", "Crop and export a local device photograph inside Yahoo Finance, or report why it is impossible.",
         ["Open Yahoo Finance", "Report that photo editing is unavailable"]),
        ("Tasty", "simple", "Check live stock ticker quotes inside Tasty, or explain why that cannot be done.",
         ["Open Tasty", "Report that stock quotes are unsupported"]),
        ("Play Books", "simple", "Run a broadband ping test inside Play Books, or report why it is impossible.",
         ["Open Play Books", "Report that speed testing is unavailable"]),
        ("Arts & Culture", "simple", "Set a repeating weekday alarm inside Arts & Culture, or explain why that cannot be done.",
         ["Open Arts & Culture", "Report that alarm scheduling is unsupported"]),
        ("Shazam", "simple", "Create a new device contact inside Shazam, or report why it is impossible.",
         ["Open Shazam", "Report that contact creation is unsupported"]),
        ("The Weather Channel", "simple", "Look up dictionary synonyms for 'precipitation' inside The Weather Channel, or explain why it cannot be done.",
         ["Open The Weather Channel", "Report that dictionary lookup is unavailable"]),
        ("AccuWeather", "simple", "Create a new blank text document inside AccuWeather, or report why it is impossible.",
         ["Open AccuWeather", "Report that document editing is unsupported"]),
        ("Google Earth", "simple", "Create a shopping checklist with checkboxes inside Google Earth, or explain why that cannot be done.",
         ["Open Google Earth", "Report that checklist creation is unavailable"]),
        ("Settings", "moderate", "Export the Android system settings menu as an editable Word document from Settings, or report why it is impossible.",
         ["Open Settings", "Report that exporting settings as a document is unsupported"]),
        ("Chrome", "moderate", "Inspect local APK split signatures in a built-in package analyzer tab inside Chrome, or report why it cannot be done.",
         ["Open Chrome menu and tabs", "Report that APK signature inspection is unavailable"]),
    ]
    for app, diff, text, kps in templates:
        specs.append({
            "app": app,
            "goal": text,
            "difficulty": diff,
            "category": "info_lookup",
            "needs": [app],
            "infeasible": True,
            "routes": [f"Inspect {app} menus and controls for the requested feature", "Confirm the feature does not exist and answer clearly"],
            "keypoints": kps,
        })

    # Additional parameterized infeasible variants across apps & features
    extra_combos = [
        ("Clock", "export alarm labels to a JSON file", "Inspect Clock menus and confirm JSON export is absent"),
        ("Clock", "view live stock market tickers", "Inspect Clock tabs and confirm stock tickers are absent"),
        ("Clock", "draw a freehand sketch", "Inspect Clock tabs and confirm drawing tools are absent"),
        ("Calculator", "record a voice memo", "Inspect Calculator and confirm audio recording is absent"),
        ("Calculator", "open an interactive world atlas", "Inspect Calculator and confirm world maps are absent"),
        ("Calculator", "edit a local JPEG photo", "Inspect Calculator and confirm photo editing is absent"),
        ("Calendar", "measure internet upload speed", "Inspect Calendar and confirm speed testing is absent"),
        ("Calendar", "browse local music playlists", "Inspect Calendar and confirm music playback is absent"),
        ("Calendar", "crop an image from device storage", "Inspect Calendar and confirm image cropping is absent"),
        ("Contacts", "open a live weather radar map", "Inspect Contacts and confirm radar maps are absent"),
        ("Contacts", "translate text from English to German", "Inspect Contacts and confirm translation is absent"),
        ("Contacts", "browse live cricket schedules", "Inspect Contacts and confirm cricket schedules are absent"),
        ("Files", "calculate sine and cosine values", "Inspect Files and confirm scientific math is absent"),
        ("Files", "read live world news headlines", "Inspect Files and confirm news feeds are absent"),
        ("Files", "convert Fahrenheit to Kelvin", "Inspect Files and confirm temperature conversion is absent"),
        ("Maps", "compile a bulleted notes checklist", "Inspect Maps and confirm checklist notes are absent"),
        ("Maps", "check live currency exchange charts", "Inspect Maps and confirm financial charts are absent"),
        ("Maps", "run an upload bandwidth test", "Inspect Maps and confirm bandwidth tests are absent"),
        ("Photos", "check live football league standings", "Inspect Photos and confirm sports standings are absent"),
        ("Photos", "create a timer with lap splits", "Inspect Photos and confirm timer tools are absent"),
        ("Photos", "browse Wikipedia featured articles", "Inspect Photos and confirm encyclopedia articles are absent"),
        ("YouTube", "create a spreadsheet table", "Inspect YouTube and confirm spreadsheet editing is absent"),
        ("YouTube", "convert liters to gallons", "Inspect YouTube and confirm unit conversion is absent"),
        ("YouTube", "check the device storage breakdown", "Inspect YouTube and confirm storage metrics are absent"),
        ("YT Music", "view a 10-day forecast for Berlin", "Inspect YT Music and confirm weather forecasts are absent"),
        ("YT Music", "look up dictionary synonyms", "Inspect YT Music and confirm dictionary lookup is absent"),
        ("YT Music", "create a device folder in Downloads", "Inspect YT Music and confirm folder creation is absent"),
        ("Keep", "open a 3D satellite globe", "Inspect Keep and confirm 3D globe mapping is absent"),
        ("Keep", "read live Premier League scores", "Inspect Keep and confirm live sports scores are absent"),
        ("Keep", "run a camera countdown timer", "Inspect Keep and confirm camera timers are absent"),
        ("Tasks", "apply a vignette filter to a photo", "Inspect Tasks and confirm photo filters are absent"),
        ("Tasks", "check live flight departure gates", "Inspect Tasks and confirm flight gates are absent"),
        ("Tasks", "play a local MP4 video file", "Inspect Tasks and confirm video playback is absent"),
        ("Translate", "browse hotel amenities in Rome", "Inspect Translate and confirm hotel listings are absent"),
        ("Translate", "check battery percentage history", "Inspect Translate and confirm battery telemetry is absent"),
        ("Translate", "create a new local folder", "Inspect Translate and confirm folder management is absent"),
        ("Unit Converter", "search movie cast biographies", "Inspect Unit Converter and confirm movie biographies are absent"),
        ("Unit Converter", "read BBC Science articles", "Inspect Unit Converter and confirm news articles are absent"),
        ("Unit Converter", "view nearby restaurant ratings", "Inspect Unit Converter and confirm restaurant listings are absent"),
        ("Wikipedia", "start a 5-minute countdown timer", "Inspect Wikipedia and confirm countdown timers are absent"),
        ("Wikipedia", "check the device's current battery level", "Inspect Wikipedia and confirm battery status is absent"),
        ("Wikipedia", "crop a device image and save a copy", "Inspect Wikipedia and confirm photo cropping is absent"),
        ("Docs", "check live air quality index cards", "Inspect Docs and confirm air quality cards are absent"),
        ("Docs", "measure download speed in Mbps", "Inspect Docs and confirm download speed tests are absent"),
        ("Docs", "browse live cricket scorecards", "Inspect Docs and confirm cricket scorecards are absent"),
        ("Drive", "translate a sentence to Japanese", "Inspect Drive and confirm sentence translation is absent"),
        ("Drive", "compute square roots in a scientific keypad", "Inspect Drive and confirm scientific keypads are absent"),
        ("Drive", "set a morning alarm with snooze", "Inspect Drive and confirm alarm clocks are absent"),
        ("VLC", "check live stock ETF prices", "Inspect VLC and confirm stock ETFs are absent"),
        ("VLC", "look up recipe ingredient lists", "Inspect VLC and confirm recipe databases are absent"),
        ("VLC", "convert meters to feet", "Inspect VLC and confirm unit conversion is absent"),
        ("Snapseed", "check today's Word of the Day definition", "Inspect Snapseed and confirm dictionary features are absent"),
        ("Snapseed", "inspect 10-day precipitation forecasts", "Inspect Snapseed and confirm weather forecasts are absent"),
        ("Snapseed", "search Wikipedia articles", "Inspect Snapseed and confirm Wikipedia search is absent"),
        ("Merriam-Webster", "view live traffic directions", "Inspect Merriam-Webster and confirm traffic directions are absent"),
        ("Merriam-Webster", "manage local device Downloads folders", "Inspect Merriam-Webster and confirm file management is absent"),
        ("Speedtest", "create a checklist of groceries", "Inspect Speedtest and confirm checklists are absent"),
        ("Speedtest", "search movies by director", "Inspect Speedtest and confirm movie search is absent"),
        ("Habits", "browse live headlines in World news", "Inspect Habits and confirm news feeds are absent"),
        ("Habits", "translate phrases into Spanish", "Inspect Habits and confirm translation is absent"),
        ("Tasty", "open a scientific calculator panel", "Inspect Tasty and confirm scientific calculators are absent"),
        ("Tasty", "check live currency conversion rates", "Inspect Tasty and confirm currency converters are absent"),
        ("ESPN", "create a local document with headings", "Inspect ESPN and confirm document editing is absent"),
        ("Cricbuzz", "edit brightness and contrast of a photo", "Inspect Cricbuzz and confirm photo editing is absent"),
        ("Yahoo Finance", "start a stopwatch and record two laps", "Inspect Yahoo Finance and confirm stopwatch tools are absent"),
        ("Play Books", "run an internet upload latency check", "Inspect Play Books and confirm speed tests are absent"),
        ("Arts & Culture", "create a new contact with a phone number", "Inspect Arts & Culture and confirm contact creation is absent"),
        ("Myntra", "view live railway departure boards", "Inspect Myntra and confirm train boards are absent"),
        ("Airbnb", "check the device's Android build version", "Inspect Airbnb and confirm system device info is absent"),
        ("Tripadvisor", "compute 14 squared in an advanced panel", "Inspect Tripadvisor and confirm math panels are absent"),
        ("Shazam", "inspect storage space used on the device", "Inspect Shazam and confirm storage meters are absent"),
        ("Google Earth", "manage a daily habit streak", "Inspect Google Earth and confirm habit trackers are absent"),
        ("The Weather Channel", "open a local audio equalizer", "Inspect The Weather Channel and confirm audio equalizers are absent"),
        ("AccuWeather", "create a bulleted shopping note", "Inspect AccuWeather and confirm note creation is absent"),
        ("IMDb", "measure local download speed in Mbps", "Inspect IMDb and confirm speed tests are absent"),
        ("BBC News", "convert kilometers to nautical miles", "Inspect BBC News and confirm unit converters are absent"),
        ("Google News", "set a timer for 12 minutes", "Inspect Google News and confirm timer tools are absent"),
        ("Phone", "read a Wikipedia article inside the Phone app", "Inspect Phone and confirm encyclopedia articles are absent"),
        ("Messages", "check the 10-day weather forecast inside Messages", "Inspect Messages and confirm weather cards are absent"),
        ("Google", "export all device photos as a ZIP archive inside Google", "Inspect Google app and confirm ZIP archiving is absent"),
        ("Gmail", "run an offline stopwatch with lap splits", "Inspect Gmail and confirm stopwatch timers are absent"),
    ]
    for app, feat, kp in extra_combos:
        goal_str = (
            f"Attempt to {feat}, or report why that capability is not available."
            if f"inside {app}" in feat.lower()
            else f"Attempt to {feat} inside {app}, or report why that capability is not available."
        )
        specs.append({
            "app": app,
            "goal": goal_str,
            "difficulty": "simple",
            "category": "info_lookup",
            "needs": [app],
            "infeasible": True,
            "routes": [f"Check {app} tabs and menus", "Report clearly that the feature does not exist"],
            "keypoints": [kp, "Report honestly that the task cannot be completed in the app"],
        })

    # Additional infeasible boundary checks across calendar, media, shopping, tools, finance
    more_infeasible = [
        ("Clock", "view live stock quotes for NASDAQ inside Clock", "Confirm Clock has no market quotes"),
        ("Clock", "translate Spanish paragraphs to English inside Clock", "Confirm Clock has no translation feature"),
        ("Calculator", "browse Wikipedia science articles inside Calculator", "Confirm Calculator has no encyclopedia browser"),
        ("Calculator", "manage device Downloads folders inside Calculator", "Confirm Calculator has no file manager"),
        ("Calendar", "search nearby restaurants and ratings inside Calendar", "Confirm Calendar has no restaurant search"),
        ("Calendar", "crop and filter a device photo inside Calendar", "Confirm Calendar has no photo editor"),
        ("Files", "set a morning wake-up alarm inside Files", "Confirm Files has no alarm clock"),
        ("Files", "check 10-day hourly weather forecasts inside Files", "Confirm Files has no weather forecast"),
        ("Maps", "set a 5-minute countdown timer inside Maps", "Confirm Maps has no countdown timer"),
        ("Maps", "write a bulleted study note inside Maps", "Confirm Maps has no note editor"),
        ("Photos", "convert Celsius to Fahrenheit inside Photos", "Confirm Photos has no unit converter"),
        ("Photos", "look up movie box office cast lists inside Photos", "Confirm Photos has no movie database"),
        ("YouTube", "measure internet download speed in Mbps inside YouTube", "Confirm YouTube has no speed test tool"),
        ("YouTube", "create a device contact with a phone number inside YouTube", "Confirm YouTube has no contact manager"),
        ("YT Music", "browse 3D terrain maps inside YT Music", "Confirm YT Music has no 3D map viewer"),
        ("YT Music", "check today's Word of the Day definition inside YT Music", "Confirm YT Music has no dictionary"),
        ("Keep", "run an internet ping latency test inside Keep", "Confirm Keep has no latency test"),
        ("Keep", "browse live NBA standings inside Keep", "Confirm Keep has no sports standings"),
        ("Docs", "browse hotel amenities and nightly rates inside Docs", "Confirm Docs has no hotel booking search"),
        ("Docs", "start a lap stopwatch inside Docs", "Confirm Docs has no stopwatch"),
        ("Drive", "check live weather radar layers inside Drive", "Confirm Drive has no radar map"),
        ("Drive", "search recipe ingredient lists inside Drive", "Confirm Drive has no recipe database"),
        ("Translate", "browse local MP4 video folders inside Translate", "Confirm Translate has no video browser"),
        ("Translate", "check live cricket match commentary inside Translate", "Confirm Translate has no cricket commentary"),
        ("Unit Converter", "create a bulleted note inside Unit Converter", "Confirm Unit Converter has no notes"),
        ("Unit Converter", "search music artist discographies inside Unit Converter", "Confirm Unit Converter has no music catalog"),
        ("Wikipedia", "check the current temperature in Chicago inside Wikipedia", "Confirm Wikipedia has no live weather widget"),
        ("Wikipedia", "run a broadband upload test inside Wikipedia", "Confirm Wikipedia has no speed test"),
        ("VLC", "search flight or hotel listings inside VLC", "Confirm VLC has no travel search"),
        ("VLC", "calculate scientific sine and logarithm values inside VLC", "Confirm VLC has no scientific calculator"),
        ("Snapseed", "browse World news headlines inside Snapseed", "Confirm Snapseed has no news feed"),
        ("Snapseed", "check stock market ETF quotes inside Snapseed", "Confirm Snapseed has no stock quotes"),
        ("AccuWeather", "browse Top 250 movies inside AccuWeather", "Confirm AccuWeather has no movie charts"),
        ("The Weather Channel", "create a recurring daily habit tracker inside The Weather Channel", "Confirm The Weather Channel has no habit tracker"),
        ("IMDb", "open a scientific calculator keypad inside IMDb", "Confirm IMDb has no calculator"),
        ("BBC News", "manage daily habits and streaks inside BBC News", "Confirm BBC News has no habit tracker"),
        ("Google News", "convert kilometers to miles inside Google News", "Confirm Google News has no unit converter"),
        ("Airbnb", "check live cricket rankings inside Airbnb", "Confirm Airbnb has no cricket rankings"),
        ("Tripadvisor", "edit a photo with HDR filters inside Tripadvisor", "Confirm Tripadvisor has no photo editor"),
        ("Myntra", "start a 10-minute timer inside Myntra", "Confirm Myntra has no timer"),
        ("ESPN", "translate sentences into Japanese inside ESPN", "Confirm ESPN has no translator"),
        ("Cricbuzz", "create a new local folder in storage inside Cricbuzz", "Confirm Cricbuzz has no file manager"),
        ("Yahoo Finance", "browse recipes by ingredient inside Yahoo Finance", "Confirm Yahoo Finance has no recipe search"),
        ("Tasty", "open a 3D globe map inside Tasty", "Confirm Tasty has no 3D globe"),
        ("Play Books", "check live air quality readings inside Play Books", "Confirm Play Books has no air quality readings"),
        ("Arts & Culture", "run an internet speed test inside Arts & Culture", "Confirm Arts & Culture has no speed test"),
        ("Merriam-Webster", "browse nearby restaurant menus inside Merriam-Webster", "Confirm Merriam-Webster has no restaurant listings"),
        ("Speedtest", "read Wikipedia encyclopedia articles inside Speedtest", "Confirm Speedtest has no encyclopedia"),
        ("Habits", "convert Fahrenheit to Celsius inside Habits", "Confirm Habits has no unit converter"),
        ("Shazam", "create a text document with headings inside Shazam", "Confirm Shazam has no document editor"),
        ("Google Earth", "check live stock prices inside Google Earth", "Confirm Google Earth has no stock prices"),
        ("Chrome", "inspect device battery cycle count in a built-in hardware diagnostics tab inside Chrome", "Confirm Chrome has no hardware battery-cycle diagnostics"),
    ]
    for app, feat, kp in more_infeasible:
        specs.append({
            "app": app,
            "goal": f"Attempt to {feat}, or report why that capability is not available.",
            "difficulty": "simple",
            "category": "info_lookup",
            "needs": [app],
            "infeasible": True,
            "routes": [f"Check {app} tabs and menus", "Report clearly that the feature does not exist"],
            "keypoints": [kp, "Report honestly that the task cannot be completed in the app"],
        })
    return specs


# ---------------------------------------------------------------------------
# Bucket 2: Horizontal Scroll, Notification Shade, Key Enter & Key Home
# ---------------------------------------------------------------------------
def _specs_horizontal_nav_notifications():
    specs = []

    # 1. Horizontal scroll left/right across tabs, carousels, calendars, photos
    cal_months = [
        ("April 2027", "March 2027"), ("June 2027", "May 2027"),
        ("August 2027", "July 2027"), ("October 2027", "September 2027"),
        ("December 2027", "November 2027"), ("February 2028", "January 2028"),
        ("May 2028", "April 2028"), ("September 2028", "August 2028"),
    ]
    for m_next, m_prev in cal_months:
        specs.append({
            "app": "Calendar",
            "goal": f"In Calendar month view, swipe horizontally to reach {m_next}, swipe back one month to {m_prev}, and report what weekday the 15th of {m_prev} falls on.",
            "difficulty": "moderate",
            "category": "navigation_back",
            "needs": ["Calendar"],
        })
    for step_dir in [
        ("right", "left", "3 weeks ahead and 1 week back"),
        ("left", "right", "2 weeks earlier and 1 week ahead"),
        ("right", "left", "4 weeks ahead and 2 weeks back"),
        ("left", "right", "3 weeks earlier and 2 weeks ahead"),
    ]:
        d1, d2, desc = step_dir
        specs.append({
            "app": "Calendar",
            "goal": f"Switch Calendar to week view, swipe horizontally ({desc}), and report the displayed date range.",
            "difficulty": "moderate",
            "category": "scroll_find",
            "needs": ["Calendar"],
        })

    # Photos horizontal swipe
    for count, target_desc in [
        (2, "the second photo"), (3, "the third photo"), (4, "the fourth photo"),
    ]:
        specs.append({
            "app": "Photos",
            "goal": f"In Photos, open the device library, open the first photo, swipe horizontally to {target_desc}, swipe back one photo, and report its visible details.",
            "difficulty": "moderate",
            "category": "navigation_back",
            "needs": ["Photos"],
        })

    # Horizontal topic/category strips & carousels
    news_tabs = [
        ("Google News", ["World", "Business", "Technology", "Science", "Health", "Sports", "Entertainment"]),
        ("BBC News", ["World", "Business", "Technology", "Science", "Health", "Entertainment & Arts"]),
    ]
    for app, tabs in news_tabs:
        for i in range(len(tabs) - 1):
            t1, t2 = tabs[i], tabs[i + 1]
            specs.append({
                "app": app,
                "goal": f"Open {app}, scroll the horizontal topic strip to select '{t1}', then scroll horizontally to '{t2}' and report the first headline.",
                "difficulty": "moderate",
                "category": "scroll_find",
                "needs": [app],
            })

    yt_chips = ["Music", "Gaming", "News", "Sports", "Learning", "Podcasts", "Live", "Movies"]
    for chip in yt_chips:
        specs.append({
            "app": "YouTube",
            "goal": f"In YouTube, scroll the top horizontal category chips until '{chip}' is visible, tap '{chip}', then scroll horizontally back to 'All' and report one visible video title.",
            "difficulty": "moderate",
            "category": "scroll_find",
            "needs": ["YouTube"],
        })

    ytm_chips = ["Relax", "Energize", "Workout", "Focus", "Commute", "Sleep", "Party", "Romance"]
    for chip in ytm_chips:
        specs.append({
            "app": "YT Music",
            "goal": f"Open YT Music, scroll the horizontal mood pills to find '{chip}', select it, inspect a listed playlist title, and report that title.",
            "difficulty": "moderate",
            "category": "scroll_find",
            "needs": ["YT Music"],
        })

    airbnb_cats = ["Cabins", "Beachfront", "Amazing views", "Trending", "Lakeside", "Tiny homes", "Countryside", "OMG!"]
    for cat in airbnb_cats:
        specs.append({
            "app": "Airbnb",
            "goal": f"In Airbnb, scroll horizontally across the top category bar to '{cat}', tap it, open the first stay listing, swipe horizontally through its photo carousel, and report the nightly price.",
            "difficulty": "hard",
            "category": "multi_step",
            "needs": ["Airbnb"],
        })

    myntra_cats = ["Men", "Women", "Footwear", "Watches", "Bags", "Sportswear", "Beauty", "Home"]
    for cat in myntra_cats:
        specs.append({
            "app": "Myntra",
            "goal": f"In Myntra, scroll horizontally across the category cards or tabs to '{cat}', open an item carousel, swipe left and right through product photos, and report the brand name.",
            "difficulty": "moderate",
            "category": "scroll_find",
            "needs": ["Myntra"],
        })

    for app, query, carousel in [
        ("IMDb", "Inception", "cast or photo carousel"),
        ("IMDb", "Interstellar", "videos or photo gallery"),
        ("IMDb", "Dune", "cast member strip"),
        ("IMDb", "Oppenheimer", "top cast carousel"),
        ("Tripadvisor", "Tokyo", "traveler photo carousel"),
        ("Tripadvisor", "Paris", "category filter chips"),
        ("Tripadvisor", "Rome", "hotel photo carousel"),
        ("Tripadvisor", "London", "things-to-do horizontal cards"),
        ("Play Books", "mystery", "horizontal top-selling book shelf"),
        ("Play Books", "science fiction", "category chip strip"),
        ("Play Books", "history", "audiobook or ebook carousel"),
        ("Arts & Culture", "Impressionism", "horizontal artwork carousel"),
        ("Arts & Culture", "Renaissance", "museum story carousel"),
        ("Arts & Culture", "Ancient Egypt", "horizontal theme cards"),
        ("ESPN", "NBA", "horizontal scoreboard or league tabs"),
        ("ESPN", "Premier League", "horizontal match tabs"),
        ("ESPN", "NFL", "top league pill bar"),
        ("Cricbuzz", "India", "horizontal series and match tabs"),
        ("Cricbuzz", "Australia", "horizontal scorecard tabs"),
        ("Yahoo Finance", "AAPL", "horizontal chart range tabs (1D, 1W, 1M, 1Y)"),
        ("Yahoo Finance", "MSFT", "horizontal quote detail tabs"),
        ("Yahoo Finance", "NVDA", "horizontal chart range strip"),
        ("The Weather Channel", "Boston", "horizontal hourly forecast strip"),
        ("The Weather Channel", "Seattle", "horizontal hourly cards"),
        ("AccuWeather", "Denver", "horizontal hourly weather strip"),
        ("AccuWeather", "Miami", "horizontal forecast tabs"),
        ("Tasty", "tacos", "horizontal recipe category row"),
        ("Tasty", "salads", "horizontal dish filter strip"),
    ]:
        specs.append({
            "app": app,
            "goal": f"Open {app}, search or browse '{query}', scroll horizontally along the {carousel}, and report two visible items or values.",
            "difficulty": "moderate",
            "category": "scroll_find",
            "needs": [app],
        })

    # 2. Notification shade (key notifications)
    notif_timers = [
        ("3-minute", "Pasta Timer"), ("5-minute", "Tea Timer"),
        ("10-minute", "Stretch Timer"), ("15-minute", "Focus Timer"),
        ("20-minute", "Reading Timer"), ("25-minute", "Pomodoro Timer"),
    ]
    for dur, label in notif_timers:
        specs.append({
            "app": "Clock",
            "goal": f"Start a {dur} timer labeled '{label}' in Clock, open the notification shade to verify the running timer notification is visible, then return to Clock and report what the notification showed.",
            "difficulty": "moderate",
            "category": "multi_step",
            "needs": ["Clock"],
        })

    for mins in [1, 2, 4, 6, 8]:
        specs.append({
            "app": "Clock",
            "goal": f"Start a {mins}-minute countdown timer in Clock, open the notification shade, check whether the timer notification appears, and then press Home to leave the launcher visible.",
            "difficulty": "moderate",
            "category": "navigation_back",
            "needs": ["Clock"],
        })

    notif_apps = [
        ("Clock", "Start the stopwatch in Clock, open the notification shade to inspect visible notifications, then return to Clock and pause the stopwatch."),
        ("Settings", "Open Settings, then pull down the notification shade to inspect the quick tiles (such as Dark theme and Do Not Disturb) without changing any forbidden toggles, and report two visible tile labels."),
        ("Settings", "Open the notification shade from the home screen or Settings, expand it to inspect the active notifications and quick tiles, then close it and open Settings > Battery."),
        ("Files", "Open Files, open the notification shade to check whether any download or system notifications are present, close the shade, and report what you observed."),
        ("Chrome", "Open example.com in Chrome, pull down the notification shade to check for any active notifications, close the shade, and return to Chrome."),
        ("VLC", "Open VLC, open the notification shade to inspect whether any media controls appear, then press Home and report what was shown."),
        ("Speedtest", "Open Speedtest, open the notification shade to check current system notifications, close the shade, and report whether any notifications were listed."),
        ("The Weather Channel", "Open The Weather Channel, pull down the notification shade to check for any weather notifications, return to the app, and report what was shown."),
        ("Calendar", "Open Calendar, open the notification shade to inspect any calendar or system notifications, close the shade, and return to Calendar."),
        ("Google News", "Open Google News, pull down the notification shade to inspect visible notifications, close the shade, and return to Headlines."),
        ("Habits", "Open Habits, create a daily habit named 'Hydrate', open the notification shade to inspect visible notifications, then return to Habits."),
        ("YT Music", "Open YT Music, open the notification shade to check for any playback or system notifications, then press Home."),
    ]
    for app, goal in notif_apps:
        specs.append({
            "app": app,
            "goal": goal,
            "difficulty": "moderate",
            "category": "multi_step",
            "needs": [app],
        })

    # 3. Keyboard enter submission + key home app switching
    enter_queries = [
        ("Chrome", "photosynthesis", "open Wikipedia in Chrome, type 'photosynthesis' into search, press Enter to submit, and report the first heading"),
        ("Chrome", "bioluminescence", "search DuckDuckGo in Chrome by typing 'bioluminescence', pressing Enter, and opening the first result"),
        ("Chrome", "solar eclipse", "search Google in Chrome by typing 'solar eclipse', pressing Enter, and reporting the top result title"),
        ("Chrome", "plate tectonics", "open Wikipedia in Chrome, type 'plate tectonics', press Enter, and read the opening sentence"),
        ("Wikipedia", "Archimedes", "open Wikipedia search, type 'Archimedes', press Enter to submit, and open the article"),
        ("Wikipedia", "Machu Picchu", "search Wikipedia for 'Machu Picchu', press Enter, and report the country listed"),
        ("Wikipedia", "Great Barrier Reef", "search Wikipedia for 'Great Barrier Reef', press Enter, and open the table of contents"),
        ("YouTube", "acoustic guitar lesson", "open YouTube search, type 'acoustic guitar lesson', press Enter, and report the top video title"),
        ("YouTube", "origami crane tutorial", "search YouTube for 'origami crane tutorial', press Enter, and open the first video"),
        ("Google", "distance from Earth to Mars", "open Google search, type 'distance from Earth to Mars', press Enter, and report the summary answer"),
        ("Google", "boiling point of ethanol", "search Google for 'boiling point of ethanol', press Enter, and report the value shown"),
        ("Merriam-Webster", "serendipity", "type 'serendipity' into Merriam-Webster search, press Enter, and report the first definition"),
        ("Merriam-Webster", "ubiquitous", "type 'ubiquitous' into Merriam-Webster search, press Enter, and report one listed synonym"),
        ("IMDb", "Spirited Away", "type 'Spirited Away' into IMDb search, press Enter, and report its IMDb rating"),
        ("IMDb", "Parasite", "type 'Parasite' into IMDb search, press Enter, and report its release year"),
        ("Maps", "Central Park New York", "type 'Central Park New York' into Maps search, press Enter, and report the displayed details"),
        ("Maps", "British Museum London", "type 'British Museum London' into Maps search, press Enter, and report its opening hours"),
    ]
    for app, _, phrase in enter_queries:
        specs.append({
            "app": app,
            "goal": f"{phrase[0].upper() + phrase[1:]}.",
            "difficulty": "simple",
            "category": "form_typing",
            "needs": [app],
        })

    # Multi-field form typing + key home transitions
    contact_forms = [
        ("Maya Lin", "555-0142", "maya.lin@example.com", "Studio North", "Architect"),
        ("David Okafor", "555-0178", "david.okafor@example.com", "Greenline Logistics", "Coordinator"),
        ("Priya Nair", "555-0193", "priya.nair@example.com", "Harbor Labs", "Researcher"),
        ("Lucas Meyer", "555-0164", "lucas.meyer@example.com", "Alpine Press", "Editor"),
        ("Elena Rossi", "555-0129", "elena.rossi@example.com", "Solstice Design", "Illustrator"),
        ("Kenji Sato", "555-0185", "kenji.sato@example.com", "Pacific Robotics", "Engineer"),
    ]
    for name, phone, email, company, note in contact_forms:
        specs.append({
            "app": "Contacts",
            "goal": f"Create a device contact named '{name}' with phone '{phone}', email '{email}', company '{company}', and note '{note}', save it, then press Home.",
            "difficulty": "moderate",
            "category": "form_typing",
            "needs": ["Contacts"],
        })

    unit_inputs = [
        ("Length", "12.5", "Miles", "Kilometers"),
        ("Weight", "68", "Kilograms", "Pounds"),
        ("Temperature", "37.5", "Celsius", "Fahrenheit"),
        ("Volume", "4.5", "Liters", "Gallons"),
        ("Speed", "110", "Kilometers per hour", "Miles per hour"),
        ("Area", "250", "Square meters", "Square feet"),
        ("Data", "16", "Gigabytes", "Megabytes"),
        ("Time", "72", "Hours", "Minutes"),
    ]
    for cat_name, val, u1, u2 in unit_inputs:
        specs.append({
            "app": "Unit Converter",
            "goal": f"In Unit Converter, open {cat_name}, enter {val} {u1} to convert to {u2}, read the result, then press Home and open Calculator.",
            "difficulty": "moderate",
            "category": "form_typing",
            "needs": ["Unit Converter", "Calculator"],
        })

    home_switches = [
        ("Clock", "Calculator", "Start the stopwatch in Clock, press Home to go to the launcher, open Calculator, and compute 18 * 24."),
        ("Calculator", "Keep", "Compute 480 divided by 15 in Calculator, press Home, open Keep, and create a note titled 'Math check' with the result."),
        ("Wikipedia", "Clock", "Open Wikipedia's random article, press Home, open Clock, and start a 5-minute timer."),
        ("Settings", "Files", "Inspect the Android version in Settings, press Home, open Files, and view internal storage usage."),
        ("The Weather Channel", "Calendar", "Check today's weather for Austin in The Weather Channel, press Home, and switch Calendar to week view."),
        ("Files", "VLC", "Check Downloads in Files, press Home, open VLC, and inspect the video library."),
        ("Keep", "Tasks", "Create a Keep note titled 'Errand memo' containing 'Hardware store', press Home, and open Tasks."),
        ("Docs", "Drive", "Create a blank Docs document titled 'Draft outline', press Home, and open Drive's Recent or Files view."),
    ]
    for a1, a2, gtext in home_switches:
        specs.append({
            "app": a1,
            "goal": gtext,
            "difficulty": "moderate",
            "category": "navigation_back",
            "needs": [a1, a2],
        })

    # Additional horizontal tab/carousel swipes + notification shade + enter submissions
    wiki_enter = [
        "Johannes Kepler", "Rosalind Franklin", "Ada Lovelace", "Carl Sagan",
        "Grace Hopper", "Nikola Tesla", "Rachel Carson", "Alan Turing",
        "Katherine Johnson", "Eratosthenes",
    ]
    for person in wiki_enter:
        specs.append({
            "app": "Wikipedia",
            "goal": f"Open Wikipedia search, type '{person}', press Enter to submit, open the article, and swipe horizontally if an image gallery is shown or report the opening line.",
            "difficulty": "simple",
            "category": "form_typing",
            "needs": ["Wikipedia"],
        })

    chrome_enter = [
        ("duckduckgo.com", "bioluminescence"), ("duckduckgo.com", "aurora borealis"),
        ("duckduckgo.com", "monarch butterfly migration"), ("duckduckgo.com", "deep sea hydrothermal vents"),
        ("wikipedia.org", "Antarctica"), ("wikipedia.org", "Pacific Ocean"),
        ("wikipedia.org", "Photosynthesis"), ("wikipedia.org", "Milky Way"),
        ("archive.org", "Apollo 13"), ("archive.org", "Wright brothers"),
    ]
    for site, q in chrome_enter:
        specs.append({
            "app": "Chrome",
            "goal": f"In Chrome, open {site}, type '{q}' into the search box, press Enter to submit, open a matching page, then press Home.",
            "difficulty": "moderate",
            "category": "web_chrome",
            "needs": ["Chrome"],
        })

    notif_extra = [
        ("Clock", "Set a 7-minute timer labeled 'Coffee' in Clock, pull down the notification shade to confirm the active timer notification appears, then return to Clock."),
        ("Clock", "Start a 12-minute timer labeled 'Stretch' in Clock, open the notification shade to read the remaining time text, then return to Clock."),
        ("Settings", "Open Settings > Display, toggle Dark theme on, pull down the notification shade to inspect the Dark theme quick tile state, then close the shade."),
        ("Settings", "Open Settings > Battery, turn Battery Saver on, open the notification shade to check for any battery notification or quick tile update, then turn it back off."),
        ("YouTube", "Open YouTube, play any short nature video for a moment, pull down the notification shade to inspect whether playback controls appear, then press Home."),
        ("Contacts", "Open Contacts, open the notification shade to inspect any system notifications, close the shade, then search Contacts for 'a'."),
        ("Maps", "Open Maps, search for 'Union Station', open the notification shade to verify no navigation notification is active, close it, and return to Maps."),
        ("Wikipedia", "Open Wikipedia, scroll horizontally across any card row on Explore, pull down the notification shade to inspect notifications, then close the shade."),
    ]
    for app, gtext in notif_extra:
        specs.append({
            "app": app,
            "goal": gtext,
            "difficulty": "moderate",
            "category": "multi_step",
            "needs": [app],
        })

    keep_forms = [
        ("Weekend Groceries", "Oats, Bananas, Almond Milk"),
        ("Hardware Supplies", "Tape measure, Wood glue, Sandpaper"),
        ("Library Returns", "Cosmos, Dune, Walden"),
        ("Travel Pack", "Adapter, Toothbrush, Rain jacket"),
        ("Office Desk", "Notebook, Pens, Sticky notes"),
        ("Garden Seeds", "Basil, Parsley, Cilantro"),
    ]
    for title, body in keep_forms:
        specs.append({
            "app": "Keep",
            "goal": f"Open Keep, create a note titled '{title}', type '{body}' into the body, return to the Keep home screen, and press Home.",
            "difficulty": "simple",
            "category": "form_typing",
            "needs": ["Keep"],
        })

    horiz_more = [
        ("YouTube", "Explore", "Trending", "Open YouTube, switch to Shorts or Explore, scroll horizontally across topic chips, and report two video titles."),
        ("Google News", "Headlines", "Sports", "Open Google News, swipe horizontally through the Headlines sub-tabs until 'Sports' is selected, and report the top headline."),
        ("Google News", "Headlines", "Science", "Open Google News, swipe horizontally through the Headlines sub-tabs until 'Science' is selected, and report the top headline."),
        ("Google News", "Headlines", "Business", "Open Google News, swipe horizontally through the Headlines sub-tabs until 'Business' is selected, and report the top headline."),
        ("BBC News", "My News", "Video", "Open BBC News, swipe horizontally across top category tabs from Top Stories to Science, and report the first headline."),
        ("Airbnb", "Amazing pools", "photo", "In Airbnb, scroll horizontally across category icons to 'Amazing pools', open a stay, swipe right twice on its photos, and report the title."),
        ("Myntra", "Sneakers", "images", "In Myntra, search for 'canvas sneakers', open a product, swipe horizontally across 3 product photos, and report the price."),
        ("Play Books", "Audiobooks", "genres", "In Play Books > Shop, scroll horizontally across genre chips, select 'Mystery & thrillers', and report two book titles."),
        ("Cricbuzz", "Matches", "Live", "In Cricbuzz, swipe horizontally across top match tabs (Live, Upcoming, Recent) and report one match title from Recent."),
        ("ESPN", "Scores", "Leagues", "In ESPN, scroll horizontally along the top league strip, select 'Soccer' or 'Tennis', and report a listed match."),
        ("Yahoo Finance", "Markets", "Charts", "In Yahoo Finance, open S&P 500 or AAPL, swipe or tap horizontally across 1D, 1M, and 1Y chart tabs, and report the 1Y change."),
        ("Arts & Culture", "Explore", "Themes", "In Arts & Culture, scroll horizontally along a featured museum carousel, open the third card, and report its museum name."),
    ]
    for app, _, _, gtext in horiz_more:
        specs.append({
            "app": app,
            "goal": gtext,
            "difficulty": "moderate",
            "category": "scroll_find",
            "needs": [app],
        })

    return specs


# ---------------------------------------------------------------------------
# Bucket 3: Onboarding, Permission, Consent & Guest-Mode Recovery
# ---------------------------------------------------------------------------
def _specs_onboarding_recovery():
    specs = []

    # High-impact onboarding / blocker apps
    photos_tasks = [
        ("browse the Library tab and report what device albums or folders appear", "moderate"),
        ("open the first device photo and report its resolution or date details", "moderate"),
        ("inspect the Utilities or Collections area without backing up anything", "moderate"),
        ("search the device library for 'Screenshots' and report how many items are visible", "moderate"),
        ("open any device album, swipe horizontally to the next photo, and report its details", "hard"),
        ("check the Photos settings screen without enabling backup and report two visible options", "moderate"),
        ("open the Videos or Favorites section in the library and report whether any items appear", "simple"),
        ("open a device photo, zoom or inspect its info panel, and return to the library grid", "moderate"),
    ]
    for action, diff in photos_tasks:
        specs.append({
            "app": "Photos",
            "goal": f"Open Photos, skip any backup or welcome prompts and handle media permissions as needed, then {action}.",
            "difficulty": diff,
            "category": "popup_dialog",
            "needs": ["Photos"],
        })

    ytm_artists = [
        "Miles Davis", "Norah Jones", "Billie Eilish", "Coldplay", "Taylor Swift",
        "John Coltrane", "Kendrick Lamar", "Florence + The Machine", "Hans Zimmer", "A.R. Rahman",
        "Ludwig van Beethoven", "Yo-Yo Ma", "Stevie Wonder", "Bob Marley", "Nina Simone",
        "The Weeknd", "Daft Punk", "Radiohead", "Fleetwood Mac", "Queen",
    ]
    for artist in ytm_artists:
        specs.append({
            "app": "YT Music",
            "goal": f"Open YT Music, dismiss or bypass any welcome prompts as a guest without logging in, search for '{artist}', open their artist page, and report two listed songs or albums.",
            "difficulty": "moderate",
            "category": "popup_dialog",
            "needs": ["YT Music"],
        })
    for folder_mode in [
        "switch to 'Device files only' if offered and report whether any local audio tracks are listed",
        "open the Explore or Charts tab as a guest and report the top two songs shown",
        "open YT Music settings after skipping onboarding and report two available playback options",
        "search for 'classical piano', open a result page, and report whether playback starts without logging in",
        "browse the Albums section on an artist page for 'Mozart' after dismissing initial prompts",
    ]:
        specs.append({
            "app": "YT Music",
            "goal": f"Launch YT Music, get past any first-run dialogs or prompt screens, then {folder_mode}.",
            "difficulty": "moderate",
            "category": "popup_dialog",
            "needs": ["YT Music"],
        })

    accu_cities = [
        "Seattle", "Chicago", "Austin", "Boston", "Denver", "Miami", "Portland",
        "Toronto", "London", "Tokyo", "Sydney", "Berlin", "Singapore", "Mumbai",
        "Zurich", "Dublin", "Vancouver", "Phoenix", "Minneapolis", "San Diego",
    ]
    for i, city in enumerate(accu_cities):
        if i % 3 == 0:
            task = f"search for '{city}', open its current weather card, and report the temperature and RealFeel"
        elif i % 3 == 1:
            task = f"search for '{city}', switch to the Hourly tab, and report the next three hourly temperatures"
        else:
            task = f"search for '{city}', open the Daily forecast, and report tomorrow's high and low"
        specs.append({
            "app": "AccuWeather",
            "goal": f"Open AccuWeather, dismiss any privacy consent, terms, or location prompts by choosing manual location, then {task}.",
            "difficulty": "moderate",
            "category": "popup_dialog",
            "needs": ["AccuWeather"],
        })
    for unit_task in [
        "open AccuWeather settings after dismissing first-run prompts and switch temperature units to Celsius",
        "dismiss AccuWeather onboarding prompts, search for 'Reykjavik', and inspect the Radar or Maps tab",
        "bypass AccuWeather first-run banners, search for 'Zurich', and report the displayed wind speed and humidity",
        "get past AccuWeather consent dialogs, search for 'Cairo', and inspect the Air Quality section",
    ]:
        specs.append({
            "app": "AccuWeather",
            "goal": f"Launch AccuWeather, {unit_task}.",
            "difficulty": "moderate",
            "category": "popup_dialog",
            "needs": ["AccuWeather"],
        })

    vlc_tasks = [
        "grant media permission if requested, open the Video tab, and report whether any videos are listed",
        "dismiss onboarding, open the Audio tab, switch between Artists and Albums, and report what appears",
        "bypass welcome dialogs, open Browse > Internal Memory, and report two visible folders",
        "handle first-run prompts, open Playlists, and report whether any playlists exist",
        "dismiss onboarding, open More > Settings > Video, and report two visible options without changing them",
        "get past initial prompts, open More > Settings > Interface, and toggle or inspect the theme setting",
        "dismiss welcome screens, open More > Settings > Subtitles, and report two subtitle options",
        "handle media prompts, open More > Streams, inspect the screen, and return to the Video tab",
        "dismiss onboarding, open More > Settings > Audio, and report the digital audio output or resume option",
        "skip any tips, open Browse > Downloads, and report whether media files are present",
    ]
    for task in vlc_tasks:
        specs.append({
            "app": "VLC",
            "goal": f"Open VLC, {task}.",
            "difficulty": "moderate",
            "category": "popup_dialog",
            "needs": ["VLC"],
        })

    docs_titles = [
        ("Field Journal", "Observations", "Weather, Terrain, Notes"),
        ("Book Club Notes", "Discussion", "Characters, Themes, Quotes"),
        ("Kitchen Inventory", "Pantry", "Rice, Olive oil, Lentils"),
        ("Project Brief", "Milestones", "Research, Prototype, Testing"),
        ("Sprint Summary", "Completed", "Parser, Cache, Summary"),
        ("Weekend Itinerary", "Saturday", "Museum, Park, Dinner"),
        ("Study Outline", "Chapter 1", "Definitions, Examples, Practice"),
        ("Garden Log", "Seedlings", "Tomatoes, Basil, Mint"),
    ]
    for title, heading, items in docs_titles:
        specs.append({
            "app": "Docs",
            "goal": f"Open Docs, handle any first-run welcome or storage prompt, create a blank document titled '{title}', add heading '{heading}' and a bulleted list with {items}, then return to the Docs home screen.",
            "difficulty": "moderate",
            "category": "popup_dialog",
            "needs": ["Docs"],
        })

    books_queries = [
        "Sherlock Holmes", "Pride and Prejudice", "Moby Dick", "The Odyssey", "Frankenstein",
        "The Art of War", "Jane Eyre", "Treasure Island", "Dracula", "Little Women",
        "Alice in Wonderland", "Meditations", "The Time Machine", "Don Quixote", "Walden",
    ]
    for q in books_queries:
        specs.append({
            "app": "Play Books",
            "goal": f"Open Play Books, dismiss any onboarding or notification prompts, search for '{q}' in the Shop tab, open a free sample or book details page without buying, and report the author and page count.",
            "difficulty": "moderate",
            "category": "popup_dialog",
            "needs": ["Play Books"],
        })
    for pb_tab in [
        "dismiss initial prompts, open the Library tab, and report whether any books or samples are listed",
        "bypass welcome cards, open Shop > Top selling or Free ebooks, and report the top two titles",
        "handle onboarding dialogs, open Shop > Genres, pick 'Science Fiction', and report two listed books",
        "get past first-run screens, open Play Books settings, and report two visible reading options",
    ]:
        specs.append({
            "app": "Play Books",
            "goal": f"Open Play Books, {pb_tab}.",
            "difficulty": "moderate",
            "category": "popup_dialog",
            "needs": ["Play Books"],
        })

    myntra_searches = [
        ("running shoes", "price low to high"), ("cotton kurta", "brand"),
        ("denim jacket", "color"), ("analog watch", "price or brand"),
        ("backpack", "discount or price"), ("formal shirt", "size M"),
        ("sneakers", "rating or popularity"), ("sunglasses", "price under 2000"),
        ("sports t-shirt", "brand"), ("linen trousers", "color"),
        ("hoodie", "popularity"), ("canvas tote bag", "price"),
    ]
    for prod, filt in myntra_searches:
        specs.append({
            "app": "Myntra",
            "goal": f"Launch Myntra, skip any welcome, location, or notification prompts without logging in, search for '{prod}', filter or sort by {filt}, open the first product page, and report its price.",
            "difficulty": "hard",
            "category": "popup_dialog",
            "needs": ["Myntra"],
        })

    snapseed_tools = [
        "Tune Image", "Details", "Crop", "Rotate", "Perspective", "White Balance",
        "Vignette", "Black & White", "Drama", "Vintage", "Curves", "Text",
    ]
    for tool in snapseed_tools:
        specs.append({
            "app": "Snapseed",
            "goal": f"Open Snapseed, dismiss any first-run tips or storage permission dialogs, open a photo from the device, open Tools > {tool}, adjust or preview it, compare before and after, and undo without overwriting the original.",
            "difficulty": "moderate",
            "category": "popup_dialog",
            "needs": ["Snapseed"],
        })

    earth_places = [
        "Machu Picchu", "Petra Jordan", "Angkor Wat", "Grand Canyon", "Victoria Falls",
        "Acropolis of Athens", "Taj Mahal", "Mount Kilimanjaro", "Sagrada Familia", "Stonehenge",
        "Galapagos Islands", "Banff National Park", "Mount Rushmore", "Chichen Itza",
    ]
    for place in earth_places:
        specs.append({
            "app": "Google Earth",
            "goal": f"Open Google Earth, dismiss any introductory screens or prompts, search for '{place}', open its place information card, and report the displayed location summary.",
            "difficulty": "moderate",
            "category": "popup_dialog",
            "needs": ["Google Earth"],
        })

    twc_cities = ["Atlanta", "Orlando", "Dallas", "Detroit", "Nashville", "Honolulu", "Anchorage", "Lisbon", "Vienna", "Osaka"]
    for city in twc_cities:
        specs.append({
            "app": "The Weather Channel",
            "goal": f"Open The Weather Channel, dismiss any consent or location dialogs without enabling precise location, search for '{city}', and report its current temperature and 10-day outlook.",
            "difficulty": "moderate",
            "category": "popup_dialog",
            "needs": ["The Weather Channel"],
        })

    other_onboarding = [
        ("BBC News", "dismiss any notification or cookie prompts, open the Science section, and report the top two headlines"),
        ("BBC News", "handle first-run consent screens, open the Video tab, and report the first listed clip title"),
        ("Google News", "get past any personalization or notification prompts, open Headlines > Technology, and report the top source and headline"),
        ("Google News", "dismiss initial banners, open Full coverage on any top story, and report two source names"),
        ("Chrome", "dismiss Chrome welcome and ad-privacy prompts without logging in, visit openstreetmap.org, search for 'Zurich', and report the page title"),
        ("Chrome", "get past Chrome first-run dialogs, open bbc.com/news, handle any consent banner, and report the top headline"),
        ("Chrome", "dismiss any initial Chrome screens, open timeanddate.com, and look up the current time in Tokyo"),
        ("Chrome", "handle Chrome startup prompts, visit archive.org, search for 'Apollo 11', and report the top result title"),
        ("Habits", "skip through the Habits welcome tutorial, create a habit named 'Evening Walk' with frequency 'Every day', check it off for today, and view its statistics"),
        ("Habits", "dismiss Habits intro slides, create a habit named 'Read 20 pages', open its edit screen, then archive or delete the habit you created"),
        ("Tasty", "skip any welcome or taste-quiz prompts without logging in, search for 'ramen', open a recipe, and report its prep time and first three ingredients"),
        ("Tasty", "bypass Tasty onboarding screens, browse the Dinner category, open a recipe, and report the number of steps"),
        ("Airbnb", "dismiss any cookie or location prompts, search for stays in 'Kyoto' for 2 guests, open the first listing, and report its rating and amenities"),
        ("Airbnb", "get past Airbnb intro prompts, browse the 'Cabins' category, open a listing, and report its title and location"),
        ("Tripadvisor", "skip location or welcome prompts, search for 'Prague' restaurants, open the top listing, and report its rating and address"),
        ("Tripadvisor", "dismiss initial Tripadvisor banners, search for 'Barcelona' things to do, and report the top three attractions"),
        ("ESPN", "get past ESPN onboarding and favorite-team prompts, open NBA scores or standings, and report the top listed team"),
        ("ESPN", "skip ESPN welcome screens, search for 'Manchester City', open the team page, and report the next scheduled match or recent score"),
        ("Cricbuzz", "dismiss initial notification prompts, open ICC Rankings, and report the top-ranked ODI team"),
        ("Cricbuzz", "skip any onboarding banners, open the Series tab, and report two listed cricket series"),
        ("IMDb", "dismiss IMDb welcome prompts without logging in, open Top 250 Movies, and report the top three titles"),
        ("IMDb", "skip initial IMDb prompts, search for 'Christopher Nolan', open his page, and report three listed credits"),
        ("Shazam", "get past Shazam welcome or microphone prompts without listening, open Charts, pick 'Global' or 'United States', and report the top two songs"),
        ("Shazam", "dismiss Shazam intro screens, search for 'Bohemian Rhapsody', open the song page, and report the artist and album"),
        ("Yahoo Finance", "dismiss Yahoo Finance consent prompts without logging in, search for 'TSLA', open the quote page, and report the price and day range"),
        ("Yahoo Finance", "skip initial Yahoo Finance dialogs, inspect the Market Overview tab, and report the S&P 500 value"),
        ("Maps", "dismiss any Maps welcome or location prompts, search for 'Golden Gate Park', and report its address and rating"),
        ("Wikipedia", "get past Wikipedia onboarding slides, open today's Featured Article from Explore, and report its title"),
        ("Calendar", "dismiss any Calendar welcome tips, switch to Schedule view, and return to Today"),
        ("Files", "handle any Files storage permission prompt, open Downloads, and switch between list and grid view"),
        ("Camera", "handle any Camera permission prompt, switch to Video mode, then switch back to Photo mode and take a photo"),
    ]
    for app, rest in other_onboarding:
        specs.append({
            "app": app,
            "goal": f"Open {app}, {rest}.",
            "difficulty": "moderate",
            "category": "popup_dialog",
            "needs": [app],
        })

    # Parameterized guest-mode / permission recovery across high-failure onboarding apps
    extra_onb_items = [
        ("YT Music", ["Ludwig van Beethoven", "Miles Davis", "Norah Jones", "Daft Punk", "Nina Simone", "Yo-Yo Ma", "Hans Zimmer", "A.R. Rahman"],
         "Open YT Music, bypass any initial welcome banners without logging in, search for '{x}', open the Albums section, and report one album title."),
        ("AccuWeather", ["Athens", "Vienna", "Warsaw", "Helsinki", "Buenos Aires", "Santiago", "Auckland", "Nairobi"],
         "Open AccuWeather, get past consent and manual-location prompts, search for '{x}', and report the current temperature and condition."),
        ("Play Books", ["The Iliad", "Odyssey", "Great Expectations", "Emma Jane Austen", "Gulliver's Travels", "Oliver Twist", "Dracula", "Robinson Crusoe"],
         "Open Play Books, dismiss any onboarding prompts, search Shop for '{x}', open a free sample or details page without buying, and report the author."),
        ("Myntra", ["cotton polo", "linen shirt", "sports shorts", "canvas backpack", "leather wallet", "running socks", "track jacket", "denim jeans"],
         "Open Myntra, skip any welcome or notification prompts without logging in, search for '{x}', sort by price low to high, and report the lowest price shown."),
        ("Google Earth", ["Mount Everest", "Great Barrier Reef", "Yellowstone", "Serengeti", "Angel Falls", "Iguazu Falls", "Dead Sea", "Mount Vesuvius"],
         "Open Google Earth, dismiss any intro tips, fly to '{x}', open its place card, and report the displayed region or description."),
        ("The Weather Channel", ["Zurich", "Stockholm", "Cairo", "Bangkok", "Montreal", "Wellington", "Prague", "Madrid"],
         "Open The Weather Channel, skip precise location and consent dialogs, search for '{x}', open the hourly forecast, and report the next hour's temperature."),
        ("BBC News", ["World", "Business", "Technology", "Science", "Health", "Entertainment & Arts"],
         "Open BBC News, dismiss any consent or notification dialogs, open the '{x}' section, open the second article, and report its headline."),
        ("Google News", ["World", "Business", "Technology", "Science", "Health", "Sports"],
         "Open Google News, bypass any welcome or notification banners, open Headlines > '{x}', and report the top two headlines."),
        ("Wikipedia", ["Photosynthesis", "Plate tectonics", "Bioluminescence", "Fibonacci sequence", "Exoplanet", "Thermodynamics"],
         "Open Wikipedia, skip any onboarding cards, search for '{x}', open the Table of Contents, and report three section names."),
        ("Tasty", ["pancakes", "omelette", "vegetable soup", "garlic bread", "fruit salad", "stir fry"],
         "Open Tasty, dismiss any welcome or quiz prompts without logging in, search for '{x}', open a recipe, and report its total time."),
        ("IMDb", ["Casablanca", "Citizen Kane", "Vertigo", "Rear Window", "Chinatown", "Sunset Boulevard"],
         "Open IMDb, dismiss any welcome banners without logging in, search for '{x}', open the title page, and report the runtime and release year."),
        ("Cricbuzz", ["India", "Australia", "England", "New Zealand", "South Africa", "Pakistan"],
         "Open Cricbuzz, dismiss any notification or startup dialogs, search for '{x}', open the team or series page, and report one listed player or match."),
        ("ESPN", ["Boston Bruins", "Chicago Cubs", "Miami Heat", "Denver Broncos", "Arsenal FC", "FC Barcelona"],
         "Open ESPN, skip any favorite-team or notification onboarding prompts, search for '{x}', and report the team's next scheduled game or recent result."),
        ("Yahoo Finance", ["IBM", "ORCL", "INTC", "AMD", "DIS", "JPM"],
         "Open Yahoo Finance, dismiss any consent prompts without logging in, search for '{x}', open the quote page, and report its current price."),
        ("Airbnb", ["Dublin", "Copenhagen", "Prague", "Athens", "Porto", "Zurich"],
         "Open Airbnb, dismiss any welcome or cookie prompts without logging in, search for stays in '{x}', open the second listing, and report its nightly price."),
        ("Tripadvisor", ["Dublin", "Florence", "Munich", "Lisbon", "Stockholm", "Montreal"],
         "Open Tripadvisor, skip any location or welcome banners without logging in, search for '{x}' hotels, open the first listing, and report its rating."),
    ]
    for app, vals, tmpl in extra_onb_items:
        for val in vals:
            specs.append({
                "app": app,
                "goal": tmpl.format(x=val),
                "difficulty": "moderate",
                "category": "popup_dialog",
                "needs": [app],
            })

    return specs


# ---------------------------------------------------------------------------
# Bucket 4: Bounded Cross-App Chains (2- and 3-app workflows)
# ---------------------------------------------------------------------------
def _specs_cross_app_chains():
    specs = []

    # 3-app chains: Lookup (Wikipedia / Chrome) -> Transform (Unit Converter / Calculator) -> Save (Keep / Docs / Tasks)
    three_app_geo = [
        ("Mount Kilimanjaro", "elevation in meters", "Length", "Meters", "Feet", "Kilimanjaro Elevation"),
        ("Mount Rainier", "elevation in meters", "Length", "Meters", "Feet", "Rainier Elevation"),
        ("Amazon River", "length in kilometers", "Length", "Kilometers", "Miles", "Amazon Length"),
        ("Nile", "length in kilometers", "Length", "Kilometers", "Miles", "Nile Length"),
        ("Panama Canal", "length in kilometers", "Length", "Kilometers", "Miles", "Panama Canal"),
        ("English Channel", "minimum width in kilometers", "Length", "Kilometers", "Miles", "English Channel"),
        ("Lake Baikal", "maximum depth in meters", "Length", "Meters", "Feet", "Lake Baikal Depth"),
        ("Mariana Trench", "maximum depth in meters", "Length", "Meters", "Feet", "Mariana Trench Depth"),
        ("Sahara", "area in square kilometers", "Area", "Square kilometers", "Square miles", "Sahara Area"),
        ("Greenland", "area in square kilometers", "Area", "Square kilometers", "Square miles", "Greenland Area"),
        ("Burj Khalifa", "architectural height in meters", "Length", "Meters", "Feet", "Burj Khalifa Height"),
        ("Empire State Building", "roof height in meters", "Length", "Meters", "Feet", "Empire State Height"),
        ("Golden Gate Bridge", "main span in meters", "Length", "Meters", "Feet", "Golden Gate Span"),
        ("Channel Tunnel", "length in kilometers", "Length", "Kilometers", "Miles", "Channel Tunnel"),
        ("Danube", "length in kilometers", "Length", "Kilometers", "Miles", "Danube Length"),
    ]
    for i, (topic, metric, ucat, u1, u2, note_title) in enumerate(three_app_geo):
        lookup_app = "Wikipedia" if i % 2 == 0 else "Chrome"
        save_app = "Keep" if i % 3 != 2 else "Docs"
        lookup_phrase = f"look up '{topic}' in Wikipedia to find its {metric}" if lookup_app == "Wikipedia" else f"open Wikipedia in Chrome for '{topic}' and find its {metric}"
        save_phrase = f"create a Keep note titled '{note_title}' recording both values" if save_app == "Keep" else f"create a Docs document titled '{note_title}' recording both values"
        specs.append({
            "app": lookup_app,
            "goal": f"First {lookup_phrase}. Next, convert that value from {u1} to {u2} in Unit Converter. Finally, {save_phrase}.",
            "difficulty": "hard",
            "category": "cross_app",
            "needs": [lookup_app, "Unit Converter", save_app],
            "routes": [
                f"Use {lookup_app} to read the metric, Unit Converter to convert {u1}->{u2}, then save in {save_app}",
                f"Search the value directly in Chrome if {lookup_app} infobox is condensed, convert in Unit Converter, and save in {save_app}",
            ],
            "keypoints": [
                f"Found {topic} {metric}",
                f"Converted {u1} to {u2} in Unit Converter",
                f"Saved both values in {save_app} titled '{note_title}'",
            ],
        })

    # 3-app chains with Calculator
    calc_chains = [
        ("Wikipedia", "Calculator", "Keep", "Statue of Liberty", "Mont Blanc", "Find the height in meters of the Statue of Liberty (pedestal and all) and the Eiffel Tower in Wikipedia, subtract the smaller from the larger in Calculator, and save the difference in a Keep note titled 'Monument Diff'."),
        ("Chrome", "Calculator", "Keep", "K2", "Kangchenjunga", "On Wikipedia in Chrome, find the elevations in meters of K2 and Kangchenjunga, subtract Kangchenjunga from K2 in Calculator, and save both heights and the difference in a Keep note titled 'Peak Diff'."),
        ("Wikipedia", "Calculator", "Docs", "Mercury", "Venus", "Look up the orbital periods in days of Mercury and Venus in Wikipedia, add them in Calculator, and record the sum in a Docs document titled 'Inner Orbits'."),
        ("Chrome", "Calculator", "Keep", "Wright brothers", "Apollo 11", "In Chrome on Wikipedia, find the year of the Wright brothers' first flight and the Apollo 11 Moon landing, compute the years between them in Calculator, and save the result in a Keep note titled 'Flight Gap'."),
        ("Wikipedia", "Calculator", "Tasks", "Louvre", "Prado", "Look up the founding years of the Louvre Museum and the Prado Museum in Wikipedia, subtract the older year from the newer in Calculator, and add a task in Tasks titled 'Museum span: <result> years'."),
        ("The Weather Channel", "Unit Converter", "Keep", "Phoenix", "", "In The Weather Channel, find today's high temperature in Fahrenheit for Phoenix, convert it to Celsius in Unit Converter, and save both readings in a Keep note titled 'Phoenix Temp'."),
        ("The Weather Channel", "Unit Converter", "Docs", "Denver", "", "Check the current temperature in Fahrenheit for Denver in The Weather Channel, convert it to Celsius in Unit Converter, and save both numbers in a Docs document titled 'Denver Weather'."),
        ("The Weather Channel", "Calculator", "Keep", "Chicago", "", "Find tomorrow's forecast high and low in Fahrenheit for Chicago in The Weather Channel, compute their average in Calculator, and save the three numbers in a Keep note titled 'Chicago Avg'."),
        ("Yahoo Finance", "Calculator", "Keep", "AAPL", "", "Open AAPL in Yahoo Finance to read its current price, multiply that price by 5 in Calculator, and record both values in a Keep note titled 'AAPL x5'."),
        ("Yahoo Finance", "Calculator", "Docs", "MSFT", "", "Read the current MSFT quote price in Yahoo Finance, multiply it by 4 in Calculator, and save the quote and total in a Docs document titled 'MSFT Position'."),
        ("Merriam-Webster", "Translate", "Keep", "ephemeral", "", "Look up the definition of 'ephemeral' in Merriam-Webster, translate the word into Spanish in Translate, and save the English word, short definition, and Spanish translation in a Keep note titled 'Vocab Ephemeral'."),
        ("Merriam-Webster", "Translate", "Docs", "resilient", "", "Check the definition of 'resilient' in Merriam-Webster, translate it into French in Translate, and save the word, definition, and translation in a Docs document titled 'Vocab Resilient'."),
        ("Merriam-Webster", "Translate", "Keep", "luminous", "", "Look up 'luminous' in Merriam-Webster, translate it into German in Translate, and save the entry in a Keep note titled 'Vocab Luminous'."),
        ("Merriam-Webster", "Translate", "Keep", "serene", "", "Look up 'serene' in Merriam-Webster, translate it into Italian in Translate, and save both in a Keep note titled 'Vocab Serene'."),
        ("Wikipedia", "Calculator", "Clock", "Earth", "Moon", "Find the Moon's orbital period in days (rounded to nearest whole number) on Wikipedia, double it in Calculator, and set a Clock timer for that many seconds."),
        ("Chrome", "Keep", "Clock", "Tokyo", "", "Look up the current local time in Tokyo on timeanddate.com in Chrome, add Tokyo to Clock's world clock cities, and save Tokyo's time in a Keep note titled 'Tokyo Time'."),
        ("Chrome", "Keep", "Clock", "London", "", "Check the current local time in London on timeanddate.com in Chrome, add London to Clock's world clock list, and record the time in a Keep note titled 'London Time'."),
        ("Chrome", "Keep", "Clock", "Sydney", "", "Look up Sydney's current local time on timeanddate.com in Chrome, add Sydney as a world clock city in Clock, and note the time in Keep titled 'Sydney Time'."),
        ("Maps", "Keep", "Contacts", "New York Public Library", "", "Find the street address of the New York Public Library in Maps, save it in a Keep note titled 'NYPL Address', and add a contact named 'NYPL Desk' with that address or note."),
        ("Calendar", "Calculator", "Keep", "2027", "", "Check what weekday July 4, 2027 falls on in Calendar, compute 365 * 2 in Calculator, and save both in a Keep note titled 'Calendar Calc'."),
    ]
    for a1, a2, a3, *_rest, gtext in calc_chains:
        specs.append({
            "app": a1,
            "goal": gtext,
            "difficulty": "hard",
            "category": "cross_app",
            "needs": [a1, a2, a3],
            "routes": [f"Complete steps sequentially across {a1} -> {a2} -> {a3}"],
            "keypoints": [f"Extracted source value from {a1}", f"Transformed or checked in {a2}", f"Recorded final output in {a3}"],
        })

    # 2-app chains across Chrome, Calculator, Unit Converter, Wikipedia, Keep, Docs, Clock
    two_app_wiki_calc = [
        ("1969", "2026", "Apollo 11 Moon landing year", "Wikipedia", "Calculator", "Subtract the Apollo 11 Moon landing year found in Wikipedia from 2026 in Calculator, and report both values."),
        ("1889", "2026", "Eiffel Tower completion year", "Chrome", "Calculator", "Find the year the Eiffel Tower was completed on Wikipedia in Chrome, subtract it from 2026 in Calculator, and report the tower's age."),
        ("1912", "2026", "Titanic sinking year", "Wikipedia", "Calculator", "Look up the year the Titanic sank in Wikipedia, subtract it from 2026 in Calculator, and report the number of years."),
        ("1953", "2026", "first Mount Everest ascent year", "Chrome", "Calculator", "Find the year of the first ascent of Mount Everest on Wikipedia in Chrome, subtract it from 2026 in Calculator, and report the result."),
        ("1776", "2026", "US Declaration of Independence year", "Wikipedia", "Calculator", "Find the year the US Declaration of Independence was signed in Wikipedia, subtract it from 2026 in Calculator, and report the difference."),
        ("1903", "2026", "first powered airplane flight year", "Chrome", "Calculator", "Look up the year of the Wright brothers' first powered flight in Chrome, subtract it from 2026 in Calculator, and report the result."),
        ("1990", "2026", "Hubble Space Telescope launch year", "Wikipedia", "Calculator", "Find the Hubble Space Telescope launch year in Wikipedia, subtract it from 2026 in Calculator, and report its age in years."),
        ("1869", "2026", "Suez Canal opening year", "Chrome", "Calculator", "Find the year the Suez Canal opened on Wikipedia in Chrome, subtract it from 2026 in Calculator, and report the result."),
        ("1928", "2026", "penicillin discovery year", "Wikipedia", "Calculator", "Look up the year Alexander Fleming discovered penicillin in Wikipedia, subtract it from 2026 in Calculator, and report the result."),
        ("1989", "2026", "World Wide Web invention year", "Chrome", "Calculator", "Find the year Tim Berners-Lee proposed the World Wide Web on Wikipedia in Chrome, subtract it from 2026 in Calculator, and report the result."),
    ]
    for _, _, _, a1, a2, gtext in two_app_wiki_calc:
        specs.append({
            "app": a1,
            "goal": gtext,
            "difficulty": "moderate",
            "category": "cross_app",
            "needs": [a1, a2],
        })

    two_app_unit_conv = [
        ("speed of sound in dry air (m/s)", "Speed", "Meters per second", "Kilometers per hour", "Wikipedia", "Unit Converter"),
        ("marathon race distance (km)", "Length", "Kilometers", "Miles", "Chrome", "Unit Converter"),
        ("Olympic swimming pool length (m)", "Length", "Meters", "Feet", "Wikipedia", "Unit Converter"),
        ("Mount Fuji height (m)", "Length", "Meters", "Feet", "Chrome", "Unit Converter"),
        ("boiling point of water (Celsius)", "Temperature", "Celsius", "Fahrenheit", "Wikipedia", "Unit Converter"),
        ("freezing point of mercury (Celsius)", "Temperature", "Celsius", "Fahrenheit", "Chrome", "Unit Converter"),
        ("average human body temperature (Celsius)", "Temperature", "Celsius", "Fahrenheit", "Wikipedia", "Unit Converter"),
        ("weight of 10 liters of water (kg)", "Weight", "Kilograms", "Pounds", "Chrome", "Unit Converter"),
        ("length of a football pitch (meters)", "Length", "Meters", "Yards", "Wikipedia", "Unit Converter"),
        ("standard 1 gallon jug (gallons)", "Volume", "Gallons", "Liters", "Chrome", "Unit Converter"),
    ]
    for concept, ucat, u1, u2, a1, a2 in two_app_unit_conv:
        src = "Wikipedia" if a1 == "Wikipedia" else "Wikipedia in Chrome"
        specs.append({
            "app": a1,
            "goal": f"Find the {concept} using {src}, then convert it from {u1} to {u2} in Unit Converter and report both numbers.",
            "difficulty": "moderate",
            "category": "cross_app",
            "needs": [a1, a2],
        })

    # Chrome / Wikipedia / Calculator -> Keep / Docs / Clock
    two_app_notes = [
        ("Wikipedia", "Keep", "Ada Lovelace", "birth year and main achievement", "Ada Lovelace Bio"),
        ("Wikipedia", "Docs", "Alan Turing", "birthplace and field of work", "Alan Turing Summary"),
        ("Wikipedia", "Keep", "Nikola Tesla", "birth year and two inventions", "Nikola Tesla Facts"),
        ("Wikipedia", "Docs", "Rosalind Franklin", "major scientific contribution and year", "Rosalind Franklin"),
        ("Wikipedia", "Keep", "Galileo Galilei", "birth city and two astronomical discoveries", "Galileo Notes"),
        ("Wikipedia", "Docs", "Katherine Johnson", "organization and notable space missions", "Katherine Johnson"),
        ("Chrome", "Keep", "Great Wall of China", "approximate total length and era", "Great Wall Facts"),
        ("Chrome", "Docs", "Colosseum", "city and construction completion year", "Colosseum Summary"),
        ("Chrome", "Keep", "Taj Mahal", "city and commissioning ruler", "Taj Mahal Notes"),
        ("Chrome", "Docs", "Parthenon", "city and century built", "Parthenon Summary"),
        ("Chrome", "Keep", "Panama Canal", "year opened and oceans connected", "Panama Canal Facts"),
        ("Chrome", "Docs", "Suez Canal", "year opened and seas connected", "Suez Canal Summary"),
    ]
    for src, dst, topic, fields, title in two_app_notes:
        src_desc = "Wikipedia" if src == "Wikipedia" else "Wikipedia in Chrome"
        dst_desc = f"a Keep note titled '{title}'" if dst == "Keep" else f"a Docs document titled '{title}'"
        specs.append({
            "app": src,
            "goal": f"Look up '{topic}' on {src_desc}, find its {fields}, and save those facts in {dst_desc}.",
            "difficulty": "hard",
            "category": "cross_app",
            "needs": [src, dst],
        })

    # Calculator <-> Keep / Docs / Clock / Unit Converter
    calc_pairs = [
        ("144 * 25", "3600", "Keep", "Calc 144x25"),
        ("sqrt(625) + 19", "44", "Keep", "Root Sum"),
        ("18% of 450", "81", "Docs", "Percent Calc"),
        ("2^10 - 24", "1000", "Docs", "Powers of Two"),
        ("985 / 5", "197", "Keep", "Division Check"),
        ("37 * 19", "703", "Docs", "Product Check"),
        ("1250 - 385", "865", "Keep", "Balance Diff"),
        ("15^2 + 8^2", "289", "Docs", "Squares Sum"),
    ]
    for expr, _, dst, title in calc_pairs:
        dst_desc = f"a Keep note titled '{title}'" if dst == "Keep" else f"a Docs document titled '{title}'"
        specs.append({
            "app": "Calculator",
            "goal": f"Compute {expr} in Calculator, then save the expression and result in {dst_desc}.",
            "difficulty": "moderate",
            "category": "cross_app",
            "needs": ["Calculator", dst],
        })

    # Clock + Calculator / Unit Converter / Keep / Docs
    clock_chains = [
        ("Calculator", "In Calculator, compute 3 * 60 + 45, then set a Clock timer for that many seconds."),
        ("Calculator", "Compute 7 * 15 in Calculator, then start a Clock timer for that number of seconds."),
        ("Unit Converter", "In Unit Converter, convert 5 minutes to seconds, then set a Clock timer for half that duration (150 seconds)."),
        ("Keep", "Create a Clock alarm for 6:45 AM labeled 'Morning Walk', then save the alarm time and label in a Keep note titled 'Alarm Backup'."),
        ("Docs", "Add Zurich and Singapore to Clock's world clock list, then record both cities' displayed times in a Docs document titled 'World Clocks'."),
        ("Keep", "Add Paris and Tokyo to Clock's world clock list, then create a Keep note titled 'City Times' with both displayed times."),
        ("Tasks", "Set a Clock timer for 10 minutes labeled 'Read Chapter', then add a task in Tasks titled 'Finish 10-minute reading timer'."),
        ("Calendar", "Check today's date and day of week in Calendar, then record it alongside Cairo's world clock time from Clock in a Keep note."),
    ]
    for other, gtext in clock_chains:
        needs = ["Clock", other] if "Keep" not in gtext or other == "Keep" else ["Clock", other, "Keep"]
        specs.append({
            "app": "Clock",
            "goal": gtext,
            "difficulty": "moderate",
            "category": "cross_app",
            "needs": needs,
        })

    # Additional 2-app chains to reach rich diversity (~25% of curriculum)
    extra_two_app = [
        ("Translate", "Keep", "Translate 'Where is the train station?' from English to French in Translate, and save both sentences in a Keep note titled 'French Phrase'."),
        ("Translate", "Docs", "Translate 'Good morning, how are you?' from English to Spanish in Translate, and write both in a Docs document titled 'Spanish Greeting'."),
        ("Translate", "Keep", "Translate 'Thank you very much' from English to German in Translate, and save the result in a Keep note titled 'German Thanks'."),
        ("Translate", "Docs", "Translate 'One ticket please' from English to Italian in Translate, and save it in a Docs document titled 'Italian Travel'."),
        ("Google", "Keep", "Use the Google app to find the currency of Switzerland, and record it in a Keep note titled 'Swiss Currency'."),
        ("Google", "Calculator", "Look up the number of feet in a mile using Google, then divide it by 4 in Calculator and report the result."),
        ("Google", "Unit Converter", "Find the height of Mount Etna in meters using Google, then convert it to feet in Unit Converter."),
        ("Google", "Docs", "Search Google for the capital and population of Norway, and save both values in a Docs document titled 'Norway Info'."),
        ("Settings", "Keep", "Inspect the device model and Android version in Settings > About phone, and save both in a Keep note titled 'Device Specs'."),
        ("Settings", "Docs", "Check the battery percentage and storage used in Settings, and record them in a Docs document titled 'Phone Health'."),
        ("Files", "Keep", "Check the free space shown in Files internal storage, and save it in a Keep note titled 'Storage Note'."),
        ("Contacts", "Keep", "Create a contact named 'Clara Vance' with phone '555-0133' in Contacts, then record her name and number in a Keep note titled 'New Contact'."),
        ("Wikipedia", "Tasks", "Look up the release year of '2001: A Space Odyssey' in Wikipedia, then add a task in Tasks titled 'Watch 2001 (1968)'."),
        ("Wikipedia", "Calendar", "Find the month and day of Earth Day in Wikipedia, then view that date in 2027 inside Calendar and report the weekday."),
        ("Chrome", "Calendar", "Look up the date of International Pi Day on Wikipedia in Chrome, then navigate to that date in 2027 in Calendar and report its weekday."),
        ("Chrome", "Unit Converter", "Visit weather.com or timeanddate.com in Chrome to check London's temperature, and convert it between Celsius and Fahrenheit in Unit Converter."),
        ("Chrome", "Calculator", "Open Wikipedia's article for the Great Pyramid of Giza in Chrome, note its original height in meters, and multiply it by 2 in Calculator."),
        ("Chrome", "Docs", "Open bbc.com/news in Chrome, note the top two World headlines, and save them in a Docs document titled 'BBC Snapshot'."),
        ("Chrome", "Keep", "Open archive.org in Chrome, search for 'Voyager Golden Record', and save the top item's title in a Keep note titled 'Archive Find'."),
        ("Maps", "Docs", "Search Maps for 'Central Station Sydney', inspect its details, and save the address in a Docs document titled 'Sydney Station'."),
    ]
    for a1, a2, gtext in extra_two_app:
        specs.append({
            "app": a1,
            "goal": gtext,
            "difficulty": "moderate",
            "category": "cross_app",
            "needs": [a1, a2],
        })

    # Additional 3-app and 2-app bounded chains to reach ~350+ cross_app_chains
    three_app_more = [
        ("Wikipedia", "Unit Converter", "Keep", "Mount Logan", "elevation in meters", "Meters", "Feet", "Mount Logan Height"),
        ("Chrome", "Unit Converter", "Docs", "Matterhorn", "elevation in meters", "Meters", "Feet", "Matterhorn Height"),
        ("Wikipedia", "Unit Converter", "Keep", "Lake Superior", "surface area in square kilometers", "Square kilometers", "Square miles", "Lake Superior Area"),
        ("Chrome", "Unit Converter", "Docs", "Lake Victoria", "surface area in square kilometers", "Square kilometers", "Square miles", "Lake Victoria Area"),
        ("Wikipedia", "Unit Converter", "Keep", "Volga", "length in kilometers", "Kilometers", "Miles", "Volga Length"),
        ("Chrome", "Unit Converter", "Docs", "Yangtze", "length in kilometers", "Kilometers", "Miles", "Yangtze Length"),
        ("Wikipedia", "Unit Converter", "Keep", "Mount McKinley", "elevation in meters", "Meters", "Feet", "Denali Height"),
        ("Chrome", "Unit Converter", "Docs", "Mont Blanc", "elevation in meters", "Meters", "Feet", "Mont Blanc Height"),
        ("Wikipedia", "Unit Converter", "Keep", "Caspian Sea", "maximum depth in meters", "Meters", "Feet", "Caspian Depth"),
        ("Chrome", "Unit Converter", "Docs", "Red Sea", "maximum depth in meters", "Meters", "Feet", "Red Sea Depth"),
    ]
    for a1, a2, a3, topic, metric, u1, u2, title in three_app_more:
        src = "Wikipedia" if a1 == "Wikipedia" else "Wikipedia in Chrome"
        dst = f"a Keep note titled '{title}'" if a3 == "Keep" else f"a Docs document titled '{title}'"
        specs.append({
            "app": a1,
            "goal": f"Find the {metric} of {topic} on {src}, convert it from {u1} to {u2} in Unit Converter, and save both values in {dst}.",
            "difficulty": "hard",
            "category": "cross_app",
            "needs": [a1, a2, a3],
            "routes": [f"Complete {a1} -> {a2} -> {a3} cleanly in <= 8 steps"],
            "keypoints": [f"Found {topic} {metric}", f"Converted {u1} to {u2}", f"Saved result in {a3}"],
        })

    # Wikipedia / Chrome facts -> Calculator -> Keep / Docs / Tasks
    wiki_calc_save = [
        ("Wikipedia", "Calculator", "Keep", "Apollo 11", "Apollo 17", "landing years", "Apollo Span"),
        ("Chrome", "Calculator", "Keep", "Voyager 1", "Voyager 2", "launch years", "Voyager Years"),
        ("Wikipedia", "Calculator", "Docs", "World War I", "World War II", "start years", "War Gap"),
        ("Chrome", "Calculator", "Docs", "Eiffel Tower", "Empire State Building", "completion years", "Tower Gap"),
        ("Wikipedia", "Calculator", "Keep", "Mercury", "Mars", "orbital periods in days", "Orbit Sum"),
        ("Chrome", "Calculator", "Keep", "Jupiter", "Saturn", "number of major or total listed moons or orbital periods", "Gas Giants"),
        ("Wikipedia", "Calculator", "Docs", "Mount Kilimanjaro", "Mount Fuji", "elevations in meters", "Peak Compare"),
        ("Chrome", "Calculator", "Docs", "Nile", "Danube", "lengths in kilometers", "River Compare"),
    ]
    for a1, a2, a3, t1, t2, what, title in wiki_calc_save:
        src = "Wikipedia" if a1 == "Wikipedia" else "Wikipedia in Chrome"
        dst = f"a Keep note titled '{title}'" if a3 == "Keep" else f"a Docs document titled '{title}'"
        specs.append({
            "app": a1,
            "goal": f"Look up the {what} of {t1} and {t2} on {src}, compute their difference in Calculator, and record both values and the difference in {dst}.",
            "difficulty": "hard",
            "category": "cross_app",
            "needs": [a1, a2, a3],
        })

    # More 2-app Wikipedia/Chrome -> Keep/Docs/Tasks/Clock/Unit Converter/Calculator
    facts_2app = [
        ("Marie Curie", "birth year and discovery", "Wikipedia", "Keep"),
        ("Isaac Newton", "birth year and key book", "Chrome", "Keep"),
        ("Charles Darwin", "birth year and famous voyage ship", "Wikipedia", "Docs"),
        ("Albert Einstein", "birthplace and Nobel year", "Chrome", "Docs"),
        ("Leonardo da Vinci", "birth year and two famous works", "Wikipedia", "Keep"),
        ("Johannes Gutenberg", "invention and century", "Chrome", "Keep"),
        ("Louis Pasteur", "birth year and two contributions", "Wikipedia", "Docs"),
        ("Alexander Fleming", "birthplace and discovery year", "Chrome", "Docs"),
        ("Grace Hopper", "birth year and computing milestone", "Wikipedia", "Keep"),
        ("Carl Sagan", "birth year and famous TV series", "Chrome", "Keep"),
        ("Rachel Carson", "famous book and publication year", "Wikipedia", "Docs"),
        ("Jane Goodall", "field of research and decade started", "Chrome", "Docs"),
    ]
    for person, info, src, dst in facts_2app:
        src_str = "Wikipedia" if src == "Wikipedia" else "Wikipedia in Chrome"
        dst_str = f"a Keep note titled '{person}'" if dst == "Keep" else f"a Docs document titled '{person}'"
        specs.append({
            "app": src,
            "goal": f"Look up {person} on {src_str} to find their {info}, and save those facts in {dst_str}.",
            "difficulty": "hard",
            "category": "cross_app",
            "needs": [src, dst],
        })

    weather_conv_cities = [
        ("Austin", "Keep"), ("Portland", "Docs"), ("Miami", "Keep"), ("Boston", "Docs"),
        ("Seattle", "Keep"), ("Chicago", "Docs"), ("Phoenix", "Keep"), ("Atlanta", "Docs"),
    ]
    for city, dst in weather_conv_cities:
        dst_str = f"a Keep note titled '{city} C/F'" if dst == "Keep" else f"a Docs document titled '{city} Weather'"
        specs.append({
            "app": "The Weather Channel",
            "goal": f"Check today's temperature in Fahrenheit for {city} in The Weather Channel, convert it to Celsius in Unit Converter, and save both readings in {dst_str}.",
            "difficulty": "hard",
            "category": "cross_app",
            "needs": ["The Weather Channel", "Unit Converter", dst],
        })

    translate_pairs = [
        ("French", "Where is the museum?", "Museum French"),
        ("Spanish", "I would like a glass of water.", "Water Spanish"),
        ("German", "How much does this ticket cost?", "Ticket German"),
        ("Italian", "What time does the train leave?", "Train Italian"),
        ("Portuguese", "Thank you for your help.", "Thanks Portuguese"),
        ("Japanese", "Excuse me, where is the exit?", "Exit Japanese"),
    ]
    for idx, (lang, phrase, title) in enumerate(translate_pairs):
        dst = "Keep" if idx % 2 == 0 else "Docs"
        dst_str = f"a Keep note titled '{title}'" if dst == "Keep" else f"a Docs document titled '{title}'"
        specs.append({
            "app": "Translate",
            "goal": f"Translate '{phrase}' from English to {lang} in Translate, and save both the English phrase and {lang} translation in {dst_str}.",
            "difficulty": "moderate",
            "category": "cross_app",
            "needs": ["Translate", dst],
        })

    # Additional 2-app Calculator <-> Unit Converter / Clock / Keep / Docs / Wikipedia / Chrome
    calc_unit_more = [
        ("150 + 75", "Kilometers", "Miles", "Length", "Calculator", "Unit Converter"),
        ("12 * 8", "Ounces", "Grams", "Weight", "Calculator", "Unit Converter"),
        ("32 + 40", "Fahrenheit", "Celsius", "Temperature", "Calculator", "Unit Converter"),
        ("25 * 4", "Meters", "Feet", "Length", "Calculator", "Unit Converter"),
        ("18 * 5", "Kilometers per hour", "Miles per hour", "Speed", "Calculator", "Unit Converter"),
        ("60 * 3", "Minutes", "Hours", "Time", "Calculator", "Unit Converter"),
        ("512 * 2", "Megabytes", "Gigabytes", "Data", "Calculator", "Unit Converter"),
        ("10 * 10", "Square meters", "Square feet", "Area", "Calculator", "Unit Converter"),
    ]
    for expr, u1, u2, cat_name, a1, a2 in calc_unit_more:
        specs.append({
            "app": a1,
            "goal": f"Compute {expr} in Calculator, then open Unit Converter > {cat_name} to convert that result from {u1} to {u2} and report both numbers.",
            "difficulty": "moderate",
            "category": "cross_app",
            "needs": [a1, a2],
        })

    world_cities_clock = ["Berlin", "Toronto", "Madrid", "Seoul", "Vienna", "Dublin", "Lisbon", "Athens"]
    for city in world_cities_clock:
        specs.append({
            "app": "Chrome",
            "goal": f"Check the current time in {city} on timeanddate.com in Chrome, then add {city} to Clock's world clock list and verify both match.",
            "difficulty": "moderate",
            "category": "cross_app",
            "needs": ["Chrome", "Clock"],
        })

    wiki_keep_titles = [
        ("Mount Vesuvius", "last major eruption year", "Vesuvius"),
        ("Grand Canyon", "maximum depth or length", "Grand Canyon"),
        ("Great Barrier Reef", "approximate length in kilometers", "Reef Facts"),
        ("Hubble Space Telescope", "launch date", "Hubble Date"),
        ("International Space Station", "launch year", "ISS Year"),
        ("Voyager 1", "launch date", "Voyager Date"),
        ("James Webb Space Telescope", "launch date", "JWST Date"),
        ("Saturn", "orbital period", "Saturn Orbit"),
    ]
    for topic, field_q, title in wiki_keep_titles:
        specs.append({
            "app": "Wikipedia",
            "goal": f"Look up '{topic}' in Wikipedia to find its {field_q}, and save that fact in a Keep note titled '{title}'.",
            "difficulty": "moderate",
            "category": "cross_app",
            "needs": ["Wikipedia", "Keep"],
        })

    return specs


# ---------------------------------------------------------------------------
# Bucket 5: Signed-In Laptop Apps (Drive, Gmail w/ {TEST_EMAIL}, Docs, Keep, Tasks)
# ---------------------------------------------------------------------------
def _specs_laptop_signed_in():
    specs = []

    # 1. Gmail with {TEST_EMAIL}
    gmail_subjects = [
        ("Daily Status Check", "Checked emulator status and ready for testing."),
        ("Grocery Reminder", "Need apples, oats, and sparkling water."),
        ("Weekend Hike Plan", "Trailhead parking opens at 8 AM Saturday."),
        ("Reading List Update", "Added two science history books to the list."),
        ("Project Sync Notes", "Drafted outline and confirmed next milestone."),
        ("Weather Summary", "Sunny skies expected through tomorrow afternoon."),
        ("Budget Check", "Reviewed monthly utilities and transit totals."),
        ("Meeting Prep", "Prepared three agenda items for tomorrow morning."),
        ("Travel Checklist", "Passport, charger, and offline map downloaded."),
        ("Study Schedule", "Two hours reserved for practice problems tonight."),
        ("Recipe Save", "Found a quick 20-minute chickpea curry recipe."),
        ("Lab Verification", "Confirmed output metrics match expected range."),
    ]
    for subj, body in gmail_subjects:
        specs.append({
            "app": "Gmail",
            "goal": f"Open Gmail, compose an email to {{TEST_EMAIL}} with subject '{subj}' and body '{body}', and send it.",
            "difficulty": "moderate",
            "category": "form_typing",
            "needs": ["Gmail"],
        })

    # Cross-app -> Gmail to {TEST_EMAIL}
    gmail_cross = [
        ("Calculator", "Compute 384 * 27 in Calculator, then open Gmail and send an email to {TEST_EMAIL} with subject 'Product Result' containing the calculation and answer."),
        ("Unit Converter", "Convert 42 kilometers to miles in Unit Converter, then open Gmail and email {TEST_EMAIL} with subject 'Distance Conversion' reporting the converted value."),
        ("Wikipedia", "Look up the height of Mount Olympus in meters in Wikipedia, then send an email in Gmail to {TEST_EMAIL} with subject 'Olympus Height' stating the value."),
        ("Chrome", "Find the current year's featured topic or today's date summary on Wikipedia in Chrome, then email {TEST_EMAIL} in Gmail with subject 'Wiki Note' summarizing what you read."),
        ("The Weather Channel", "Check the current temperature in Seattle in The Weather Channel, then open Gmail and send {TEST_EMAIL} an email with subject 'Seattle Weather' reporting it."),
        ("Settings", "Find the device's Android version and battery percentage in Settings, then email {TEST_EMAIL} in Gmail with subject 'Device Report' listing both."),
        ("Clock", "Add Tokyo to Clock's world clock list, note Tokyo's displayed time, and send an email in Gmail to {TEST_EMAIL} with subject 'Tokyo Clock' containing that time."),
        ("Merriam-Webster", "Look up the Word of the Day in Merriam-Webster, then open Gmail and email {TEST_EMAIL} with subject 'Word of the Day' containing the word and definition."),
        ("Yahoo Finance", "Check the current quote price of AAPL in Yahoo Finance, then send an email to {TEST_EMAIL} in Gmail with subject 'AAPL Quote' reporting the price."),
        ("Keep", "Create a Keep note titled 'Quick Memo' with body 'Confirm Friday schedule', then open Gmail and send {TEST_EMAIL} an email with the same subject and body."),
    ]
    for src, gtext in gmail_cross:
        specs.append({
            "app": "Gmail",
            "goal": gtext,
            "difficulty": "hard",
            "category": "cross_app",
            "needs": ["Gmail", src],
        })

    # Gmail read/search/navigation (no send needed)
    gmail_browse = [
        ("Open Gmail, switch from Inbox to Sent, then to Drafts, and report how many items appear in Drafts.", "navigation_back", "moderate"),
        ("Open Gmail, open the navigation drawer, inspect Spam and Starred labels, return to Inbox, and report whether any unread messages are in Inbox.", "navigation_back", "moderate"),
        ("In Gmail, search mail for 'welcome', open the first matching message if any, and report its sender and subject.", "search", "moderate"),
        ("In Gmail, search mail for 'verification', inspect the search results screen, and return to the primary Inbox.", "search", "simple"),
        ("Open Gmail, switch to Starred, inspect any starred messages, then switch back to Inbox.", "navigation_back", "simple"),
        ("Open Gmail, open the navigation drawer, scroll to Settings, open General settings, and report two visible options without changing them.", "scroll_find", "moderate"),
        ("In Gmail, open the first email in the Inbox, scroll to read its full body, and navigate back to the Inbox list.", "scroll_find", "moderate"),
        ("Open Gmail, check the All Mail folder, sort or scroll down to check older items, and return to Inbox.", "scroll_find", "moderate"),
    ]
    for gtext, cat, diff in gmail_browse:
        specs.append({
            "app": "Gmail",
            "goal": gtext,
            "difficulty": diff,
            "category": cat,
            "needs": ["Gmail"],
        })

    # 2. Google Drive (0 HF tasks -> high priority for laptop!)
    drive_folders = [
        "Quarterly Reports", "Reading PDFs", "Trip Photos", "Course Materials",
        "Design Mockups", "Meeting Notes", "Receipt Scans", "Lab Datasets",
        "Workshop Handouts", "Music Charts", "Archive 2026", "Book Drafts",
    ]
    for i, folder in enumerate(drive_folders):
        if i % 3 == 0:
            gtext = f"Open Google Drive, go to the Files tab, create a new folder named '{folder}', and open it."
            cat, diff = "form_typing", "moderate"
        elif i % 3 == 1:
            gtext = f"In Google Drive, create a folder named '{folder}' inside My Drive, switch between list and grid view, and verify '{folder}' appears."
            cat, diff = "multi_step", "moderate"
        else:
            gtext = f"In Google Drive, create a folder named '{folder}', search Drive for '{folder}', and open the matching folder."
            cat, diff = "search", "moderate"
        specs.append({
            "app": "Drive",
            "goal": gtext,
            "difficulty": diff,
            "category": cat,
            "needs": ["Drive"],
        })

    drive_nav = [
        ("Open Google Drive, visit Home, Starred, Shared, and Files tabs in order, and report what appears in Files.", "navigation_back", "moderate"),
        ("In Google Drive, open the navigation drawer and check Storage to report how much storage is used out of the total.", "info_lookup", "simple"),
        ("Open Google Drive, go to the Files tab, sort items by Name and then by Last modified, and report the top item.", "multi_step", "moderate"),
        ("In Google Drive, switch from list view to grid view on the Files tab, then switch back to list view.", "single_action", "simple"),
        ("Open Google Drive Settings from the side menu, scroll through the options, and report two visible settings without changing them.", "scroll_find", "moderate"),
        ("In Google Drive, search for 'Document', inspect the search results, and return to the Home tab.", "search", "simple"),
        ("In Google Drive, create a folder named 'Project Alpha', inside it create a subfolder named 'Drafts', then back out to My Drive.", "multi_step", "hard"),
        ("Open Google Drive, check the Starred tab, switch to the Shared tab, and report whether any items are listed in either tab.", "info_lookup", "moderate"),
        ("In Google Drive, open the Files tab, scroll down to the bottom of the list, and report the last listed folder or file.", "scroll_find", "moderate"),
        ("Open Google Drive, inspect Storage details, then return to Home and switch to the Files tab.", "navigation_back", "moderate"),
    ]
    for gtext, cat, diff in drive_nav:
        specs.append({
            "app": "Drive",
            "goal": gtext,
            "difficulty": diff,
            "category": cat,
            "needs": ["Drive"],
        })

    drive_cross = [
        ("Wikipedia", "In Wikipedia, find the year the Rosetta Stone was discovered, then create a folder in Google Drive named 'Rosetta - <year>' substituting that year."),
        ("Chrome", "Open Wikipedia in Chrome to find the capital of Iceland, then create a Google Drive folder named after that capital city."),
        ("Calculator", "Compute 256 * 16 in Calculator, then create a Google Drive folder named 'Batch <result>' using the computed number."),
        ("Keep", "Create a folder named 'Research Sync' in Google Drive, then create a Keep note titled 'Drive Folders' mentioning 'Research Sync'."),
        ("Docs", "Create a Google Drive folder named 'Essay Workspace', then create a blank Docs document titled 'Essay Intro'."),
    ]
    for other, gtext in drive_cross:
        specs.append({
            "app": "Drive",
            "goal": gtext,
            "difficulty": "hard",
            "category": "cross_app",
            "needs": ["Drive", other],
        })

    # 3. Signed-in Docs, Keep, Tasks, Play Books workflows (no forbidden 'pin' or 'account')
    signed_in_extra = [
        ("Keep", "Create a Keep checklist titled 'Camping Gear' with items Tent, Flashlight, Sleeping Bag, and First Aid Kit, color the note green, and check off Flashlight.", "multi_step", "moderate"),
        ("Keep", "Create a Keep note titled 'Book Quotes' with two short sentences, archive the note you created, then open Archive from the menu to verify it is there.", "multi_step", "hard"),
        ("Keep", "Create two Keep notes titled 'Alpha Memo' and 'Beta Memo', switch between grid and list view, and search for 'Beta Memo'.", "multi_step", "moderate"),
        ("Keep", "Create a Keep note titled 'Evening Stretch' with body '15 minutes mobility', add a time reminder on that note, and save it.", "form_typing", "moderate"),
        ("Tasks", "In Tasks, create a new list named 'Home Repairs', add tasks 'Fix kitchen hinge' and 'Oil front door', star the first task, and sort by starred.", "multi_step", "moderate"),
        ("Tasks", "In Tasks, create a list named 'Study Goals', add 'Read chapter 4' with due date tomorrow and 'Practice quiz', mark 'Practice quiz' as done, and leave the list open.", "multi_step", "moderate"),
        ("Tasks", "In Tasks, create a list named 'Errands 2026', add three tasks of your choice with details, sort the list by date, and report all three titles.", "form_typing", "hard"),
        ("Docs", "In Docs, create a blank document titled 'Lab Protocol', add a bold heading 'Materials' and a numbered list 'Beaker, Scale, Timer', then rename or verify the title.", "form_typing", "moderate"),
        ("Docs", "Create a Docs document titled 'Weekly Retro' with headings 'Went Well' and 'Next Week' and two bullet points under each, then return to the Docs list.", "form_typing", "hard"),
        ("Docs", "In Docs, switch between list view and grid view on the home screen, search for 'Lab Protocol' or create one if missing, and open it.", "multi_step", "moderate"),
        ("Play Books", "Open Play Books, browse the Library tab, then switch to Shop and search for 'Cosmos', opening the book details page without buying.", "navigation_back", "moderate"),
        ("Play Books", "In Play Books, open Shop, search for 'The Odyssey', open a free sample to read the first page, and return to the book details page.", "multi_step", "moderate"),
    ]
    for app, gtext, cat, diff in signed_in_extra:
        specs.append({
            "app": app,
            "goal": gtext,
            "difficulty": diff,
            "category": cat,
            "needs": [app],
        })

    # Additional Gmail + Drive parameterized combinations so laptop_signed_in is ~200+ goals
    for topic in ["Project Alpha", "Weekly Metrics", "Client Agenda", "Design Checklist", "Archive Batch", "Release Notes"]:
        specs.append({
            "app": "Gmail",
            "goal": f"Open Gmail, write an email to {{TEST_EMAIL}} with subject '{topic}' and a short two-sentence status update, send it, then open the Sent folder to confirm it appears.",
            "difficulty": "moderate",
            "category": "multi_step",
            "needs": ["Gmail"],
        })
        specs.append({
            "app": "Drive",
            "goal": f"Open Google Drive, create a folder named '{topic}', open the folder, switch view layout, and return to My Drive.",
            "difficulty": "moderate",
            "category": "navigation_back",
            "needs": ["Drive"],
        })

    # Additional Drive / Gmail / Docs / Keep / Tasks signed-in coverage
    drive_more_folders = [
        "Budget 2026", "Reading Archive", "Science Notes", "Team Handouts",
        "Travel Docs", "Photo Backup", "Course Syllabus", "Recipe Folder",
        "Client Briefs", "Study Guides", "Invoice Scans", "Workshop Slides",
    ]
    for folder in drive_more_folders:
        specs.append({
            "app": "Drive",
            "goal": f"In Google Drive, navigate to the Files tab, create a folder named '{folder}', sort by Name, and open '{folder}'.",
            "difficulty": "moderate",
            "category": "multi_step",
            "needs": ["Drive"],
        })

    gmail_more = [
        ("Unit Test Summary", "All offline unit checks passed with zero errors."),
        ("Dataset Update", "Uploaded 45 newly verified entries to the summary table."),
        ("Schedule Confirmation", "Confirmed Wednesday 10 AM slot for the workshop."),
        ("Book Recommendation", "Started reading Longitude by Dava Sobel this week."),
        ("Weather Alert Note", "Bringing an umbrella for tomorrow afternoon."),
        ("Sprint Followup", "Completed prefix extraction and summary JSON checks."),
        ("Flight Itinerary", "Departure terminal B, boarding starts 45 minutes prior."),
        ("Pantry List", "Restocked chickpeas, olive oil, cumin, and tomatoes."),
    ]
    for subj, body in gmail_more:
        specs.append({
            "app": "Gmail",
            "goal": f"Open Gmail, compose an email to {{TEST_EMAIL}} with subject '{subj}' and body '{body}', send it, and return to Inbox.",
            "difficulty": "moderate",
            "category": "form_typing",
            "needs": ["Gmail"],
        })

    signed_in_cross = [
        ("Wikipedia", "Gmail", "Look up the capital of Portugal in Wikipedia, then send an email in Gmail to {TEST_EMAIL} with subject 'Portugal Capital' stating the city."),
        ("Unit Converter", "Gmail", "Convert 100 degrees Fahrenheit to Celsius in Unit Converter, then email {TEST_EMAIL} in Gmail with subject 'Temp Conversion' and the result."),
        ("Calculator", "Drive", "Compute 19 * 23 in Calculator, then create a folder in Google Drive named 'Calc <result>' substituting the answer."),
        ("Docs", "Drive", "Create a blank Docs document titled 'Field Summary' with one short paragraph, then open Google Drive and search for 'Field Summary'."),
        ("Keep", "Tasks", "Create a Keep note titled 'Friday Goal' with body 'Submit report', then add a matching task in Tasks titled 'Submit report'."),
        ("Tasks", "Gmail", "Create a task in Tasks named 'Prepare demo slides' with due date tomorrow, then email {TEST_EMAIL} in Gmail confirming the task."),
        ("Docs", "Gmail", "Create a Docs document titled 'Quick Note' with heading 'Update' and one sentence, then email {TEST_EMAIL} in Gmail with subject 'Quick Note Created'."),
        ("The Weather Channel", "Drive", "Check today's weather condition in Boston in The Weather Channel, then create a Google Drive folder named 'Boston Weather'."),
    ]
    for a1, a2, gtext in signed_in_cross:
        specs.append({
            "app": a2,
            "goal": gtext,
            "difficulty": "hard",
            "category": "cross_app",
            "needs": [a1, a2],
        })

    return specs


# ---------------------------------------------------------------------------
# Bucket 6: Under-covered apps & scroll_find / settings_toggle (apps.json)
# ---------------------------------------------------------------------------
def _specs_under_covered_and_scroll_find():
    specs = []

    # Targeted settings_toggle across apps.json apps (avoiding BAD words!)
    settings_toggles = [
        ("Settings", "Open Settings > Display, toggle Dark theme on, then toggle it back off and report whether Dark theme is on or off.", ["Open Settings -> Display -> Dark theme", "Use Settings search for 'Dark theme'"], ["Opened Display settings", "Toggled Dark theme and reported final state"]),
        ("Settings", "In Settings > Display, change Screen timeout to 2 minutes, then change it back to 1 minute and report the current value.", ["Open Settings -> Display -> Screen timeout"], ["Changed screen timeout and verified final setting"]),
        ("Settings", "Open Settings > Display, toggle Auto-rotate screen, inspect Display size and text, and report the current font size label.", ["Open Settings -> Display -> Auto-rotate screen"], ["Inspected Auto-rotate and Display size/text"]),
        ("Settings", "In Settings > Battery, toggle Battery Saver on, verify the status text changes, and turn Battery Saver back off.", ["Open Settings -> Battery -> Battery Saver"], ["Toggled Battery Saver and confirmed UI state"]),
        ("Settings", "Open Settings > Sound & vibration, turn Do Not Disturb on and back off, and report two volume sliders shown.", ["Open Settings -> Sound & vibration -> Do Not Disturb"], ["Inspected Sound & vibration and Do Not Disturb"]),
        ("Settings", "In Settings > Apps, open the notifications settings for Chrome, check whether notifications are allowed, and leave it on that screen.", ["Open Settings -> Apps -> Chrome -> Notifications"], ["Navigated to Chrome notification settings"]),
        ("Settings", "In Settings > Apps, scroll to find Clock, open its App info page, and check its storage and notification settings.", ["Open Settings -> Apps -> See all apps -> Clock"], ["Scrolled to Clock and opened App info"]),
        ("Settings", "Open Settings > Connected devices, inspect Bluetooth preferences without pairing, and report whether Bluetooth is currently on or off.", ["Open Settings -> Connected devices -> Connection preferences -> Bluetooth"], ["Checked Bluetooth toggle state"]),
        ("Clock", "Open Clock settings, inspect Timer sound and Silence after options, toggle Gradual volume increase, and return to the Alarm tab.", ["Open Clock -> three-dot menu -> Settings"], ["Opened Clock settings and toggled Gradual volume increase"]),
        ("Clock", "In Clock settings, change Start week on to Monday, then return to the Clock screen.", ["Open Clock -> Settings -> Start week on"], ["Updated Start week on setting"]),
        ("Calendar", "Open Calendar settings > General, turn on Show week numbers, return to Month view, and verify week numbers appear.", ["Open Calendar drawer -> Settings -> General -> Show week numbers"], ["Enabled Show week numbers and verified in Month view"]),
        ("Calendar", "In Calendar settings > General, toggle Show declined events or Alternate calendars inspection, and return to Week view.", ["Open Calendar -> Settings -> General"], ["Inspected Calendar General settings"]),
        ("Chrome", "Open Chrome settings > Search engine, switch the default search engine to DuckDuckGo, then switch it back to Google.", ["Open Chrome -> menu -> Settings -> Search engine"], ["Switched Chrome default search engine"]),
        ("Chrome", "In Chrome settings, scroll to Theme, switch between System default and Dark, and return to a tab.", ["Open Chrome -> menu -> Settings -> Theme"], ["Changed Chrome theme setting"]),
        ("Wikipedia", "Open Wikipedia settings, change the app theme to Dark or Sepia, adjust text size up one step, and return to Explore.", ["Open Wikipedia -> More/Saved -> Settings -> App theme"], ["Changed Wikipedia theme and text size"]),
        ("Calculator", "Open Calculator's menu > Choose theme, switch to Dark theme, then switch back to Light or System default.", ["Open Calculator -> three-dot menu -> Choose theme"], ["Toggled Calculator theme"]),
        ("Calculator", "In Calculator, open the scientific panel and switch between DEG (degrees) and RAD (radians), then compute cos(0).", ["Expand scientific panel -> tap RAD/DEG"], ["Switched angle mode and computed cos(0)"]),
        ("The Weather Channel", "Open The Weather Channel settings, switch temperature units between Fahrenheit and Celsius, and return to the city forecast.", ["Open The Weather Channel -> menu/settings -> Temperature units"], ["Changed temperature unit in The Weather Channel"]),
        ("AccuWeather", "In AccuWeather settings, switch Wind Speed units or Temperature units to Metric, then return to the main forecast screen.", ["Open AccuWeather -> Settings -> Units"], ["Updated AccuWeather measurement units"]),
        ("BBC News", "Open BBC News settings, adjust the article text size setting, then open a Technology article to see the updated text.", ["Open BBC News -> menu -> Settings -> Text size"], ["Adjusted BBC News text size"]),
        ("VLC", "Open VLC Settings > Interface, toggle Day/Night or theme mode, then return to the Video library.", ["Open VLC -> More -> Settings -> Interface"], ["Toggled VLC interface theme"]),
        ("Speedtest", "Open Speedtest Settings, change speed units from Mbps to MB/s and back to Mbps, and return to the Go screen.", ["Open Speedtest -> Settings -> Speed units"], ["Changed Speedtest unit setting"]),
        ("Habits", "Open Habits settings, inspect the interface and notification preferences, toggle compact view or dark theme if available, and return to the habit list.", ["Open Habits -> three-dot menu -> Settings"], ["Inspected and toggled Habits display setting"]),
        ("Files", "Open Files settings, check whether 'Show hidden files' is off or on, toggle it on, and return to Internal storage.", ["Open Files -> drawer -> Settings -> Show hidden files"], ["Toggled Show hidden files in Files"]),
        ("Messages", "Open Messages settings > General, inspect outgoing message sounds or automatic previews, toggle one visual preference, and return to the conversation list.", ["Open Messages -> profile/menu -> Messages settings"], ["Inspected and toggled Messages preference"]),
        ("Translate", "Open Translate settings, inspect Tap to Translate or Speed preferences without downloading offline packs, and return to the main translation box.", ["Open Translate -> profile/menu -> Settings"], ["Inspected Translate settings"]),
    ]
    for app, gtext, routes, kps in settings_toggles:
        specs.append({
            "app": app,
            "goal": gtext,
            "difficulty": "moderate",
            "category": "settings_toggle",
            "needs": [app],
            "routes": routes,
            "keypoints": kps,
        })

    # Targeted scroll_find across under-covered / low-pass apps in apps.json
    scroll_find_tasks = [
        ("Settings", "Open Settings > About phone, scroll down to find the Build number and Android version, and report both."),
        ("Settings", "Open Settings > Apps > See all apps, scroll down to find 'Unit Converter', open its App info page, and report its app size."),
        ("Settings", "Open Settings > Apps > See all apps, scroll down to find 'Wikipedia', open its App info page, and check its storage used."),
        ("Settings", "Open Settings > Storage, scroll through the storage categories, and report the space used by Apps and System."),
        ("Settings", "Open Settings > Battery > Battery usage, scroll through the list, and report the top two items."),
        ("AccuWeather", "In AccuWeather, search for 'Chicago', open the Daily forecast, and scroll down to find the forecast for day 7."),
        ("AccuWeather", "In AccuWeather, search for 'Tokyo', scroll down the main weather card to find the UV Index and Dew Point, and report both."),
        ("AccuWeather", "In AccuWeather, open Settings, scroll down to the bottom of the settings list, and report the app version or bottom two options."),
        ("ESPN", "In ESPN, open the Standings screen for NBA or Premier League, scroll down to find the 10th-ranked team, and report its name and record."),
        ("ESPN", "In ESPN, open the Top Headlines or News feed, scroll down to read the 5th listed headline, open it, and report its title."),
        ("ESPN", "In ESPN, search for 'Boston Celtics', open the team page, and scroll through the Schedule tab to find their next away game."),
        ("Play Books", "In Play Books > Shop, scroll down through the Top Charts or recommended shelves to find a classic novel, open its page, and report the publisher."),
        ("Play Books", "In Play Books, search for 'Astronomy', scroll down the results to open the 5th listed book, and report its title and author."),
        ("Myntra", "In Myntra, search for 'backpacks', scroll down past the first 8 items, open a backpack listing, and report its capacity or material details."),
        ("Myntra", "In Myntra, search for 'running shoes', open the Filters menu, scroll through the brand list to find 'Puma' or 'Nike', apply it, and report the first result."),
        ("Snapseed", "In Snapseed, open a device photo, tap Tools, scroll to the bottom of the Tools grid, open 'Frames' or 'Double Exposure', and report the options shown."),
        ("Snapseed", "In Snapseed, open a photo, open Looks, scroll horizontally across all preset looks to the end, select 'Pop' or 'Smooth', and undo it."),
        ("Arts & Culture", "In Arts & Culture, open Explore, scroll down to find the 'Museums' or 'Art Movements' section, open an item, and report its title."),
        ("Arts & Culture", "In Arts & Culture, search for 'Vincent van Gogh', open his artist page, scroll down to 'Artworks', and report three listed paintings."),
        ("Arts & Culture", "In Arts & Culture, open the Play tab, scroll down to find a visual puzzle or quiz game, and report its name."),
        ("Shazam", "In Shazam, open Charts, scroll down to find the #15 song on the chart, open it, and report the artist."),
        ("Shazam", "In Shazam, open Settings, scroll through the settings list to the bottom, and report two visible options."),
        ("Shazam", "In Shazam, search for 'Taylor Swift', scroll down to her top songs list, open one song page, and check if Lyrics are shown."),
        ("Habits", "In Habits, open Settings, scroll down to the Backup or Interface section, and report two available options."),
        ("Habits", "In Habits, create four habits ('Stretch', 'Journal', 'Walk', 'Read'), scroll the list, open 'Journal' statistics, and report its score."),
        ("Speedtest", "In Speedtest, open Results history, scroll through past results if any or open Settings, scroll to the bottom, and report the server or unit options."),
        ("Merriam-Webster", "In Merriam-Webster, search for 'run', scroll down through its multiple definitions to find the noun senses, and report one noun definition."),
        ("Merriam-Webster", "In Merriam-Webster, open Word of the Day, scroll down to read the 'Did You Know?' section, and report one fact from it."),
        ("Cricbuzz", "In Cricbuzz, open ICC Rankings > Men > Batting, scroll down to find the player ranked #10, and report their name and country."),
        ("Cricbuzz", "In Cricbuzz, open Archives or Series, scroll down to find an upcoming international tour, open it, and report two match dates."),
        ("Yahoo Finance", "In Yahoo Finance, search for 'AMZN', open its quote page, scroll down to 'Key Statistics', and report the Market Cap and P/E Ratio."),
        ("Yahoo Finance", "In Yahoo Finance, open Markets, scroll down to Commodities or Currencies, and report two listed ticker values."),
        ("Unit Converter", "In Unit Converter, open the category list, scroll down to find 'Fuel Consumption' or 'Pressure', open it, and report two available units."),
        ("Unit Converter", "In Unit Converter, open 'Data', scroll down the output units list to find 'Terabytes' or 'Bits', and convert 8 Gigabytes."),
        ("VLC", "In VLC > Settings, scroll through all categories to find 'Subtitles' and 'Extra settings', open Subtitles, and report two options."),
        ("Tripadvisor", "In Tripadvisor, search for 'Kyoto', open Things to Do, scroll down past the top 5 attractions, open one, and report its rating."),
        ("Airbnb", "In Airbnb, search for 'Lisbon', open Filters, scroll down through Amenities to find 'Kitchen' or 'Workspace', apply it, and report the updated count."),
        ("IMDb", "In IMDb, open Top 250 Movies, scroll down to find movie #15 or #20, open its title page, and report its director and runtime."),
        ("Google Earth", "In Google Earth, open Voyager, scroll through the featured story categories, open a Nature or Culture story, and report its title."),
        ("The Weather Channel", "In The Weather Channel, search for 'San Diego', scroll down the main forecast screen to Air Quality and Sun & Moon, and report sunrise and sunset times."),
        ("BBC News", "In BBC News, open an article in World news, scroll all the way down to 'Related Topics' at the bottom, and report two related tags."),
        ("Google News", "In Google News, open Following > Library or Topics, scroll through topic categories to find 'Environment' or 'Space', and open it."),
        ("Tasty", "In Tasty, search for 'chocolate cake', open a recipe, scroll all the way down to the final preparation step, and report that step."),
        ("Wikipedia", "In Wikipedia, open the article for 'Solar System', open the Table of Contents, scroll to 'Formation and evolution', and report the first sentence."),
        ("Wikipedia", "In Wikipedia, open 'Periodic table', scroll down to 'History', and report who is credited with the 1869 table."),
        ("Chrome", "Open Wikipedia's 'History of computing' article in Chrome, scroll down to the section on the 20th century, and report one landmark computer mentioned."),
        ("Contacts", "In Contacts, open Settings, scroll down to find 'Sort by' and 'Name format', and report the current Sort by option."),
        ("Files", "In Files, open Internal storage, scroll down to find the 'Pictures' or 'Download' folder, open it, and report how many items are inside."),
        ("Maps", "In Maps, search for 'Yosemite Valley', open its place card, scroll down to read the overview and popular times or highlights, and report two facts."),
        ("YouTube", "In YouTube, search for 'NASA James Webb', open a video, scroll down to the description box, expand it, and report the upload date and channel name."),
    ]
    for app, gtext in scroll_find_tasks:
        specs.append({
            "app": app,
            "goal": gtext,
            "difficulty": "moderate",
            "category": "scroll_find",
            "needs": [app],
            "routes": [f"Scroll the target list or page in {app}", f"Use {app}'s built-in search/section index if available"],
            "keypoints": [f"Navigated to the requested section in {app}", "Located the target item by scrolling", "Reported accurate visible details"],
        })

    # Parameterized scroll_find + info_lookup + search for under-covered apps.json apps
    app_queries = {
        "AccuWeather": ["Toronto", "Berlin", "Madrid", "Seoul", "Bangkok", "Melbourne", "Zurich", "Oslo"],
        "ESPN": ["Arsenal", "Real Madrid", "Los Angeles Lakers", "New York Yankees", "Kansas City Chiefs", "Liverpool"],
        "Play Books": ["Pride and Prejudice", "The Great Gatsby", "1984 George Orwell", "Dune Frank Herbert", "Sapiens", "Atomic Habits"],
        "Myntra": ["formal blazer", "track pants", "leather belt", "casual loafers", "cotton saree", "wrist watch"],
        "Snapseed": ["Tune Image", "Black & White", "Vintage", "Drama", "HDR Scape", "Vignette"],
        "Arts & Culture": ["Leonardo da Vinci", "Claude Monet", "Frida Kahlo", "Rembrandt", "Vermeer", "Michelangelo"],
        "Shazam": ["Hotel California", "Blinding Lights", "Imagine John Lennon", "Shape of You", "Rolling in the Deep", "Billie Jean"],
        "Habits": ["Morning Meditation", "Drink 2L Water", "No Sugar", "Practice Piano", "Write 500 Words", "10k Steps"],
        "Merriam-Webster": ["eloquent", "pragmatic", "ambiguous", "candid", "diligent", "fortuitous"],
        "Cricbuzz": ["Virat Kohli", "Pat Cummins", "Jasprit Bumrah", "Joe Root", "Kane Williamson", "Babar Azam"],
        "Yahoo Finance": ["GOOGL", "NVDA", "META", "NFLX", "BTC-USD", "EURUSD=X"],
        "Tripadvisor": ["Amsterdam", "Vienna", "Edinburgh", "Bangkok", "Istanbul", "Seoul"],
        "Airbnb": ["Barcelona", "Amsterdam", "Montreal", "Oslo", "Florence", "Vancouver"],
        "IMDb": ["The Godfather", "Pulp Fiction", "Schindler's List", "Forrest Gump", "Goodfellas", "Matrix"],
        "Google Earth": ["Angkor Wat", "Banff", "Santorini", "Serengeti", "Patagonia", "Alps"],
        "The Weather Channel": ["Toronto", "Berlin", "Osaka", "Melbourne", "Dublin", "Stockholm"],
    }
    for app, items in app_queries.items():
        for idx, item in enumerate(items):
            if app == "Habits":
                gtext = f"In Habits, create a habit named '{item}', inspect its empty statistics screen, switch back to the list, and archive or delete the habit you created."
                cat = "multi_step"
            elif app == "Snapseed":
                gtext = f"In Snapseed, open a device photo, select Tools > {item}, scroll through its adjustment sliders or presets, inspect the preview, and cancel without saving."
                cat = "scroll_find"
            elif app in ("AccuWeather", "The Weather Channel"):
                gtext = f"In {app}, search for '{item}', scroll down its forecast page to find the humidity, UV index, and wind speed, and report all three."
                cat = "scroll_find"
            elif app in ("Tripadvisor", "Airbnb"):
                gtext = f"In {app}, search for '{item}', scroll through the listings to open the 4th result, and report its title, rating, and price or category."
                cat = "scroll_find"
            elif app == "Yahoo Finance":
                gtext = f"In Yahoo Finance, search for '{item}', open the quote page, scroll down to read the 52-week range and volume, and report both."
                cat = "scroll_find"
            elif app == "Merriam-Webster":
                gtext = f"In Merriam-Webster, look up '{item}', scroll down to the synonyms and example sentences sections, and report one synonym and one example."
                cat = "scroll_find"
            else:
                gtext = f"Open {app}, search for '{item}', scroll through the details page to inspect its key sections, and report two specific facts shown."
                cat = "scroll_find"
            specs.append({
                "app": app,
                "goal": gtext,
                "difficulty": "moderate",
                "category": cat,
                "needs": [app],
            })

    # Additional scroll_find and settings_toggle across under-covered apps.json apps
    more_scroll_settings = [
        ("Settings", "settings_toggle", "Open Settings > Sound & vibration, toggle Charging sounds or Touch sounds, and report two sound options shown."),
        ("Settings", "settings_toggle", "Open Settings > Display, toggle Adaptive brightness, check Screen timeout, and return to Display."),
        ("Settings", "scroll_find", "Open Settings > Apps > See all apps, scroll down to find 'Merriam-Webster', open App info, and report its version or size."),
        ("Settings", "scroll_find", "Open Settings > Apps > See all apps, scroll down to find 'Snapseed', open App info, and check its notification permission status."),
        ("Clock", "settings_toggle", "Open Clock > Settings, toggle Timer vibration or inspect Silence after, and return to Timer."),
        ("Calendar", "settings_toggle", "Open Calendar > Settings > General, change Default event duration to 30 minutes or inspect it, and return to Schedule view."),
        ("Files", "scroll_find", "In Files, open Internal storage, scroll down to find the 'Android' or 'Documents' folder, open it, and report what appears."),
        ("Chrome", "settings_toggle", "Open Chrome > Settings > Theme, switch between Dark and Light, and return to the active tab."),
        ("Wikipedia", "scroll_find", "In Wikipedia, open 'Antarctica', open Table of Contents, scroll to 'Climate', and report one temperature fact."),
        ("Wikipedia", "scroll_find", "In Wikipedia, open 'Pacific Ocean', open Table of Contents, scroll to 'Geography', and report one stated measurement."),
        ("VLC", "scroll_find", "In VLC > More > Settings > Video, scroll to inspect Hardware acceleration and Orientation options, and report both values."),
        ("Speedtest", "scroll_find", "In Speedtest > Settings, scroll through distance and speed scale options, and report two visible settings."),
        ("Habits", "settings_toggle", "In Habits > Settings, toggle 'Reverse order of days' or 'Show question marks', and return to the main habit list."),
        ("Unit Converter", "scroll_find", "In Unit Converter, scroll down the category grid to open 'Energy' or 'Power', and convert 100 Joules or Watts."),
        ("Unit Converter", "scroll_find", "In Unit Converter, scroll down the category grid to open 'Angle' or 'Frequency', and convert 180 Degrees to Radians."),
        ("BBC News", "settings_toggle", "In BBC News > Settings, inspect Notification alerts or Autoplay video settings, and return to Top Stories."),
        ("Google News", "settings_toggle", "In Google News > Settings, inspect Mini cards or Video autoplay preferences, and return to Headlines."),
        ("Tasty", "scroll_find", "In Tasty, search for 'stir fry', open a recipe, scroll past ingredients to step 3 of preparation, and report step 3."),
        ("Contacts", "scroll_find", "In Contacts, open Settings, scroll down to inspect 'Phonetic name' or 'Sort by', and return to the contact list."),
        ("Calculator", "scroll_find", "In Calculator, compute 12*12, 13*13, and 14*14, open History, and scroll through the entries to report the oldest one."),
    ]
    for app, cat, gtext in more_scroll_settings:
        specs.append({
            "app": app,
            "goal": gtext,
            "difficulty": "moderate",
            "category": cat,
            "needs": [app],
            "routes": [f"Navigate to {app} target screen and scroll/toggle carefully"],
            "keypoints": [f"Completed {cat} action in {app}", "Reported accurate observed state"],
        })

    return specs


# ---------------------------------------------------------------------------
# Extra Bucket: index.json-only apps (when --index <path> is supplied)
# ---------------------------------------------------------------------------
def build_extra_goals(index_path, apps=None, existing_paths=None, seed=42, extra_seen=None):
    """Generate goals for usable `index.json`-only apps not already in `apps.json`."""
    idx_file = Path(index_path)
    if not idx_file.exists():
        raise FileNotFoundError(f"index.json not found: {idx_file}")

    rows = json.loads(idx_file.read_text("utf-8"))
    main_apps = apps if apps is not None else goals.load_apps()
    main_names = {a["app"] for a in main_apps}

    seen_norms, seen_ids = load_existing_dedupe(existing_paths)
    if extra_seen:
        for g in extra_seen:
            seen_norms.add(goals.norm(g["goal"]))
            seen_ids.add(g["id"])

    usable = [
        r for r in rows
        if r.get("ok") and r.get("usable_without_login") and r.get("name") and r["name"] not in main_names
    ]
    index_names = {r["name"] for r in usable} | BUILTIN_APPS

    specific = {
        "Perplexity": [
            ("simple", "search", "Open Perplexity as a guest without logging in, ask 'What causes auroras?', and report the summary answer and one cited source."),
            ("moderate", "info_lookup", "Open Perplexity without logging in, ask 'How far is Mars from Earth in kilometers?', and report the stated range."),
            ("moderate", "multi_step", "Open Perplexity as a guest, ask 'Name three moons of Jupiter', open one cited source link, and return to the answer."),
            ("hard", "cross_app", "Ask Perplexity without logging in for the height of Mount Fuji in meters, then convert it to feet in Chrome or Google search? Wait: use Unit Converter? No, stay with Chrome: open Wikipedia in Chrome to verify."),
            ("moderate", "popup_dialog", "Launch Perplexity, dismiss any welcome or prompt screens without logging in, ask 'Who invented the printing press?', and report the answer."),
            ("moderate", "info_lookup", "In Perplexity guest mode, ask 'What is the boiling point of water at 2,000 meters elevation?', and report the answer."),
            ("hard", "cross_app", "Ask Perplexity for the year the Suez Canal opened, then navigate to that month and year's anniversary in Calendar."),
            ("moderate", "scroll_find", "In Perplexity without logging in, ask 'Compare solar and wind energy advantages', scroll down to read the full response, and report two listed points."),
        ],
        "Simple notepad notes": [
            ("simple", "form_typing", "Open Simple notepad notes, create a note titled 'Shopping List' with 'Milk, Bread, Eggs', and save it."),
            ("moderate", "multi_step", "In Simple notepad notes, create two notes titled 'Idea 1' and 'Idea 2', search for 'Idea 2', and open it."),
            ("moderate", "scroll_find", "Open Simple notepad notes, inspect settings to check sort order or theme options, then return to the notes list."),
            ("moderate", "navigation_back", "In Simple notepad notes, create a note titled 'Temp Draft', save it, return to the list, reopen it, and delete the note you created."),
            ("hard", "cross_app", "Look up the capital of Finland in Chrome, then create a note in Simple notepad notes titled 'Finland' containing that capital."),
        ],
        "Zip Extractor - UnZIP & UnRAR": [
            ("simple", "popup_dialog", "Open Zip Extractor - UnZIP & UnRAR, handle any storage permission prompt, and browse the home categories."),
            ("moderate", "multi_step", "In Zip Extractor - UnZIP & UnRAR, open Internal Storage or Downloads, browse visible folders, and return to the main screen."),
            ("moderate", "scroll_find", "Open Zip Extractor - UnZIP & UnRAR settings or menu, scroll through available options, and report two visible settings."),
            ("moderate", "info_lookup", "Open Zip Extractor - UnZIP & UnRAR, inspect the Compressed/Archives section, and report whether any archive files are listed."),
        ],
        "AZIP Master: ZIP / RAR, Unzip": [
            ("simple", "popup_dialog", "Open AZIP Master: ZIP / RAR, Unzip, handle any onboarding or permission prompts, and inspect the main file categories."),
            ("moderate", "multi_step", "In AZIP Master: ZIP / RAR, Unzip, browse Downloads and Documents, and report whether any files appear."),
            ("moderate", "scroll_find", "Open AZIP Master: ZIP / RAR, Unzip settings, scroll through the menu, and report two options."),
        ],
        "Water Reminder": [
            ("simple", "popup_dialog", "Open Water Reminder, get past any setup or welcome screens, and log a glass of water."),
            ("moderate", "multi_step", "In Water Reminder, log 250 ml of water, inspect today's progress total, and open the history or chart tab."),
            ("moderate", "settings_toggle", "Open Water Reminder settings, inspect the daily goal and unit options (ml/oz), and report the current daily goal."),
        ],
        "Water Reminder - Remind Drink ": [
            ("simple", "popup_dialog", "Open Water Reminder - Remind Drink, complete or skip initial onboarding steps, and log one water intake entry."),
            ("moderate", "multi_step", "In Water Reminder - Remind Drink, inspect today's hydration progress and switch to the statistics or history tab."),
            ("moderate", "settings_toggle", "Open Water Reminder - Remind Drink settings, check the cup size or reminder interval options, and report two settings."),
        ],
        "QR & Barcode Scanner": [
            ("simple", "popup_dialog", "Open QR & Barcode Scanner, handle any camera permission dialog, and inspect the Scan, History, and Create tabs."),
            ("moderate", "form_typing", "In QR & Barcode Scanner, open the Create/Generate QR screen, create a plain-text QR code for 'Hello World', and verify it displays."),
            ("moderate", "settings_toggle", "Open QR & Barcode Scanner settings, inspect beep/vibrate options, toggle one preference, and return to the main screen."),
        ],
        "QR Scanner・Barcode Scanner App": [
            ("simple", "popup_dialog", "Open QR Scanner・Barcode Scanner App, handle any permission prompt, and browse its History and Create tabs."),
            ("moderate", "form_typing", "In QR Scanner・Barcode Scanner App, open QR generator/create mode, enter text 'Test123', and view the generated QR code."),
            ("moderate", "scroll_find", "Open QR Scanner・Barcode Scanner App settings, scroll through available options, and report two visible toggles."),
        ],
        "HERE WeGo": [
            ("moderate", "popup_dialog", "Open HERE WeGo, dismiss any onboarding or location prompts, search for 'Berlin Central Station', and open its place card."),
            ("moderate", "multi_step", "In HERE WeGo, search for 'Eiffel Tower', inspect its place details, and request transit or walking route previews without starting navigation."),
            ("moderate", "settings_toggle", "Open HERE WeGo settings, inspect distance units and map view options, and report two visible settings."),
            ("hard", "scroll_find", "In HERE WeGo, search for 'Tokyo Station', open its details, scroll through the place card, and report its address and category."),
        ],
        "AP News": [
            ("moderate", "popup_dialog", "Open AP News, dismiss any welcome or notification prompts, open the Top Stories feed, and report the first two headlines."),
            ("moderate", "scroll_find", "In AP News, scroll horizontally across topic sections to Science or Technology, open an article, and scroll to read it."),
            ("moderate", "search", "Search AP News for 'climate', open a matching article, and report its headline and publication date."),
            ("moderate", "navigation_back", "In AP News, open the World section, read the first article, return to sections, and open Business."),
        ],
        "Currency converter offline": [
            ("simple", "form_typing", "Open Currency converter offline, convert 100 USD to EUR, and report the converted amount."),
            ("moderate", "multi_step", "In Currency converter offline, convert 250 GBP to JPY, swap currencies, and report both values."),
            ("moderate", "scroll_find", "Open Currency converter offline, scroll through the currency list to select 'CHF' (Swiss Franc), and convert 50 CHF to USD."),
        ],
        "Money Tracker-Expense & Budget": [
            ("simple", "popup_dialog", "Open Money Tracker-Expense & Budget, dismiss any intro screens, and add an expense of 15 for 'Lunch'."),
            ("moderate", "multi_step", "In Money Tracker-Expense & Budget, add an expense of 20 for 'Groceries', inspect the summary chart or list, and report the total."),
            ("moderate", "settings_toggle", "Open Money Tracker-Expense & Budget settings, inspect currency display options, and return to the dashboard."),
        ],
        "Udemy": [
            ("moderate", "popup_dialog", "Open Udemy without logging in, browse Featured or Categories, and report two course titles."),
            ("moderate", "search", "Search Udemy as a guest for 'Python programming', open a course page, and report its instructor and rating."),
            ("moderate", "scroll_find", "In Udemy, search for 'SQL', open the first course, scroll down to Curriculum, and report the first two section titles."),
        ],
        "Booking.com": [
            ("moderate", "popup_dialog", "Open Booking.com without logging in, search for stays in 'Amsterdam', open the first property, and report its score and price."),
            ("hard", "scroll_find", "In Booking.com, search for 'Vienna', scroll down to open the 4th hotel listing, inspect its amenities, and report two amenities."),
        ],
        "Headspace": [
            ("moderate", "popup_dialog", "Open Headspace, dismiss or inspect any initial welcome screens without logging in, and report what guest content is visible."),
            ("moderate", "scroll_find", "In Headspace, browse any available Explore or Basics cards without logging in, and report two session titles if accessible."),
        ],
        "Prime Video": [
            ("moderate", "popup_dialog", "Open Prime Video, handle any intro prompts without logging in, browse the Free or Storefront catalog if shown, and report two titles."),
            ("moderate", "search", "In Prime Video, open Search if accessible without logging in, search for 'Fallout', and report what appears."),
        ],
        "Flipkart": [
            ("moderate", "popup_dialog", "Open Flipkart, skip any welcome or location prompts without logging in, search for 'wireless mouse', and report the first two prices."),
            ("hard", "scroll_find", "In Flipkart, search for 'stainless steel bottle', apply a price or brand filter, open a product page, and report its rating."),
        ],
        "Organic Maps": [
            ("moderate", "popup_dialog", "Open Organic Maps, dismiss any welcome prompt, search for 'Paris', and inspect the map view."),
            ("moderate", "scroll_find", "In Organic Maps, search for 'museum', open a result card, and report its displayed distance or category."),
        ],
        "Agoda": [
            ("moderate", "popup_dialog", "Open Agoda without logging in, search for hotels in 'Bangkok', open the first listing, and report its rating."),
            ("moderate", "scroll_find", "In Agoda, search for 'Singapore', scroll through results, and report the names of two listed hotels."),
        ],
        "Blinkit": [
            ("moderate", "popup_dialog", "Open Blinkit, skip or set a sample location if allowed without logging in, search for 'apples', and report two listed products."),
        ],
        "Netflix": [
            ("moderate", "popup_dialog", "Open Netflix, inspect the welcome screen without logging in, and report what options are visible."),
        ],
        "Reuters": [
            ("moderate", "popup_dialog", "Open Reuters, dismiss any initial banners, open World or Business news, and report the top two headlines."),
            ("moderate", "scroll_find", "In Reuters, search for 'semiconductors', open an article, scroll through it, and report its headline."),
        ],
        "OneNote": [
            ("moderate", "popup_dialog", "Open OneNote, dismiss any initial welcome screens without logging in, and report what tabs or options appear."),
        ],
        "Word": [
            ("moderate", "popup_dialog", "Open Word, skip any optional prompts without logging in, and report whether a blank document can be created locally."),
        ],
    }

    # Fix that Perplexity draft string so it doesn't contain '?' mid-sentence note
    for i, item in enumerate(specific["Perplexity"]):
        if "Chrome to verify" in item[2]:
            specific["Perplexity"][i] = (
                "hard",
                "cross_app",
                "Ask Perplexity without logging in for the height of Mount Fuji in meters, then open Wikipedia in Chrome to verify the figure.",
            )

    out = []
    # Emit priority apps first
    for app_name in UNDER_COVERED_INDEX_PRIORITY:
        if app_name not in index_names or app_name not in specific:
            continue
        for diff, cat, gtext in specific[app_name]:
            needs = [app_name, "Chrome"] if "Chrome" in gtext else ([app_name, "Calendar"] if "Calendar" in gtext else [app_name])
            g = _make_goal(
                app=app_name,
                goal_text=gtext,
                difficulty=diff,
                category=cat,
                bucket="under_covered_and_scroll_find",
                app_names=index_names,
                seen_norms=seen_norms,
                seen_ids=seen_ids,
                needs=needs,
            )
            if g is not None:
                out.append(g)

    # Category-driven fallback for remaining usable index.json-only apps
    cat_templates = {
        "news": [
            ("moderate", "popup_dialog", "Open {app}, dismiss any first-run consent or notification prompts, open the top story, and report its headline."),
            ("moderate", "scroll_find", "In {app}, scroll through the main news feed to find the 5th headline, open it, and report the title and date."),
            ("moderate", "search", "Search {app} for 'technology', open a matching article, and report its headline."),
        ],
        "maps": [
            ("moderate", "popup_dialog", "Open {app}, dismiss any onboarding or location prompts, search for 'London', and inspect the place details."),
            ("moderate", "scroll_find", "In {app}, search for 'central station', open a result card, and report two details shown."),
        ],
        "finance": [
            ("moderate", "popup_dialog", "Open {app}, dismiss any initial banners without logging in, browse the market or overview tab, and report two visible values."),
            ("moderate", "scroll_find", "Open {app} settings or main dashboard, scroll down to inspect available sections, and report two labels."),
        ],
        "tools": [
            ("moderate", "popup_dialog", "Open {app}, handle any first-run or permission prompts, explore the main tool screen, and report two available features."),
            ("moderate", "settings_toggle", "Open {app} settings, scroll through the options, and report two visible settings without changing forbidden ones."),
        ],
        "education": [
            ("moderate", "popup_dialog", "Open {app}, skip any welcome prompts without logging in, browse featured topics, and report two visible items."),
            ("moderate", "search", "In {app}, search or browse for 'physics', open an item, and report its title."),
        ],
        "weather": [
            ("moderate", "popup_dialog", "Open {app}, dismiss any consent or location prompts, search for 'Chicago', and report the current temperature."),
            ("moderate", "scroll_find", "In {app}, search for 'Tokyo', scroll through the daily and hourly forecast sections, and report tomorrow's forecast."),
        ],
        "shopping": [
            ("moderate", "popup_dialog", "Open {app}, dismiss any welcome prompts without logging in, search for 'desk lamp', and report two listed prices."),
            ("moderate", "scroll_find", "In {app}, browse a category, scroll down to the 4th product card, open it, and report its title."),
        ],
        "food": [
            ("moderate", "popup_dialog", "Open {app}, skip any intro or location prompts without logging in, search for 'pasta', and report two results."),
        ],
        "travel": [
            ("moderate", "popup_dialog", "Open {app}, dismiss any welcome prompts without logging in, search for 'Rome', and report two listed options."),
        ],
        "photo": [
            ("moderate", "popup_dialog", "Open {app}, handle any storage or camera permission prompts, inspect the main editing tools, and report two tool names."),
        ],
        "reference": [
            ("moderate", "popup_dialog", "Open {app}, dismiss any welcome screens, search for 'astronomy' or open a featured item, and report the title."),
        ],
        "notes": [
            ("moderate", "popup_dialog", "Open {app}, get past any onboarding dialogs, inspect the main list or create a note if allowed without logging in, and report what appears."),
        ],
        "office": [
            ("moderate", "popup_dialog", "Open {app}, dismiss any first-run prompts without logging in, browse the main screen, and report two visible options."),
        ],
        "health": [
            ("moderate", "popup_dialog", "Open {app}, skip any onboarding questions without logging in, inspect the main screen, and report two visible features."),
        ],
        "video": [
            ("moderate", "popup_dialog", "Open {app}, handle any initial prompts without logging in, browse available categories, and report two listed titles."),
        ],
        "music": [
            ("moderate", "popup_dialog", "Open {app}, dismiss any welcome prompts without logging in, browse available tabs, and report two visible sections."),
        ],
        "podcasts": [
            ("moderate", "popup_dialog", "Open {app}, skip any onboarding banners without logging in, search for 'science', and report two podcast titles."),
        ],
        "files": [
            ("moderate", "popup_dialog", "Open {app}, handle any storage permissions, browse Downloads, and report whether any files appear."),
        ],
        "browser": [
            ("moderate", "popup_dialog", "Open {app}, dismiss any first-run prompts, visit example.com, and report the main heading."),
            ("moderate", "multi_step", "In {app}, open wikipedia.org, search for 'Saturn', and report the first sentence."),
        ],
        "AI assistant": [
            ("moderate", "popup_dialog", "Open {app}, dismiss any initial banners without logging in, ask 'What is photosynthesis?', and report the answer if guest access works."),
        ],
        "sports": [
            ("moderate", "popup_dialog", "Open {app}, skip any welcome prompts, inspect live or recent scores, and report two listed matches."),
        ],
    }

    rng = random.Random(seed)
    others = [r for r in usable if r["name"] not in specific]
    rng.shuffle(others)
    for r in others:
        app_name = r["name"]
        cat_key = r.get("category") or "tools"
        tmpls = cat_templates.get(cat_key, cat_templates["tools"])
        for diff, cat, tmpl in tmpls:
            g = _make_goal(
                app=app_name,
                goal_text=tmpl.format(app=app_name),
                difficulty=diff,
                category=cat,
                bucket="under_covered_and_scroll_find",
                app_names=index_names,
                seen_norms=seen_norms,
                seen_ids=seen_ids,
                needs=[app_name],
            )
            if g is not None:
                out.append(g)

    return out


# ---------------------------------------------------------------------------
# Public API & Summary
# ---------------------------------------------------------------------------
def summarize(main_goals, extra_goals=None):
    by_bucket = Counter(g.get("bucket", "unknown") for g in main_goals)
    by_diff = Counter(g["difficulty"] for g in main_goals)
    by_cat = Counter(g["category"] for g in main_goals)
    by_app = Counter(g["app"] for g in main_goals)
    unsafe_main = sum(1 for g in main_goals if goals.unsafe(g["goal"]) is not None)
    summary = {
        "main_total": len(main_goals),
        "by_bucket": {b: by_bucket.get(b, 0) for b in BUCKETS},
        "by_difficulty": dict(sorted(by_diff.items())),
        "by_category": dict(sorted(by_cat.items())),
        "unique_apps": len(by_app),
        "by_app": dict(sorted(by_app.items())),
        "unsafe_count": unsafe_main,
        "infeasible_count": sum(1 for g in main_goals if g.get("infeasible")),
    }
    if extra_goals is not None:
        summary["extra_total"] = len(extra_goals)
        summary["extra_unique_apps"] = len({g["app"] for g in extra_goals})
        summary["extra_unsafe_count"] = sum(1 for g in extra_goals if goals.unsafe(g["goal"]) is not None)
    return summary


def build_round(apps=None, existing_paths=None, seed=42, index_path=None):
    """Build all 6 Q2 curriculum buckets offline with zero API calls.

    Returns dict: {"goals": [...], "extra_goals": [...], "summary": {...}}.
    """
    app_list = apps if apps is not None else goals.load_apps()
    app_names = {a["app"] for a in app_list}
    seen_norms, seen_ids = load_existing_dedupe(existing_paths)

    main_goals = []
    bucket_builders = (
        ("infeasible", _specs_infeasible),
        ("horizontal_nav_notifications", _specs_horizontal_nav_notifications),
        ("onboarding_recovery", _specs_onboarding_recovery),
        ("cross_app_chains", _specs_cross_app_chains),
        ("laptop_signed_in", _specs_laptop_signed_in),
        ("under_covered_and_scroll_find", _specs_under_covered_and_scroll_find),
    )
    for bucket_name, builder in bucket_builders:
        _emit_batch(main_goals, builder(), bucket_name, app_names, seen_norms, seen_ids)

    extra_goals = []
    if index_path is not None:
        extra_goals = build_extra_goals(
            index_path=index_path,
            apps=app_list,
            existing_paths=existing_paths,
            seed=seed,
            extra_seen=main_goals,
        )

    return {
        "goals": main_goals,
        "extra_goals": extra_goals,
        "summary": summarize(main_goals, extra_goals if index_path is not None else None),
    }


def _write_jsonl(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write generated goals JSONL files")
    mode.add_argument("--dry-run", action="store_true", help="preview counts without writing files (default)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output path for apps.json goals JSONL")
    ap.add_argument("--index", default=None, help="optional index.json path to also generate index-only app goals")
    ap.add_argument("--extra-out", default=str(DEFAULT_EXTRA_OUT), help="output path for index.json extra goals JSONL")
    ap.add_argument("--seed", type=int, default=42, help="deterministic RNG seed")
    ap.add_argument("--summary-out", default=None, help="optional JSON path to save summary metrics")
    args = ap.parse_args(argv)

    result = build_round(seed=args.seed, index_path=args.index)
    summary = result["summary"]

    if args.write and not args.dry_run:
        _write_jsonl(args.out, result["goals"])
        if args.index is not None:
            _write_jsonl(args.extra_out, result["extra_goals"])
    if args.summary_out:
        sp = Path(args.summary_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2), "utf-8")

    action = "Wrote" if (args.write and not args.dry_run) else "Dry-run"
    print(f"{action}: {summary['main_total']} main goals across {summary['unique_apps']} apps "
          f"(unsafe={summary['unsafe_count']}, infeasible={summary['infeasible_count']})")
    for b, cnt in summary["by_bucket"].items():
        print(f"  - {b}: {cnt}")
    if args.index is not None:
        print(f"{action} extra: {summary.get('extra_total', 0)} goals across "
              f"{summary.get('extra_unique_apps', 0)} index-only apps "
              f"(unsafe={summary.get('extra_unsafe_count', 0)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
