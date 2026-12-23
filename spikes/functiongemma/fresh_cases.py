"""Second test set: commands worded unlike the gen_data.py templates.

The bench commands in spikes/agent/bench_agent.py are close to the
templates. These use other verbs, word order, colloquial forms, numbers
in other places and objects outside the 20 trained labels. check_overlap()
confirms none of them occurs in the training data. Same format as
bench_agent.CASES: (command, [(tool, {arg: allowed values})]).
"""
F, B, L, R = {"forward"}, {"backward"}, {"left"}, {"right"}

FRESH = [
    # walk
    ("Marschier mal ein Stückchen nach vorn.", [("walk", {"direction": F})]),
    ("Komm zu mir.", [("come_here", {})]),          # walk forward until round 4, come_here since round 5
    ("Zwei Schritte vorwärts, bitte.", [("walk", {"direction": F, "steps": {2}})]),
    ("Fünf Schritte geradeaus marschieren!", [("walk", {"direction": F, "steps": {5}})]),
    ("Beweg dich vier Schritte nach vorn.", [("walk", {"direction": F, "steps": {4}})]),
    ("Tritt einen Schritt zurück.", [("walk", {"direction": B, "steps": {1}})]),
    ("Weg da, geh nach hinten!", [("walk", {"direction": B})]),
    ("Zurück mit dir, drei Schritte.", [("walk", {"direction": B, "steps": {3}})]),
    ("Fahr ein bisschen rückwärts.", [("walk", {"direction": B})]),
    ("Ähm, lauf mal so zwei Schritte nach vorne.", [("walk", {"direction": F, "steps": {2}})]),
    # turn
    ("Nach links drehen.", [("turn", {"direction": L})]),
    ("Drei Schritte rechtsrum drehen.", [("turn", {"direction": R, "steps": {3}})]),
    ("Wende nach rechts.", [("turn", {"direction": R})]),
    ("Dreh dich ein wenig nach links.", [("turn", {"direction": L})]),
    ("Kannst du dich linksherum drehen?", [("turn", {"direction": L})]),
    ("Dreh dich um.", [("turn", {})]),
    ("Rechts abbiegen.", [("turn", {"direction": R})]),
    # actions
    ("Mach Sitz.", [("do_action", {"name": {"sit"}})]),
    ("Leg dich hin.", [("do_action", {"name": {"sit"}})]),
    ("Hoch mit dir, aufstehen!", [("do_action", {"name": {"stand"}})]),
    ("Stell dich auf deine Beine.", [("do_action", {"name": {"stand"}})]),
    ("Begrüße unseren Gast.", [("do_action", {"name": {"wave"}})]),
    ("Sag Tschüss mit dem Bein.", [("do_action", {"name": {"wave"}})]),
    ("Zeig mal, wie stark du bist.", [("do_action", {"name": {"push up"}})]),
    ("Ein paar Liegestützen, los!", [("do_action", {"name": {"push up"}})]),
    ("Leg einen Tanz hin.", [("do_action", {"name": {"dance"}})]),
    ("Zeig uns deine Moves.", [("do_action", {"name": {"dance"}})]),
    ("Guck mal zur Decke.", [("do_action", {"name": {"look up"}})]),
    ("Schau auf den Boden.", [("do_action", {"name": {"look down"}})]),
    ("Blick mal nach rechts rüber.", [("do_action", {"name": {"look right"}})]),
    # stop
    ("Halt stopp, nicht weiter!", [("stop", {})]),
    ("Sofort aufhören!", [("stop", {})]),
    ("Keine Bewegung mehr.", [("stop", {})]),
    # look / distance
    ("Was ist da vor dir?", [("look", {})]),
    ("Siehst du irgendwas Interessantes?", [("look", {})]),
    ("Ist jemand im Raum?", [("look", {})]),
    ("Wie viel Platz hast du nach vorne?", [("distance", {})]),
    ("Kommst du da vorne durch oder ist was im Weg?", [("distance", {})]),
    ("Miss mal die Entfernung zur Wand.", [("distance", {})]),
    # search, also objects outside the 20 trained labels
    ("Wo ist die Katze hin?", [("search", {"label": {"cat"}})]),
    ("Halt Ausschau nach einem Menschen.", [("search", {"label": {"person"}})]),
    ("Kannst du meinen Hund finden?", [("search", {"label": {"dog"}})]),
    ("Such mal das Handy.", [("search", {"label": {"cell phone", "phone"}})]),
    ("Find die Fernbedienung.", [("search", {"label": {"remote"}})]),
    ("Such nach einer Banane.", [("search", {"label": {"banana"}})]),
    # two in one
    ("Dreh dich nach links und lauf dann zwei Schritte.", [("turn", {"direction": L}),
                                                          ("walk", {"direction": F, "steps": {2}})]),
    ("Erst hinsetzen, dann winken.", [("do_action", {"name": {"sit"}}), ("do_action", {"name": {"wave"}})]),
    # no tool
    ("Was ist deine Lieblingsfarbe?", []),
    ("Bist du müde?", []),
    ("Wer hat dich gebaut?", []),
]

# Written after the first round, before the data was widened for the second.
# FRESH guided what was widened (its failures were looked at), so it is no
# longer a clean test set for round two; FRESH2 is.
FRESH2 = [
    ("Na los, ab nach vorne!", [("walk", {"direction": F})]),
    ("Geh ein paar Schritte weiter.", [("walk", {"direction": F})]),
    ("Krabbel drei Schritte auf mich zu.", [("walk", {"direction": F, "steps": {3}})]),
    ("Einen Schritt nach vorne machen.", [("walk", {"direction": F, "steps": {1}})]),
    ("Rückwärtsgang, zwei Schritte!", [("walk", {"direction": B, "steps": {2}})]),
    ("Geh mal weg von der Wand.", [("walk", {"direction": B})]),
    ("Schwenk nach links.", [("turn", {"direction": L})]),
    ("Dreh dich vier Mal nach rechts.", [("turn", {"direction": R, "steps": {4}})]),
    ("Mach eine Linkskurve.", [("turn", {"direction": L})]),
    ("Richtung rechts drehen, bitte.", [("turn", {"direction": R})]),
    ("Ruh dich aus.", [("do_action", {"name": {"sit"}})]),
    ("Runter mit dir.", [("do_action", {"name": {"sit"}})]),
    ("Richte dich auf.", [("do_action", {"name": {"stand"}})]),
    ("Sag Hallo zu Oma.", [("do_action", {"name": {"wave"}})]),
    ("Verabschiede dich.", [("do_action", {"name": {"wave"}})]),
    ("Mach mal Sport.", [("do_action", {"name": {"push up"}})]),
    ("Zeig uns einen Tanz.", [("do_action", {"name": {"dance"}})]),
    ("Kopf hoch!", [("do_action", {"name": {"look up"}})]),
    ("Guck mal runter.", [("do_action", {"name": {"look down"}})]),
    ("Warte!", [("stop", {})]),
    ("Nicht bewegen!", [("stop", {})]),
    ("Schluss jetzt.", [("stop", {})]),
    ("Wer ist da?", [("look", {})]),
    ("Erzähl mir, was du vor dir hast.", [("look", {})]),
    ("Ist der Weg frei?", [("distance", {})]),
    ("Wie nah bist du an der Wand?", [("distance", {})]),
    ("Hast du meine Tasse gesehen?", [("search", {"label": {"cup"}})]),
    ("Wo steckt der Hund?", [("search", {"label": {"dog"}})]),
    ("Such den Regenschirm.", [("search", {"label": {"umbrella"}})]),
    ("Finde den Apfel.", [("search", {"label": {"apple"}})]),
    ("Geh zwei Schritte zurück und setz dich dann.", [("walk", {"direction": B, "steps": {2}}),
                                                      ("do_action", {"name": {"sit"}})]),
    ("Wie alt bist du?", []),
    ("Magst du Musik?", []),
    ("Was ist ein Roboter?", []),
]


# Mission tools (round 5), written before its data and never used to shape
# it. The last rows must keep their old tools: missions must not swallow
# turns, dances, quick searches and chat.
FRESH3 = [
    ("Verschaff dir mal einen Überblick.", [("scan_surroundings", {})]),
    ("Guck dich ein bisschen in der Gegend um.", [("scan_surroundings", {})]),
    ("Was gibt's hier so alles? Dreh dich mal und erzähl.", [("scan_surroundings", {})]),
    ("Stöber mal im ganzen Zimmer nach der Katze.", [("search_object", {"label": {"cat"}})]),
    ("Such die ganze Bude nach dem Hund ab.", [("search_object", {"label": {"dog"}})]),
    ("Mach mal einen Kontrollgang.", [("patrol", {})]),
    ("Streif ein bisschen durchs Zimmer.", [("patrol", {})]),
    ("Zieh eine Runde durch den Raum.", [("patrol", {})]),
    ("Bleib mir auf den Fersen.", [("follow", {})]),
    ("Häng dich an die Katze dran.", [("follow", {"label": {"cat"}})]),
    ("Geh hinter mir her.", [("follow", {})]),
    ("Na komm, hierher!", [("come_here", {})]),
    ("Komm doch mal rüber.", [("come_here", {})]),
    ("Find heraus, wie weit ein Schritt von dir geht.", [("calibrate_step", {})]),
    ("Stell deine Schrittweite neu ein.", [("calibrate_step", {})]),
    ("Erforsch mal dieses Zimmer.", [("explore_room", {})]),
    ("Nimm den Raum hier einmal komplett auf.", [("explore_room", {})]),
    ("Erkunde jetzt das Schlafzimmer.", [("explore_room", {"name": {"schlafzimmer"}})]),
    ("Schau dir mal die komplette Wohnung an.", [("explore_home", {})]),
    ("Kartier jedes Zimmer hier.", [("explore_home", {})]),
    ("Ab mit dir ins Bad.", [("go_to_room", {"name": {"bad"}})]),
    ("Kannst du rüber in die Küche laufen?", [("go_to_room", {"name": {"küche"}})]),
    ("Begib dich ins Wohnzimmer.", [("go_to_room", {"name": {"wohnzimmer"}})]),
    ("Wir stehen hier im Flur.", [("name_room", {"name": {"flur"}})]),
    ("Dieses Zimmer nennen wir Büro.", [("name_room", {"name": {"büro"}})]),
    ("Merk dir, hier ist das Kinderzimmer.", [("name_room", {"name": {"kinderzimmer"}})]),
    ("Welche Zimmer hast du dir gemerkt?", [("list_rooms", {})]),
    ("Wo genau bist du jetzt?", [("list_rooms", {})]),
    ("Vergiss die Mission.", [("cancel_mission", {})]),
    ("Du kannst aufhören, mir hinterherzulaufen.", [("cancel_mission", {})]),
    # old tools, must stay
    ("Tanz mal eine Runde für uns.", [("do_action", {"name": {"dance"}})]),
    ("Dreh dich einmal nach links.", [("turn", {"direction": L})]),
    ("Such die Fernbedienung.", [("search", {"label": {"remote"}})]),
    ("Was siehst du da?", [("look", {})]),
    ("Lauf zwei Schritte auf mich zu.", [("walk", {"direction": F, "steps": {2}})]),
    ("Ich finde dich echt toll.", []),
    ("Wie viele Zimmer hat eine Wohnung?", []),
]


# Information tools (de-round6): written before the templates, held out.
# Expressions without spaces: evaluate.py compares them without spaces.
INFO_DE = [
    ("Was ist sieben mal acht?", [("calculate", {"expression": {"7*8"}})]),
    ("Wie viel ist 125 plus 37?", [("calculate", {"expression": {"125+37"}})]),
    ("Rechne mal neunzig geteilt durch drei.", [("calculate", {"expression": {"90/3"}})]),
    ("Was ergibt zwölf minus zwanzig?", [("calculate", {"expression": {"12-20"}})]),
    ("Kannst du mir sagen, was vierzehn mal fünfzehn ist?", [("calculate", {"expression": {"14*15"}})]),
    ("Wie viel ist die Hälfte von achtzig?", [("calculate", {"expression": {"80/2"}})]),
    ("Was ist drei plus vier mal zwei?", [("calculate", {"expression": {"3+4*2"}})]),
    ("Sechs hoch drei, wie viel ist das?", [("calculate", {"expression": {"6^3"}})]),
    ("Was macht 1000 weniger 1?", [("calculate", {"expression": {"1000-1"}})]),
    ("Rechne bitte zweiundvierzig durch sieben.", [("calculate", {"expression": {"42/7"}})]),
    ("Hast du mal die Uhrzeit für mich?", [("current_time", {"what": {"time"}})]),
    ("Wie spät haben wir es gerade?", [("current_time", {"what": {"time"}})]),
    ("Kannst du auf die Uhr schauen?", [("current_time", {"what": {"time"}})]),
    ("Weißt du, welches Datum heute ist?", [("current_time", {"what": {"date"}})]),
    ("Welcher Wochentag ist heute eigentlich?", [("current_time", {"what": {"date"}})]),
    ("Den Wievielten haben wir?", [("current_time", {"what": {"date"}})]),
    ("Wie ist das Wetter da draußen?", [("weather", {"day": {"today"}})]),
    ("Soll ich einen Schirm mitnehmen?", [("weather", {"day": {"today"}})]),
    ("Wird es heute sonnig?", [("weather", {"day": {"today"}})]),
    ("Wie kalt ist es gerade draußen?", [("weather", {"day": {"today"}})]),
    ("Wie wird das Wetter am morgigen Tag?", [("weather", {"day": {"tomorrow"}})]),
    ("Regnet es morgen früh?", [("weather", {"day": {"tomorrow"}})]),
    ("Brauche ich morgen eine warme Jacke?", [("weather", {"day": {"tomorrow"}})]),
    # still no tools
    ("Was ist der Sinn des Lebens?", []),
    ("Wie alt bist du?", []),
]
# de-round7: written after the de-round6 misses, before training round 7,
# without looking at the round 7 templates' wording; the number to compare
# for the round 7 changes (refusals, where-questions, stop/cancel, info).
FRESH4 = [
    ("Kannst du mir die Fernsehzeitung holen?", []),
    ("Räum bitte die Spülmaschine aus.", []),
    ("Mach mal die Rollläden runter.", []),
    ("Schäl mir einen Apfel.", []),
    ("Wie viele Stockwerke hat ein Hochhaus?", []),
    ("Wer hat den Fußball erfunden?", []),
    ("Wo hat sich die Katze verkrochen?", [("search", {"label": {"cat"}})]),
    ("Ich weiß nicht, wo mein Rucksack ist.", [("search", {"label": {"backpack"}})]),
    ("Irgendwo muss doch der Ball sein.", [("search", {"label": {"ball", "sports ball"}})]),
    ("Moment mal, nicht so schnell!", [("stop", {})]),
    ("Bleib mal kurz stehen.", [("stop", {})]),
    ("Jetzt reicht's aber.", [("stop", {})]),
    ("Das Hinterherlaufen kannst du dir sparen.", [("cancel_mission", {})]),
    ("Such nicht mehr weiter.", [("cancel_mission", {})]),
    ("Lauf einfach hinter mir her.", [("follow", {})]),
    ("Dreh dich ein Stück Richtung Fenster nach rechts.", [("turn", {"direction": R})]),
    ("Krabbel ein paar Schritte rückwärts.", [("walk", {"direction": B})]),
    ("Mach ein paar Turnübungen.", [("do_action", {"name": {"push up"}})]),
    ("Zeig uns mal einen kleinen Tanz.", [("do_action", {"name": {"dance"}})]),
    ("Guck dich mal im Zimmer um und sag, was da steht.", [("scan_surroundings", {})]),
    ("Was ist neunzehn weniger als fünfzig?", [("calculate", {"expression": {"50-19"}})]),
    ("Zieh mal sieben von dreißig ab.", [("calculate", {"expression": {"30-7"}})]),
    ("Teile hundert durch vier.", [("calculate", {"expression": {"100/4"}})]),
    ("Wie viel Uhr zeigt deine Uhr?", [("current_time", {"what": {"time"}})]),
    ("Welches Datum steht heute im Kalender?", [("current_time", {"what": {"date"}})]),
    ("Gibt's morgen Sonne?", [("weather", {"day": {"tomorrow"}})]),
    ("Wie wird morgen das Wetter in der Früh?", [("weather", {"day": {"tomorrow"}})]),
    ("Ist es heute windig draußen?", [("weather", {"day": {"today"}})]),
]


# de-round9: written before that round's data, never used to shape it. Half of
# it must do nothing: the small-vocabulary model of 2026-12-23 sat down for
# "Mach mal die Rollläden runter." and took "auf mich zu" for backward.
FRESH5 = [
    ("Stell bitte den Wecker auf sieben Uhr.", []),
    ("Zieh die Gardinen zu.", []),
    ("Pump mal das Fahrrad auf.", []),
    ("Kannst du den Backofen vorheizen?", []),
    ("Dreh mal den Wasserhahn zu.", []),
    ("Lass das Garagentor runter.", []),
    ("Setz bitte Teewasser auf.", []),
    ("Häng das Handtuch auf.", []),
    ("Mach den Staubsauger an.", []),
    ("Geh mal ans Telefon.", []),
    ("Stell die Stühle hoch.", []),
    ("Pack meinen Koffer.", []),
    ("Wie viele Saiten hat eine Gitarre?", []),
    ("Wer hat die Mona Lisa gemalt?", []),
    ("Warum schnurren Katzen?", []),
    ("Was kostet ein Kilo Kartoffeln?", []),
    ("Mir ist langweilig.", []),
    ("Heute war ein anstrengender Tag.", []),
    ("Das Essen war lecker.", []),
    ("Ich gehe jetzt schlafen.", []),
    # must still work next to them
    ("Mach dich mal klein und setz dich.", [("do_action", {"name": {"sit"}})]),
    ("Hoch mit dir, aufstehen!", [("do_action", {"name": {"stand"}})]),
    ("Winke mal in die Kamera.", [("do_action", {"name": {"wave"}})]),
    ("Geh zwei Schritte in meine Richtung.", [("walk", {"direction": F, "steps": {2}})]),
    ("Krabbel vier Schritte zu mir hin.", [("walk", {"direction": F, "steps": {4}})]),
    ("Lauf drei Schritte weg von mir.", [("walk", {"direction": B, "steps": {3}})]),
    ("Dreh dich zweimal nach links.", [("turn", {"direction": L, "steps": {2}})]),
    ("Dreh dich rechts herum und geh einen Schritt vor.",
     [("turn", {"direction": R}), ("walk", {"direction": F, "steps": {1}})]),
    ("Halt sofort an!", [("stop", {})]),
    ("Du musst nicht weiter danach suchen.", [("cancel_mission", {})]),
    ("Such die Schere.", [("search", {"label": {"scissors"}})]),
    ("Wo liegt denn mein Buch?", [("search", {"label": {"book"}})]),
    ("Wie weit ist die Wand vor dir weg?", [("distance", {})]),
    ("Was siehst du gerade vor dir?", [("look", {})]),
    ("Wie viel ist sechs mal sieben?", [("calculate", {"expression": {"6*7"}})]),
    ("Brauche ich heute einen Schirm?", [("weather", {"day": {"today"}})]),
]


# bench cases whose meaning the information tools change (with --info)
INFO_REMAP = {"Wie spät ist es?": [("current_time", {"what": {"time"}})]}


def check_overlap(path):
    """Commands of FRESH/FRESH2 that occur in the training data, also behind
    a wake word or filler (should be none)."""
    import json
    from gen_data import norm, strip_wrapping
    seen = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            for m in json.loads(line)["messages"]:
                if m["role"] == "user":
                    seen.add(norm(m["content"]))
                    seen.add(norm(strip_wrapping(m["content"])))
    return [text for text, _ in FRESH + FRESH2 + FRESH3 + INFO_DE + FRESH4 + FRESH5 if norm(text) in seen]


if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "work", "data.jsonl")
    hits = check_overlap(path)
    print(len(FRESH), "+", len(FRESH2), "+", len(FRESH3), "cases, overlap with %s:" % path, hits,
          "of them FRESH2:", [t for t in hits if t in {x for x, _ in FRESH2}])
