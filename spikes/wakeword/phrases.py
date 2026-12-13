"""Texts for the synthetic clips: the wake word, words that sound like it,
and everyday German without it. Confusables are the ones the Vosk grammar
turned into "roboter" on real recordings (results/vosk-grammar.json)."""

POSITIVE = ["Roboter", "Roboter!", "Roboter?", "Roboter.", "Hey Roboter", "Hallo Roboter", "Okay Roboter",
            "Roboter,", "He, Roboter!", "Na, Roboter"]

# sound alike: must not wake
CONFUSABLE = ["Robotik", "Rotor", "Rohbau", "Rote Beete", "Protokoll", "Roberta", "Robert", "Roberto",
              "Arbeiter", "Motor", "Moderator", "Robbe", "Oberteil", "Brot holen", "Opa", "Kopfhörer",
              "Rohboden", "Rollator", "Robin", "Robe", "Probe", "Oktober", "Romeo", "Roter Peter",
              "Lobe dir", "Rubbel", "Bote", "Boder", "Kater", "Router", "Rotkohl", "Rotwein", "Notar",
              "Operator", "Roberts", "Robusta", "Rodeo", "Rodeln", "Fotobuch"]

# everyday sentences, many with the robot's command words but no wake word
CHATTER = ["Setz dich doch mal hin.", "Steh auf, wir gehen.", "Kannst du mal nach links schauen?",
           "Lauf nicht so schnell.", "Stopp, nicht so schnell.", "Wie spät ist es eigentlich?",
           "Wie wird das Wetter morgen?", "Komm her, das Essen ist fertig.", "Folge mir in die Küche.",
           "Such mal die Fernbedienung.", "Was siehst du da draußen?", "Dreh dich mal um.",
           "Geh zurück ins Wohnzimmer.", "Wie viel ist sieben mal acht?", "Schau mal nach oben.",
           "Ich gehe jetzt einkaufen.", "Hast du die Katze gefüttert?", "Mach mal das Licht aus.",
           "Der Kaffee ist kalt geworden.", "Morgen fahren wir zu Oma.", "Wo ist mein Schlüssel?",
           "Das Programm fängt gleich an.", "Kannst du mir das Brot geben?", "Heute war ein langer Tag.",
           "Die Kinder schlafen schon.", "Ruf mich an, wenn du da bist.", "Wir brauchen noch Milch.",
           "Der Motor macht komische Geräusche.", "Im Oktober haben wir Urlaub.", "Robert kommt später."]

# a few command sentences for the held-out test set only
CHATTER_TEST = ["Winke mal.", "Komm mal her.", "Leg dich hin.", "Wo bist du?", "Mach weiter so."]
