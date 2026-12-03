Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 1 items.

=== ITEM id=1ede8ca5dcf27f60 ===
Gold sentences and facts:
Sentence 0: In Greek mythology, Epigoni (; from , meaning "offspring") are the sons of the Argive heroes who had fought and been killed in the first Theban war, the subject of the "Thebaid", in which Polynices and six allies (the Seven Against Thebes) attacked Thebes because Polynices' brother, Eteocles, refused to give up the throne as promised. The second Theban war, also called the war of the Epigoni, occurred ten years later, when the Epigoni, wishing to avenge the death of their fathers, attacked Thebes.
  Fact 0.0: Epigoni are figures in Greek mythology.
  Fact 0.1: Epigoni means offspring.
  Fact 0.2: The Epigoni are the sons of the Argive heroes.
  Fact 0.3: The Argive heroes fought in the first Theban war and were killed in it.
  Fact 0.4: The first Theban war is the subject of the "Thebaid".
  Fact 0.5: Polynices and six allies, the Seven Against Thebes, attacked Thebes.
  Fact 0.6: Polynices attacked Thebes because his brother Eteocles refused to give up the throne as promised.
  Fact 0.7: The second Theban war, also called the war of the Epigoni, occurred ten years after the first.
  Fact 0.8: In the second Theban war, the Epigoni attacked Thebes.
  Fact 0.9: The Epigoni wished to avenge the death of their fathers.
Sentence 1: Aegialeus was identified as one of the Epigoni, who avenged their fathers' disastrous attack on the city of Thebes by retaking the city, by both Pausanias and Hellanikos. While his father was the only one of the Seven Against Thebes who did not die in the battle, Aegialeus was the only one of the leaders of the Epigoni who was killed when they retook the city. Laodamas, the son of Eteocles, killed him at Glisas, and he was buried at Pagae in Megaris. Adrastus died of grief after his son's death, and Diomedes, Adrastus' grandson by his daughter Deipyle, succeeded him. Aegialeus' son was Cyanippus, who took the throne following the exile of Diomedes. He was worshipped as a hero at Pegae in Megaris, and it was believed that his body had been conveyed thither from Thebes and been buried there
  Fact 1.0: Aegialeus was identified as one of the Epigoni by Pausanias.
  Fact 1.1: Aegialeus was identified as one of the Epigoni by Hellanikos.
  Fact 1.2: The Epigoni avenged their fathers' disastrous attack on the city of Thebes by retaking the city.
  Fact 1.3: Aegialeus's father was the only one of the Seven Against Thebes who did not die in the battle.
  Fact 1.4: Aegialeus was the only one of the leaders of the Epigoni who was killed when they retook the city.
  Fact 1.5: Laodamas, the son of Eteocles, killed Aegialeus at Glisas.
  Fact 1.6: Aegialeus was buried at Pagae in Megaris.
  Fact 1.7: Adrastus died of grief after his son's death.
  Fact 1.8: Diomedes was Adrastus' grandson by his daughter Deipyle.
  Fact 1.9: Diomedes succeeded Adrastus.
  Fact 1.10: Aegialeus' son was Cyanippus.
  Fact 1.11: Cyanippus took the throne following the exile of Diomedes.
  Fact 1.12: Aegialeus was worshipped as a hero at Pegae in Megaris.
  Fact 1.13: It was believed that Aegialeus's body had been conveyed from Thebes to Pegae.
  Fact 1.14: It was believed that Aegialeus's body had been buried at Pegae.

Retrieved items:
<item 1>
Arsia Mons
Arsia Mons is the southernmost of three volcanos (collectively known as Tharsis Montes) on the Tharsis bulge near the equator of the planet Mars. To its north
is Pavonis Mons, and north of that is Ascraeus Mons. The tallest volcano in the Solar System, Olympus Mons, is to its northwest. Its name comes from a
corresponding albedo feature on a map by Giovanni Schiaparelli, which he named in turn after the legendary Roman forest of Arsia Silva.
</item 1>

<item 2>
Aegialeus (King of Argos)
Aegialeus was identified as one of the Epigoni, who avenged their fathers' disastrous attack on the city of Thebes by retaking the city, by both Pausanias and
Hellanikos. While his father was the only one of the Seven Against Thebes who did not die in the battle, Aegialeus was the only one of the leaders of the
Epigoni who was killed when they retook the city. Laodamas, the son of Eteocles, killed him at Glisas, and he was buried at Pagae in Megaris. Adrastus died of
grief after his son's death, and Diomedes, Adrastus' grandson by his daughter Deipyle, succeeded him. Aegialeus' son was Cyanippus, who took the throne
following the exile of Diomedes. He was worshipped as a hero at Pegae in Megaris, and it was believed that his body had been conveyed thither from Thebes and
been buried there
</item 2>

<item 3>
Greeks
Greek surnames were widely in use by the 9th century supplanting the ancient tradition of using the father’s name, however Greek surnames are most commonly
patronymics. Commonly, Greek male surnames end in -s, which is the common ending for Greek masculine proper nouns in the nominative case. Exceptionally, some
end in -ou, indicating the genitive case of this proper noun for patronymic reasons. Although surnames in mainland Greece are static today, dynamic and changing
patronymic usage survives in middle names where the genitive of father's first name is commonly the middle name (this usage having been passed on to the
Russians). In Cyprus, by contrast, surnames follow the ancient tradition of being given according to the father’s name. Finally, in addition to Greek-derived
surnames many have Latin, Turkish and Italian origin.
</item 3>

<item 4>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 4>

<item 5>
Aegean dispute
Several of the Aegean issues deal with the delimitation of both countries' zones of influence in the air and on the sea around their respective territories.
These issues owe their virulence to a geographical peculiarity of the Aegean sea and its territories. While the mainland coasts of Greece and Turkey bordering
the Aegean Sea on both sides represent roughly equal shares of its total coastline, the overwhelming number of the many Aegean islands belong to Greece. In
particular, there is a chain of Greek islands lined up along the Turkish west coast (Lesbos, Chios, Samos, and the Dodecanese islands), partly in very close
proximity to the mainland. Their existence blocks Turkey from extending any of its zones of influence beyond a few nautical miles off its coastline. As the
breadth of maritime and areal zones of influence, such as the territorial waters and national airspace, are measured from the nearest territory of the state in
question, including its islands, any possible extension of such zones would necessarily benefit Greece much more than Turkey proportionally.
</item 5>

<item 6>
Dione (mythology)
Dione (; "Dios" "She-Zeus" or "dios" "divine one") is the name of four women in ancient Greek mythology, and one in the Phoenician religion described in the
"Sanchuniathon". "Dione" is translated as "Goddess", and given the same etymological derivation as the names "Zeus", "Diana", et al. Very little information
exists about these nymphs or goddesses, although at least one is described as beautiful and is sometimes associated with water or the sea. Perhaps this same one
was worshiped as a mother goddess who presided over the oracle at Dodona, Greece and was called the mother of Aphrodite.
</item 6>

<item 7>
Vibullia Alcia Agrippina
Herodes Atticus with his wife, the Roman Aristocrat Aspasia Annia Regilla, had erected a great outdoor nymphaeum (a monumental fountain) at Olympia, Greece. The
monumental fountain features statues and honors members of the ruling imperial family, relatives of Herodes Atticus and his wife. Among the statues is a statue
of Vibullia. The statue bust of Vibullia is on display at the Archaeological Museum of Olympia.
</item 7>

<item 8>
Religion in ancient Rome
In the wake of religious riots in Egypt, the emperor Decius decreed that all subjects of the Empire must actively seek to benefit the state through witnessed
and certified sacrifice to "ancestral gods" or suffer a penalty: only Jews were exempt. Decius' edict appealed to whatever common mos maiores might reunite a
politically and socially fractured Empire and its multitude of cults; no ancestral gods were specified by name. The fulfillment of sacrificial obligation by
loyal subjects would define them and their gods as Roman. Roman oaths of loyalty were traditionally collective; the Decian oath has been interpreted as a design
to root out individual subversives and suppress their cults, but apostasy was sought, rather than capital punishment. A year after its due deadline, the edict
expired.
</item 8>

<item 9>
Catellus
Catellus () was a legendary king of the Britons, as recounted in Geoffrey of Monmouth's work "Historia Regum Britanniae". According to Geoffrey, he was the son
of King Gerennus and was succeeded by his son, Millus. In some versions of the "Brut y Brenhinedd", a series of Welsh versions of Geoffrey's "Historia",
Catellus is succeeded by his son Coel, who is then succeeded by his own son Porrex II.
</item 9>

<item 10>
Neck Amphora by Exekias (Berlin F 1720)
The Neck Amphora by Exekias ia a neck amphora in the black figure style by the Attic vase painter and potter Exekias. It is found in the possession of the
Antikensammlung Berlin under the inventory number "F 1720" and is on display in the Altes Museum. It depicts Herakles' battle with the Nemean lion on one side
and the sons of Theseus on the other (their earliest appearance in Athenian art). The amphora could only be restored for the first time almost a hundred and
fifty years after its original discovery due to negligence and political difficulties.
</item 10>

<item 11>
Golden Fleece
In Greek mythology, the Golden Fleece (Greek: χρυσόμαλλον δέρας chrysómallon déras) is the fleece of the gold - haired winged ram, which was held in Colchis.
The fleece is a symbol of authority and kingship. It figures in the tale of the hero Jason and his crew of Argonauts, who set out on a quest for the fleece by
order of King Pelias, in order to place Jason rightfully on the throne of Iolcus in Thessaly. Through the help of Medea, they acquire the Golden Fleece. The
story is of great antiquity and was current in the time of Homer (eighth century BC). It survives in various forms, among which the details vary.
</item 11>

<item 12>
Heraklion International Airport
Heraklion International Airport "Nikos Kazantzakis" is the primary airport on the island of Crete, Greece, and the country's second busiest airport after Athens
International Airport. It is located about 5 km east of the main city centre of Heraklion, near the municipality of Nea Alikarnassos. It is a shared
civil/military facility. The airport is named after Heraklion native Nikos Kazantzakis, a Greek writer and philosopher. Nikos Kazantzakis Airport is Crete's
main and busiest airport, serving Heraklion (Ηράκλειο), Aghios Nikolaos (Άγιος Νικόλαος), Malia (Mάλλια), Hersonissos (Χερσόνησος), Stalida (Σταλίδα), Elounda
(Ελούντα) and other resorts.
</item 12>

<item 13>
Egypt
Egypt has one of the longest histories of any modern country, arising in the tenth millennium BC as one of the world's first nation states. Considered a cradle
of civilisation, Ancient Egypt experienced some of the earliest developments of writing, agriculture, urbanisation, organised religion and central government.
Iconic monuments such as the Giza Necropolis and its Great Sphinx, as well the ruins of Memphis, Thebes, Karnak, and the Valley of the Kings, reflect this
legacy and remain a significant focus of archaeological study and popular interest worldwide. Egypt's rich cultural heritage is an integral part of its national
identity, having endured, and at times assimilated, various foreign influences, including Greek, Persian, Roman, Arab, Ottoman, and European. Although
Christianised in the first century of the Common Era, it was subsequently Islamised due to the Islamic conquests of the seventh century.
</item 13>

<item 14>
Southern Europe
The predominant religion is southern Europe is Christianity. Christianity spread throughout Southern Europe during the Roman Empire, and Christianity was
adopted as the official religion of the Roman Empire in the year 380 AD. Due to the historical break of the Christian Church into the western half based in Rome
and the eastern half based in Constantinople, different branches of Christianity are prodominent in different parts of Europe. Christians in the western half of
Southern Europe — e.g., Portugal, Spain, Italy — are generally Roman Catholic. Christians in the eastern half of Southern Europe — e.g., Greece, Macedonia — are
generally Greek Orthodox.
</item 14>

<item 15>
Pyrrhic victory
"Pyrrhic victory" is named after King Pyrrhus of Epirus, whose army suffered irreplaceable casualties in defeating the Romans at the Battle of Heraclea in 280
BC and the Battle of Asculum in 279 BC, during the Pyrrhic War. After the latter battle, Plutarch relates in a report by Dionysius:
</item 15>

<item 16>
Greece
According to the Constitution, executive power is exercised by the President of the Republic and the Government. From the Constitutional amendment of 1986 the
President's duties were curtailed to a significant extent, and they are now largely ceremonial; most political power thus lies in the hands of the Prime
Minister. The position of Prime Minister, Greece's head of government, belongs to the current leader of the political party that can obtain a vote of confidence
by the Parliament. The President of the Republic formally appoints the Prime Minister and, on his recommendation, appoints and dismisses the other members of
the Cabinet.
</item 16>

<item 17>
Aegna
Aegna is an Estonian island in the Bay of Tallinn in the Baltic Sea. Administratively it is part of the city of Tallinn, the capital of Estonia and is a sub
district of the Kesklinn (City center) district.
</item 17>

<item 18>
Greece
Greece is strategically located at the crossroads of Europe, Asia, and Africa. Situated on the southern tip of the Balkan peninsula, it shares land borders with
Albania to the northwest, the Republic of Macedonia and Bulgaria to the north and Turkey to the northeast. Greece consists of nine geographic regions:
Macedonia, Central Greece, the Peloponnese, Thessaly, Epirus, the Aegean Islands (including the Dodecanese and Cyclades), Thrace, Crete, and the Ionian Islands.
The Aegean Sea lies to the east of the mainland, the Ionian Sea to the west, and the Mediterranean Sea to the south. Greece has the longest coastline on the
Mediterranean Basin and the 11th longest coastline in the world at 13,676 km (8,498 mi) in length, featuring a vast number of islands, of which 227 are
inhabited. Eighty percent of Greece is mountainous, with Mount Olympus being the highest peak at 2,918 metres (9,573 ft).
</item 18>

<item 19>
Cherin
Cherin was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Porrex II and he was
succeeded by his three sons in turn, Fulgenius, Edadus, and Andragius.
</item 19>

<item 20>
Cats in ancient Egypt
Cats (Felis silvestris catus), known in ancient Egypt as ``Mau '', were considered sacred in ancient Egyptian society. Based on recent DNA comparisons of living
species, it has been estimated that cats were first domesticated from the Middle Eastern subspecies of the wildcat about 10,000 years ago in the Fertile
Crescent. Thousands of years later, the peoples in what would later be Upper and Lower Egypt had a religion centering on the worship of animals, including cats.
</item 20>

<item 21>
Greece
The following era was marked by instability, as over 1.5 million propertyless Greek refugees from Turkey had to be integrated into Greek society. Because the
term "Greeks" in the exchange was based on religion Cappadocian Greeks, Pontian Greeks, and non Greek followers of Greek Orthodoxy were all subject to the
exchange as well. Many of these refugees couldn't even speak the language, and were from alien environments, such as the case of the non Greeks and
Cappadocians. The refugees also made a dramatic post war population boost, as the amount of refugees was more than a quarter of Greece's prior population. The
task was undertaken by settling the Pontians and Cappadocians in the Macedonian mountains, where they would adapt better, and settling the Demotic speakers and
non Greeks in the Greek Isles and cities, where they were already adapted to.
</item 21>

<item 22>
Heresy
Constantine the Great, who along with Licinius had decreed toleration of Christianity in the Roman Empire by what is commonly called the "Edict of Milan", and
was the first Roman Emperor baptized, set precedents for later policy. By Roman law the Emperor was Pontifex Maximus, the high priest of the College of Pontiffs
(Collegium Pontificum) of all recognized religions in ancient Rome. To put an end to the doctrinal debate initiated by Arius, Constantine called the first of
what would afterwards be called the ecumenical councils and then enforced orthodoxy by Imperial authority.
</item 22>

<item 23>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 23>

<item 24>
Classical music
Burgh (2006), suggests that the roots of Western classical music ultimately lie in ancient Egyptian art music via cheironomy and the ancient Egyptian orchestra,
which dates to 2695 BC. This was followed by early Christian liturgical music, which itself dates back to the Ancient Greeks[citation needed]. The development
of individual tones and scales was made by ancient Greeks such as Aristoxenus and Pythagoras. Pythagoras created a tuning system and helped to codify musical
notation. Ancient Greek instruments such as the aulos (a reed instrument) and the lyre (a stringed instrument similar to a small harp) eventually led to the
modern-day instruments of a classical orchestra. The antecedent to the early period was the era of ancient music before the fall of the Roman Empire (476 AD).
Very little music survives from this time, most of it from ancient Greece.
</item 24>

<item 25>
Aragorn
Aragorn Middle - Earth character Full Name Aragorn II Elessar Telcontar Race Men Gender Male Kingdoms and Cultures Reunited Kingdom Dúnedain House of Isildur
Númenórean Title (s) King of the Reunited Kingdom Birth 1 March, T.A. 2931 Death 1 March, F.A.
</item 25>

<item 26>
Greece
Greece (Greek: Ελλάδα), officially the Hellenic Republic (Greek: Ελληνική Δημοκρατία), historically also known as Hellas, is a country in Southern Europe, with
a population of approximately 11 million as of 2016. Athens is the nation's capital and largest city, followed by Thessaloniki.
</item 26>

<item 27>
Hellenistic period
Astronomers like Hipparchus (c. 190 – c. 120 BC) built upon the measurements of the Babylonian astronomers before him, to measure the precession of the Earth.
Pliny reports that Hipparchus produced the first systematic star catalog after he observed a new star (it is uncertain whether this was a nova or a comet) and
wished to preserve astronomical record of the stars, so that other new stars could be discovered. It has recently been claimed that a celestial globe based on
Hipparchus's star catalog sits atop the broad shoulders of a large 2nd-century Roman statue known as the Farnese Atlas. Another astronomer, Aristarchos of Samos
developed a heliocentric system.
</item 27>

<item 28>
Upper and Lower Egypt
The two kingdoms of Upper and Lower Egypt were united c. 3000 BC, but each maintained its own regalia: the hedjet or White Crown for Upper Egypt and the deshret
or Red Crown for Lower Egypt. Thus, the pharaohs were known as the rulers of the Two Lands, and wore the pschent, a double crown, each half representing
sovereignty of one of the kingdoms. Ancient Egyptian tradition credited Menes, now believed to be the same as Narmer, as the king who united Upper and Lower
Egypt. On the Narmer Palette the king is depicted wearing the Red Crown in one scene and the White crown in another, and thereby showing his rule over both
Lands.
</item 28>

<item 29>
Battle of Preveza
The Battle of Preveza was a naval battle that took place on 28 September 1538 near Preveza in northwestern Greece between an Ottoman fleet and that of a
Christian alliance assembled by Pope Paul III in which the Ottoman fleet defeated the allies. It occurred in the same area in the Ionian Sea as the Battle of
Actium, 31 BC. It was one of the three largest sea battles that took place in the sixteenth century Mediterranean.
</item 29>

<item 30>
L.E.G.I.O.N.
L.E.G.I.O.N. is a science fiction comic book created by Keith Giffen, Bill Mantlo and Todd McFarlane and published by DC Comics. The principal subject of the
comic book is a team of fictional extraterrestrial superheroes. The characters first appeared in "Invasion!" #1 (December 1988). The original series chronicled
the formation and activity of an interplanetary police force whose mission was to act as a peace-keeping force in their galaxy.
</item 30>

<item 31>
Middle Ages
Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and
comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de
geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth
(d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von
Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the
kings of England.
</item 31>

<item 32>
Déagol
Déagol is a fictional character in J. R. R. Tolkien's legendarium. His story is related in "The Fellowship of the Ring", the first of three volumes comprising
Tolkien's most famous novel, "The Lord of the Rings", in the chapter "The Shadow of the Past".
</item 32>

<item 33>
Hero of Socialist Labour (Albania)
Hero of Socialist Labour () was an honorary title in Albania and other Warsaw Pact countries. It was the highest degree of distinction for exceptional
achievements in national economy and culture. It provided a similar status to the title People's Hero of Albania that was awarded for heroic deeds, but unlike
the latter, was awarded to citizens who contributed to the development of Albania's industry, agriculture, transportation, trade, science and technology and
promoted the might and the glory of Albania.
</item 33>

<item 34>
Greece
The Greek national football team, ranking 12th in the world in 2014 (and having reached a high of 8th in the world in 2008 and 2011), were crowned European
Champions in Euro 2004 in one of the biggest upsets in the history of the sport and became one of the most successful national teams in European football, being
one of only nine national teams to have won the UEFA European Championship. The Greek Super League is the highest professional football league in the country
comprising eighteen teams. The most successful are Olympiacos, Panathinaikos, AEK Athens and PAOK.
</item 34>

<item 35>
Heliocentrism
Heliocentrism is the astronomical model in which the Earth and planets revolve around the Sun at the center of the Solar System. Historically, Heliocentrism was
opposed to geocentrism, which placed the Earth at the center. The notion that the Earth revolves around the Sun had been proposed as early as the 3rd century BC
by Aristarchus of Samos, but at least in the medieval world, Aristarchus's Heliocentrism attracted little attention -- possibly because of the loss of
scientific works of the Hellenistic Era.
</item 35>

<item 36>
Athanasius of Alexandria
With characteristic energy he set to work to re-establish the somewhat shattered fortunes of the orthodox party and to purge the theological atmosphere of
uncertainty. To clear up the misunderstandings that had arisen in the course of the previous years, an attempt was made to determine still further the
significance of the Nicene formularies. In the meanwhile, Julian, who seems to have become suddenly jealous of the influence that Athanasius was exercising at
Alexandria, addressed an order to Ecdicius, the Prefect of Egypt, peremptorily commanding the expulsion of the restored primate, on the ground that he had never
been included in the imperial act of clemency. The edict was communicated to the bishop by Pythicodorus Trico, who, though described in the "Chronicon
Athanasianum" (XXXV) as a "philosopher", seems to have behaved with brutal insolence. On 23 October the people gathered about the proscribed bishop to protest
against the emperor's decree; but Athanasius urged them to submit, consoling them with the promise that his absence would be of short duration.
</item 36>

<item 37>
Herodes Atticus
Herodes Atticus (, "Hērōidēs ho Attikos"; 177), or Atticus Herodes, was a distinguished and rich Greek aristocrat and sophist who served as a Roman senator.
Appointed consul at Rome in 143, he was the first Greek to hold the rank of "consul ordinarius", as opposed to "consul suffectus". In Latin, his full name was
given as Lucius Vibullius Hipparchus Tiberius Claudius Atticus Herodes (). According to Philostratus, Herodes Atticus was a notable proponent of the Second
Sophistic. M.I. Finley described Herodes Atticus as "patron of the arts and letters (and himself a writer and scholar of importance), public benefactor on an
imperial scale, not only in Athens but elsewhere in Greece and Asia Minor, holder of many important posts, friend and kinsman of emperors."
</item 37>

<item 38>
The Punishment of Tythus
The Punishment of Tythus is a mythological painting by Titian dating to 1549 and now in the Museo del Prado. It shows the punishment of the giant Tityos from
Greek mythology.
</item 38>

<item 39>
Religion in ancient Rome
Livy presents these as signs of widespread failure in Roman religio. The major prodigies included the spontaneous combustion of weapons, the apparent shrinking
of the sun's disc, two moons in a daylit sky, a cosmic battle between sun and moon, a rain of red-hot stones, a bloody sweat on statues, and blood in fountains
and on ears of corn: all were expiated by sacrifice of "greater victims". The minor prodigies were less warlike but equally unnatural; sheep become goats, a hen
become a cock (and vice versa) – these were expiated with "lesser victims". The discovery of an androgynous four-year-old child was expiated by its drowning and
the holy procession of 27 virgins to the temple of Juno Regina, singing a hymn to avert disaster: a lightning strike during the hymn rehearsals required further
expiation. Religious restitution is proved only by Rome's victory.
</item 39>

<item 40>
Excalibur
In Arthurian romance, a number of explanations are given for Arthur's possession of Excalibur. In Robert de Boron's Merlin, the first tale to mention the
``sword in the stone ''motif, Arthur obtained the British throne by pulling a sword from an anvil sitting atop a stone that appeared in a churchyard on
Christmas Eve. In this account, the act could not be performed except by`` the true king,'' meaning the divinely appointed king or true heir of Uther Pendragon.
This sword is thought by many to be the famous Excalibur, and its identity is made explicit in the later Prose Merlin, part of the Lancelot - Grail cycle. This
version also appears in the 1938 Arthurian novel The Sword in the Stone by British author T.H. White, and the Disney adaptation. They both quote the line from
Thomas Malory in the 15th century; ``Whoso Pulleth Out This Sword of this Stone and Anvil, is Rightwise King Born of all England ''. The challenge of drawing a
sword from a stone also appears in the Arthurian legends of Galahad, whose achievement of the task indicates that he is destined to find the Holy Grail,
</item 40>

<item 41>
Greeks
In Homer's Iliad, the names Danaans (or Danaoi: Δαναοί) and Argives (Argives: Αργείοι) are used to designate the Greek forces opposed to the Trojans. The myth
of Danaus, whose origin is Egypt, is a foundation legend of Argos. His daughters Danaides, were forced in Tartarus to carry a jug to fill a bathtub without a
bottom. This myth is connected with a task that can never be fulfilled (Sisyphos) and the name can be derived from the PIE root *danu: "river". There is not any
satisfactory theory on their origin. Some scholars connect Danaans with the Denyen, one of the groups of the sea peoples who attacked Egypt during the reign of
Ramesses III (1187-1156 BCE). The same inscription mentions the Weshesh who might have been the Achaeans. The Denyen seem to have been inhabitants of the city
Adana in Cilicia.
</item 41>

<item 42>
Codex Alexandrinus
The Codex Alexandrinus (London, British Library, MS Royal 1. D. V-VIII; Gregory-Aland no. A or 02, Soden δ 4) is a fifth-century manuscript of the Greek Bible,
containing the majority of the Septuagint and the New Testament. It is one of the four Great uncial codices. Along with the Codex Sinaiticus and the Vaticanus,
it is one of the earliest and most complete manuscripts of the Bible. Brian Walton assigned Alexandrinus the capital Latin letter A in the Polyglot Bible of
1657. This designation was maintained when the system was standardized by Wettstein in 1751. Thus, Alexandrinus held the first position in the manuscript list.
</item 42>

<item 43>
Mildgyth
Saint Mildgyth (or Mildgytha) () (died 676) was the youngest daughter of Merewalh, king of Mercia and Saint Eormenburh. She was the youngest sister of Saint
Mildburh of Wenlock and Saint Mildrith. The three sisters have been likened to the three theological virtues: Mildburh to faith, Mildgyth to hope, and Mildrith
to charity.
</item 43>

<item 44>
Greeks
The Denyen seem to have been inhabitants of the city Adana in Cilicia. Pottery similar to that of Mycenae itself has been found in Tarsus of Cilicia and it
seems that some refugees from the Aegean went there after the collapse of the Mycenean civilization. These Cilicians seem to have been called Dananiyim, the
same word as Danaoi who attacked Egypt in 1191 BC along with the Quaouash (or Weshesh) who may be Achaeans. They were also called Danuna according to a Hittite
inscription and the same name is mentioned in the Amarna letters. Julius Pokorny reconstructs the name from the PIE root da:-: "flow, river", da:-nu: "any
moving liquid, drops", da: navo "people living by the river, Skyth. nomadic people (in Rigveda water-demons, fem.Da:nu primordial goddess), in Greek Danaoi,
Egypt. Danuna". It is also possible that the name Danaans is pre-Greek.
</item 44>

<item 45>
Greek alphabet
In its classical and modern forms, the alphabet has 24 letters, ordered from alpha to omega. Like Latin and Cyrillic, Greek originally had only a single form of
each letter; it developed the letter case distinction between uppercase and lowercase forms in parallel with Latin during the modern era.
</item 45>

<item 46>
Great man theory
The great man theory is a 19th - century idea according to which history can be largely explained by the impact of great men, or heroes; highly influential
individuals who, due to either their personal charisma, intelligence, wisdom, or political skill used their power in a way that had a decisive historical
impact. The theory was popularized in the 1840s by Scottish writer Thomas Carlyle, but in 1860 Herbert Spencer formulated a counter-argument that has remained
influential throughout the 20th century to the present: Spencer said that such great men are the products of their societies, and that their actions would be
impossible without the social conditions built before their lifetimes.
</item 46>

<item 47>
Apollo
The etymology of the name is uncertain. The spelling Ἀπόλλων (pronounced [a.pól.lɔːn] in Classical Attic) had almost superseded all other forms by the beginning
of the common era, but the Doric form Apellon (Ἀπέλλων), is more archaic, derived from an earlier *Ἀπέλjων. It probably is a cognate to the Doric month
Apellaios (Ἀπελλαῖος), and the offerings apellaia (ἀπελλαῖα) at the initiation of the young men during the family-festival apellai (ἀπέλλαι). According to some
scholars the words are derived from the Doric word apella (ἀπέλλα), which originally meant "wall," "fence for animals" and later "assembly within the limits of
the square."
</item 47>

<item 48>
King Arthur
The historical basis for the King Arthur legend has long been debated by scholars. One school of thought, citing entries in the Historia Brittonum (History of
the Britons) and Annales Cambriae (Welsh Annals), sees Arthur as a genuine historical figure, a Romano - British leader who fought against the invading Anglo -
Saxons some time in the late 5th to early 6th century. The Historia Brittonum, a 9th - century Latin historical compilation attributed in some late manuscripts
to a Welsh cleric called Nennius, contains the first datable mention of King Arthur, listing twelve battles that Arthur fought. These culminate in the Battle of
Badon, where he is said to have single - handedly killed 960 men. Recent studies, however, question the reliability of the Historia Brittonum.
</item 48>

<item 49>
Aeson
During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias
murdered their infant son Promachus.
</item 49>

<item 50>
Jason and the Argonauts (1963 film)
Men from all over Greece compete for the honor. Because their ship is named the Argo after her builder, Argus (Laurence Naismith), the crew are dubbed the
Argonauts. Among them are Hercules (Nigel Green), Hylas (John Cairney), and Acastus (Gary Raymond), the son of Pelias, sent by his father to sabotage the
voyage.
</item 50>

<item 51>
Greece
Greece is today relatively homogeneous in linguistic terms, with a large majority of the native population using Greek as their first or only language. Among
the Greek-speaking population, speakers of the distinctive Pontic dialect came to Greece from Asia Minor after the Greek genocide and constitute a sizable
group. The Cappadocian dialect came to Greece due to the genocide as well, but is endangered and is barely spoken now. Indigenous Greek dialects include the
archaic Greek spoken by the Sarakatsani, traditionally transhument mountain shepherds of Greek Macedonia and other parts of Northern Greece. The Tsakonian
language, a distinct Greek language deriving from Doric Greek instead of Ionic Greek, is still spoken in some villages in the southeastern Peloponnese.
</item 51>

<item 52>
Epigoni
In Greek mythology, Epigoni (; from , meaning "offspring") are the sons of the Argive heroes who had fought and been killed in the first Theban war, the subject
of the "Thebaid", in which Polynices and six allies (the Seven Against Thebes) attacked Thebes because Polynices' brother, Eteocles, refused to give up the
throne as promised. The second Theban war, also called the war of the Epigoni, occurred ten years later, when the Epigoni, wishing to avenge the death of their
fathers, attacked Thebes.
</item 52>

<item 53>
Alcidice
Alcidice (Ancient Greek: Ἀλκιδίκη) was in Greek mythology the daughter of Aleus, king of Arcadia. She married Salmoneus, king of Elis and bore a daughter, Tyro.
After her death Salmoneus married Sidero.
</item 53>

<item 54>
Apollonian and Dionysian
Although the use of the concepts of the Apollonian and Dionysian is linked to Nietzsche's The Birth of Tragedy, the terms were used before him in German
culture. The poet Hölderlin spoke of them, while Winckelmann talked of Bacchus, the god of wine. Rudolf Steiner as well treated in depth of the Apollonian and
Dionysian (called ``Apollinisches und Dionysisches ''in German) and placed them in the general history and spiritual evolution of mankind.
</item 54>

<item 55>
History of Rome
After 650 BC, the Etruscans became dominant in Italy and expanded into north - central Italy. Roman tradition claimed that Rome had been under the control of
seven kings from 753 to 509 BC beginning with the mythical Romulus who was said to have founded the city of Rome along with his brother Remus. The last three
kings were said to be Etruscan (at least partially) -- namely Tarquinius Priscus, Servius Tullius and Tarquinius Superbus. (Priscus is said by the ancient
literary sources to be the son of a Greek refugee and an Etruscan mother.) Their names refer to the Etruscan town of Tarquinia.
</item 55>

<item 56>
Hieronymus of Cardia
He wrote a history of the Diadochi and their descendants, encompassing the period from the death of Alexander to the war with Pyrrhus (323–272 BC), which is one
of the chief authorities used by Diodorus Siculus (xviii.–xx.) and also by Plutarch in his life of Pyrrhus.
</item 56>

<item 57>
Greeks
Danuna". It is also possible that the name Danaans is pre-Greek. A country Danaja with a city Mukana (propaply: Mycenea) is mentioned in inscriptions from Egypt
from Amenophis III (1390-1352 BC), Thutmosis III (1437 BC).
</item 57>

<item 58>
Ctenophora
Despite their soft, gelatinous bodies, fossils thought to represent ctenophores, apparently with no tentacles but many more comb-rows than modern forms, have
been found in lagerstätten as far back as the early Cambrian, about 515 million years ago. The position of the ctenophores in the evolutionary family tree of
animals has long been debated, and the majority view at present, based on molecular phylogenetics, is that cnidarians and bilaterians are more closely related
to each other than either is to ctenophores. A recent molecular phylogenetics analysis concluded that the common ancestor of all modern ctenophores was
cydippid-like, and that all the modern groups appeared relatively recently, probably after the Cretaceous–Paleogene extinction event 66 million years ago.
Evidence accumulating since the 1980s indicates that the "cydippids" are not monophyletic, in other words do not include all and only the descendants of a
single common ancestor, because all the other traditional ctenophore groups are descendants of various cydippids.
</item 58>

<item 59>
Ancient Egyptian deities
The first written evidence of deities in Egypt comes from the Early Dynastic Period (c. 3100–2686 BC). Deities must have emerged sometime in the preceding
Predynastic Period (before 3100 BC) and grown out of prehistoric religious beliefs. Predynastic artwork depicts a variety of animal and human figures. Some of
these images, such as stars and cattle, are reminiscent of important features of Egyptian religion in later times, but in most cases there is not enough
evidence to say whether the images are connected with deities. As  Egyptian society grew more sophisticated, clearer signs of religious activity appeared. The
earliest known temples appeared in the last centuries of the predynastic era, along with images that resemble the iconographies of known deities: the falcon
that represents Horus and several other gods, the crossed arrows that stand for Neith, and the enigmatic "Set animal" that represents Set.
</item 59>

<item 60>
Mary, mother of Jesus
Ephesus is a cultic centre of Mary, the site of the first Church dedicated to her and the rumoured place of her death. Ephesus was previously a centre for
worship of Artemis a virgin goddess. The Temple of Artemis at Ephesus being regarded as one of the Seven Wonders of the Ancient World The cult of Mary was
furthered by Queen Theodora in the 6th Century. According to William E. Phipps, in the book Survivals of Roman Religion "Gordon Laing argues convincingly that
the worship of Artemis as both virgin and mother at the grand Ephesian temple contributed to the veneration of Mary."
</item 60>

<item 61>
Olympian Village, Missouri
Olympian Village is a city in Jefferson County, Missouri, United States. The population was 774 at the 2010 census. The city was named in honor of Greek myth
and culture. Some street names include Parthenon Drive, Kronos Drive, Hercules Place, Plato Place and Pheidippides Place.
</item 61>

<item 62>
Bible translations into Greek
The first known translation of the Bible into Greek is called the Septuagint (LXX; 3rd -- 1st centuries BC). The LXX was written in Koine Greek. It contains the
Hebrew Bible translated from Hebrew and Aramaic. It also includes several other documents which are considered to have differing levels of authority by various
Christian churches. Some of these other documents are believed to have been written originally in Greek.
</item 62>

<item 63>
Hymn to Liberty
The ``Hymn to Liberty ''or`` Hymn to Freedom'' (Greek: Ύμνος εις την Ελευθερίαν, Ýmnos is tin Eleftherían pronounced (ˈimnos is tin elefθeˈrian), also Greek:
Υμνος προς την Ελευθερίαν Ýmnos pros tin Eleftherían pronounced (ˈim. nos pros tin elefθe'ri.an)) is a poem written by Dionysios Solomos in 1823 that consists
of 158 stanzas, which is used as the national anthem of Greece and Cyprus. It was set to music by Nikolaos Mantzaros, and is the longest national anthem in the
world by length of text. In 1865, the first three stanzas (and later the first two) officially became the national anthem of Greece and, from 1966, also that of
the Republic of Cyprus.
</item 63>

<item 64>
Auctor
Auctor is Latin for author or originator. The term is used in Scholasticism for a "renowned scholar", and in biological taxonomy for the scientist describing a
species or other taxon. The term is widely replaced by author in English-language works.
</item 64>

<item 65>
Peredurus
Peredurus () is a legendary king of the Britons in Geoffrey of Monmouth's pseudohistorical chronicle "Historia Regum Britanniae". According to Geoffrey, he was
the youngest son of King Morvidus and brother of Gorbonianus, Archgallo, Elidurus, and Ingenius.
</item 65>

<item 66>
Civil disobedience
One of the oldest depictions of civil disobedience is in Sophocles' play Antigone, in which Antigone, one of the daughters of former King of Thebes, Oedipus,
defies Creon, the current King of Thebes, who is trying to stop her from giving her brother Polynices a proper burial. She gives a stirring speech in which she
tells him that she must obey her conscience rather than human law. She is not at all afraid of the death he threatens her with (and eventually carries out), but
she is afraid of how her conscience will smite her if she does not do this.
</item 66>

<item 67>
The Heroes (1980 film)
The Heroes, also known as The Shaolin Heroes, is a 1980 Hong Kong martial arts film directed by Wu Ma and Pao Hsueh Li and starring Ti Lung, Shih Szu and Danny
Lee.
</item 67>

<item 68>
Athanasius of Alexandria
After the death of the replacement bishop Gregory in 345, Constans used his influence to allow Athanasius to return to Alexandria in October 345, amidst the
enthusiastic demonstrations of the populace. This began a "golden decade" of peace and prosperity, during which time Athanasius assembled several documents
relating to his exiles and returns from exile in the Apology Against the Arians. However, upon Constans's death in 350, another civil war broke out, which left
pro-Arian Constantius as sole emperor. An Alexandria local council in 350 replaced (or reaffirmed) Athanasius in his see.
</item 68>

<item 69>
Hellenistic period
During the Hellenistic period the importance of Greece proper within the Greek-speaking world declined sharply. The great centers of Hellenistic culture were
Alexandria and Antioch, capitals of Ptolemaic Egypt and Seleucid Syria respectively. The conquests of Alexander greatly widened the horizons of the Greek world,
making the endless conflicts between the cities which had marked the 5th and 4th centuries BC seem petty and unimportant. It led to a steady emigration,
particularly of the young and ambitious, to the new Greek empires in the east. Many Greeks migrated to Alexandria, Antioch and the many other new Hellenistic
cities founded in Alexander's wake, as far away as modern Afghanistan and Pakistan.
</item 69>

<item 70>
Stozhary
Festival Stozhary is the international actors film festival which takes place in Kiev, Ukraine. The name of the festival is an Old Slavonic counterpart for the
asterism of Pleiades. In the mythology of ancient Greece Pleiads were the 7 beautiful daughters of the Titan Atlas and the sea-nymph Pleione. Turned into 7
birds by Zeus they later became 7 bright stars, which formed beautiful constellation.
</item 70>

<item 71>
Mycenae, New York
Mycenae is a hamlet in the Town of Manlius, within Onondaga County, USA. It lies at the meeting point of New York Route 5 and Route 290. Mycenae is located at
43° 02' 56" North, 75° 55' 50" West. Presumably the hamlet was named after the ancient Greek city of Mycenae.
</item 71>

<item 72>
Hellenistic period
Ptolemy's family ruled Egypt until the Roman conquest of 30 BC. All the male rulers of the dynasty took the name Ptolemy. Ptolemaic queens, some of whom were
the sisters of their husbands, were usually called Cleopatra, Arsinoe or Berenice. The most famous member of the line was the last queen, Cleopatra VII, known
for her role in the Roman political battles between Julius Caesar and Pompey, and later between Octavian and Mark Antony. Her suicide at the conquest by Rome
marked the end of Ptolemaic rule in Egypt though Hellenistic culture continued to thrive in Egypt throughout the Roman and Byzantine periods until the Muslim
conquest.
</item 72>

<item 73>
Mycenae House
Mycenae House is a community centre housed in a former convent building adjacent to the Georgian villa, Woodlands House, in Mycenae Road, in the Westcombe Park
area of Greenwich, London.
</item 73>

<item 74>
Hellenistic period
Antigonus II, a student of Zeno of Citium, spent most of his rule defending Macedon against Epirus and cementing Macedonian power in Greece, first against the
Athenians in the Chremonidean War, and then against the Achaean League of Aratus of Sicyon. Under the Antigonids, Macedonia was often short on funds, the
Pangaeum mines were no longer as productive as under Philip II, the wealth from Alexander's campaigns had been used up and the countryside pillaged by the
Gallic invasion. A large number of the Macedonian population had also been resettled abroad by Alexander or had chosen to emigrate to the new eastern Greek
cities. Up to two thirds of the population emigrated, and the Macedonian army could only count on a levy of 25,000 men, a significantly smaller force than under
Philip II.
</item 74>

<item 75>
Antarctica
Aristotle wrote in his book Meteorology about an Antarctic region in c. 350 B.C. Marinus of Tyre reportedly used the name in his unpreserved world map from the
2nd century A.D. The Roman authors Hyginus and Apuleius (1–2 centuries A.D.) used for the South Pole the romanized Greek name polus antarcticus, from which
derived the Old French pole antartike (modern pôle antarctique) attested in 1270, and from there the Middle English pol antartik in a 1391 technical treatise by
Geoffrey Chaucer (modern Antarctic Pole).
</item 75>

<item 76>
History of medicine
The earliest known physician is also credited to ancient Egypt: Hesy - Ra, ``Chief of Dentists and Physicians ''for King Djoser in the 27th century BCE. Also,
the earliest known woman physician, Peseshet, practiced in Ancient Egypt at the time of the 4th dynasty. Her title was`` Lady Overseer of the Lady Physicians.''
In addition to her supervisory role, Peseshet trained midwives at an ancient Egyptian medical school in Sais.
</item 76>

<item 77>
Apollo
Apella (Ἀπέλλα) is the name of the popular assembly in Sparta, corresponding to the ecclesia (ἐκκλησία). R. S. P. Beekes rejected the connection of the theonym
with the noun apellai and suggested a Pre-Greek proto-form *Apalyun.
</item 77>

<item 78>
Marvel Comics
Marvel counts among its characters such well-known superheroes as Spider-Man, Iron Man, Captain America, Wolverine, Thor, Hulk, Ant-Man, such teams as the
Avengers, the Guardians of the Galaxy, the Fantastic Four, the Inhumans and the X-Men, and antagonists such as Doctor Doom, The Enchantress, Green Goblin,
Ultron, Doctor Octopus, Thanos, Magneto and Loki. Most of Marvel's fictional characters operate in a single reality known as the Marvel Universe, with locations
that mirror real-life cities. Characters such as Spider-Man, the Fantastic Four, the Avengers, Daredevil and Doctor Strange are based in New York City, whereas
the X-Men have historically been based in Salem Center, New York and Hulk's stories often have been set in the American Southwest.
</item 78>

<item 79>
Eldol
Eldol () is a legendary king of Britain in Geoffrey of Monmouth's c. 1136 work "Historia Regum Britanniae" ("The History of the Kings of Britain").
</item 79>

<item 80>
Greece
Phytogeographically, Greece belongs to the Boreal Kingdom and is shared between the East Mediterranean province of the Mediterranean Region and the Illyrian
province of the Circumboreal Region. According to the World Wide Fund for Nature and the European Environment Agency, the territory of Greece can be subdivided
into six ecoregions: the Illyrian deciduous forests, Pindus Mountains mixed forests, Balkan mixed forests, Rhodope montane mixed forests, Aegean and Western
Turkey sclerophyllous and mixed forests and Crete Mediterranean forests.
</item 80>

<item 81>
Acts of the Apostles
Luke -- Acts is an attempt to answer a theological problem, namely how the Messiah of the Jews came to have an overwhelmingly non-Jewish church; the answer it
provides, and its central theme, is that the message of Christ was sent to the Gentiles because the Jews rejected it. Luke -- Acts can be also seen as a defense
of (or ``apology ''for) the Jesus movement addressed to the Jews: the bulk of the speeches and sermons in Acts are addressed to Jewish audiences, with the
Romans serving as external arbiters on disputes concerning Jewish customs and law. On the one hand Luke portrays the Christians as a sect of the Jews, and
therefore entitled to legal protection as a recognised religion; on the other, Luke seems unclear as to the future God intends for Jews and Christians,
celebrating the Jewishness of Jesus and his immediate followers while also stressing how the Jews had rejected God's promised Messiah.
</item 81>

<item 82>
Greece
Near the northern Greek borders there are also some Slavic–speaking groups, locally known as Slavomacedonian-speaking, most of whose members identify ethnically
as Greeks. Their dialects can be linguistically classified as forms of either Macedonian Slavic or Bulgarian. It is estimated that after the population
exchanges of 1923, Macedonia had 200,000 to 400,000 Slavic speakers. The Jewish community in Greece traditionally spoke Ladino (Judeo-Spanish), today maintained
only by a few thousand speakers. Other notable minority languages include Armenian, Georgian, and the Greco-Turkic dialect spoken by the Urums, a community of
Caucasus Greeks from the Tsalka region of central Georgia and ethnic Greeks from southeastern Ukraine who arrived in mainly Northern Greece as economic migrants
in the 1990s.
</item 82>

<item 83>
Cap of invisibility
In classical mythology, the Cap of Invisibility (Ἅϊδος κυνέην (H) aïdos kuneēn in Greek, lit. dog - skin of Hades) is a helmet or cap that can turn the wearer
invisible. It is also known as the Cap of Hades, Helm of Hades, or Helm of Darkness. Wearers of the cap in Greek myths include Athena, the goddess of wisdom,
the messenger god Hermes, and the hero Perseus. The Cap of Invisibility enables the user to become invisible to other supernatural entities, functioning much
like the cloud of mist that the gods surround themselves in to become undetectable.
</item 83>

<item 84>
Hapi (Son of Horus)
Hapi, sometimes transliterated as Hapy, is one of the Four sons of Horus in ancient Egyptian religion, depicted in funerary literature as protecting the throne
of Osiris in the Underworld. Hapi was the son of Heru-ur and Isis or Serqet. He is not to be confused with another god of the same name. He is commonly depicted
with the head of a hamadryas baboon, and is tasked with protecting the lungs of the deceased, hence the common depiction of a hamadryas baboon head sculpted as
the lid of the canopic jar that held the lungs. Hapi is in turn protected by the goddess Nephthys. When his image appears on the side of a coffin, he is usually
aligned with the side intended to face north. When embalming practices changed during the Third Intermediate Period and the mummified organs were placed back
inside the body, an amulet of Hapi would be included in the body cavity.
</item 84>

<item 85>
Artystone
Artystone (Greek Ἀρτυστώνη "Artystone"; Elamite "Ir-taš-du-na", "Ir-da-iš-du-na"; from Old Persian *"Artastūnā", "pillar of Arta, the deified true") was a
Persian princess, daughter of king Cyrus the Great, and sister or half-sister of Cambyses II, Atossa and Smerdis (Bardiyā). Along with Atossa and her niece
Parmys, Artystone married king Darius I. It is argued that by marrying the female offspring of Cyrus, the founder of the empire, the new king aimed to prevent
his rule from being contested.
</item 85>

<item 86>
The Bacchanal of the Andrians
The Bacchanal of the Andrians is an oil painting by Titian. It is signed ".[aciebat]" and is dated to 1523–1526.
</item 86>

<item 87>
Athanasius of Alexandria
Conflict with Arius and Arianism as well as successive Roman emperors shaped Athanasius's career. In 325, at the age of 27, Athanasius began his leading role
against the Arians as his bishop's assistant during the First Council of Nicaea. Roman emperor Constantine the Great had convened the council in May–August 325
to address the Arian position that the Son of God, Jesus of Nazareth, is of a distinct substance from the Father. Three years after that council, Athanasius
succeeded his mentor as archbishop of Alexandria. In addition to the conflict with the Arians (including powerful and influential Arian churchmen led by
Eusebius of Nicomedia), he struggled against the Emperors Constantine, Constantius II, Julian the Apostate and Valens. He was known as "Athanasius Contra
Mundum" (Latin for Athanasius Against the World).
</item 87>

<item 88>
Greece
During the 19th and 20th centuries there was a major dispute known as the Greek language question, on whether the official language of Greece should be the
archaic Katharevousa, created in the 19th century and used as the state and scholarly language, or the Dimotiki, the form of the Greek language which evolved
naturally from Byzantine Greek and was the language of the people. The dispute was finally resolved in 1976, when Dimotiki was made the only official variation
of the Greek language, and Katharevousa fell to disuse.
</item 88>

<item 89>
Hellenistic period
The Hellenistic period covers the period of ancient Greek (Hellenic) history and Mediterranean history between the death of Alexander the Great in 323 BC and
the emergence of the Roman Empire as signified by the Battle of Actium in 31 BC and the subsequent conquest of Ptolemaic Egypt the following year. At this time,
Greek cultural influence and power was at its peak in Europe, Africa and Asia, experiencing prosperity and progress in the arts, exploration, literature,
theatre, architecture, music, mathematics, philosophy, and science. For example, competitive public games took place, ideas in biology, and popular
entertainment in theaters. It is often considered a period of transition, sometimes even of decadence or degeneration, compared to the enlightenment of the
Greek Classical era. The Hellenistic period saw the rise of New Comedy, Alexandrian poetry, the Septuagint and the philosophies of Stoicism and Epicureanism.
Greek Science was advanced by the works of the mathematician Euclid and the polymath Archimedes. The religious sphere expanded to include new gods such as the
Greco-Egyptian Serapis, eastern deities such as Attis and Cybele and the Greek adoption of Buddhism.
</item 89>

<item 90>
Crucifixion of Jesus
An early non-Christian reference to the crucifixion of Jesus is likely to be Mara Bar-Serapion's letter to his son, written sometime after AD 73 but before the
3rd century AD. The letter includes no Christian themes and the author is presumed to be a pagan. The letter refers to the retributions that followed the unjust
treatment of three wise men: Socrates, Pythagoras, and "the wise king" of the Jews. Some scholars see little doubt that the reference to the execution of the
"king of the Jews" is about the crucifixion of Jesus, while others place less value in the letter, given the possible ambiguity in the reference.
</item 90>

<item 91>
Alexandria Bucephalous
Alexandria Bucephalous (also variously known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia), was a city founded by Alexander the
Great in memory of his beloved horse Bucephalus. Founded in May 326 BC, the town was located on the Hydaspes (Jhelum River), east of the Indus River. Bucephalus
had died after the Battle of the Hydaspes in 326 BC. The garrison was settled with Greek and Iranian veterans and Pauravas locals. It had large dockyards,
suggesting it was intended as a center of commerce.
</item 91>

<item 92>
Olympic Games ceremony
Each country's delegation is led by a sign with the name of their country and by their nation's flag. Traditionally, Greece always enters first and leads the
parade because of its historical status as the progenitor of the Olympics, and the host nation enters last. All other participating teams enter after Greece and
before the host nation, in order according to a language selected by the organizing committee for those games, which is usually the dominant language in the
area of the host city. Announcers announce each country's name in English, French and the dominant language of the area of the host city, if neither English nor
French is the dominant language.
</item 92>

<item 93>
Mildrith
Mildrith was the daughter of King Merewalh of Magonsaete, a sub-kingdom of Mercia, and Domne Eafe (also sometimes named as Saint Eormenburga), herself the great
granddaughter of King Æthelberht of Kent, and as such appearing in the so-called Kentish Royal Legend.
</item 93>

<item 94>
Santorini
Post-Minoan eruptive activity is concentrated on the Kameni islands, in the centre of the lagoon. They have been formed since the Minoan eruption, and the first
of them broke the surface of the sea in 197 BC Nine subaerial eruptions are recorded in the historical record since that time, with the most recent ending in
1950.
</item 94>

<item 95>
Greece
The climate of Greece is primarily Mediterranean, featuring mild, wet winters and hot, dry summers. This climate occurs at all coastal locations, including
Athens, the Cyclades, the Dodecanese, Crete, the Peloponnese, the Ionian Islands and parts of the Central Continental Greece region. The Pindus mountain range
strongly affects the climate of the country, as areas to the west of the range are considerably wetter on average (due to greater exposure to south-westerly
systems bringing in moisture) than the areas lying to the east of the range (due to a rain shadow effect).
</item 95>

<item 96>
Greeks
Notable Greek seafarers include people such as Pytheas of Marseilles, Scylax of Caryanda who sailed to Iberia and beyond, Nearchus, the 6th century merchant and
later monk Cosmas Indicopleustes (Cosmas who sailed to India) and the explorer of the Northwestern passage Juan de Fuca. In later times, the Romioi plied the
sea-lanes of the Mediterranean and controlled trade until an embargo imposed by the Roman Emperor on trade with the Caliphate opened the door for the later
Italian pre-eminence in trade.
</item 96>

<item 97>
E. E. Aiken
Born in Newington, Connecticut, he graduated from Yale University in 1881, where he was Phi Beta Kappa and a member of Skull and Bones. The following year he
published "The Secret Society System." While not naming Skull and Bones, he objected to the exclusiveness of societies and fraternities. He wrote: "Real
friendship is not the result of formal compacts and societies; the spiritual bond is the true one, covenants of friendship are unnecessary, compacts are made
for different ends."
</item 97>

<item 98>
God
There are many names for God, and different names are attached to different cultural ideas about God's identity and attributes. In the ancient Egyptian era of
Atenism, possibly the earliest recorded monotheistic religion, this deity was called Aten, premised on being the one "true" Supreme Being and Creator of the
Universe. In the Hebrew Bible and Judaism, "He Who Is", "I Am that I Am", and the tetragrammaton YHWH are used as names of God, while Yahweh and Jehovah are
sometimes used in Christianity as vocalizations of YHWH. In the Christian doctrine of the Trinity, God, consubstantial in three persons, is called the Father,
the Son, and the Holy Spirit. In Judaism, it is common to refer to God by the titular names Elohim or Adonai, the latter of which is believed by some scholars
to descend from the Egyptian Aten. In Islam, the name Allah, "Al-El", or "Al-Elah" ("the God") is used, while Muslims also have a multitude of titular names for
God. In Hinduism, Brahman is often considered a monistic deity.
</item 98>

<item 99>
Humanism
This early group was democratically organised, with male and female members participating in the election of the leadership and promoted knowledge of the
sciences, philosophy, and the arts. The Ethical Culture movement was founded in 1876. The movement's founder, Felix Adler, a former member of the Free Religious
Association, conceived of Ethical Culture as a new religion that would retain the ethical message at the heart of all religions. Ethical Culture was religious
in the sense of playing a defining role in people's lives and addressing issues of ultimate concern.
</item 99>

<item 100>
Hellenistic period
The worship of dynastic ruler cults was also a feature of this period, most notably in Egypt, where the Ptolemies adopted earlier Pharaonic practice, and
established themselves as god-kings. These cults were usually associated with a specific temple in honor of the ruler such as the Ptolemaieia at Alexandria and
had their own festivals and theatrical performances. The setting up of ruler cults was more based on the systematized honors offered to the kings (sacrifice,
proskynesis, statues, altars, hymns) which put them on par with the gods (isotheism) than on actual belief of their divine nature. According to Peter Green,
these cults did not produce genuine belief of the divinity of rulers among the Greeks and Macedonians. The worship of Alexander was also popular, as in the long
lived cult at Erythrae and of course, at Alexandria, where his tomb was located.
</item 100>
=== END ITEM id=1ede8ca5dcf27f60 ===
