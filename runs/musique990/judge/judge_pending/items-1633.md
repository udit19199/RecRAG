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

This file has 2 items.

=== ITEM id=e1e9d5c5c4390580 ===
Gold sentences and facts:
Sentence 0: During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias murdered their infant son Promachus.
  Fact 0.0: During Jason's absence, Pelias intended to kill Aeson.
  Fact 0.1: Aeson committed suicide by drinking bull's blood.
  Fact 0.2: Aeson's wife killed herself as well.
  Fact 0.3: Pelias murdered the infant son Promachus of Aeson and his wife.
Sentence 1: In Greek mythology, the Golden Fleece (Greek: χρυσόμαλλον δέρας chrysómallon déras) is the fleece of the gold - haired winged ram, which was held in Colchis. The fleece is a symbol of authority and kingship. It figures in the tale of the hero Jason and his crew of Argonauts, who set out on a quest for the fleece by order of King Pelias, in order to place Jason rightfully on the throne of Iolcus in Thessaly. Through the help of Medea, they acquire the Golden Fleece. The story is of great antiquity and was current in the time of Homer (eighth century BC). It survives in various forms, among which the details vary.
  Fact 1.0: In Greek mythology, the Golden Fleece is the fleece of the gold-haired winged ram, which was held in Colchis.
  Fact 1.1: The Golden Fleece is written in Greek as χρυσόμαλλον δέρας (chrysómallon déras).
  Fact 1.2: The Golden Fleece is a symbol of authority and kingship.
  Fact 1.3: The Golden Fleece figures in the tale of the hero Jason and his crew of Argonauts.
  Fact 1.4: Jason and his Argonauts set out on a quest for the Golden Fleece by order of King Pelias.
  Fact 1.5: Jason's quest for the Golden Fleece was to place Jason rightfully on the throne of Iolcus in Thessaly.
  Fact 1.6: Through the help of Medea, Jason and his crew acquire the Golden Fleece.
  Fact 1.7: The story of the Golden Fleece is of great antiquity.
  Fact 1.8: The story of the Golden Fleece was current in the time of Homer (eighth century BC).
  Fact 1.9: The story of the Golden Fleece survives in various forms.
  Fact 1.10: The details of the story vary among its forms.

Retrieved items:
<item 1>
King Arthur
The historical basis for the King Arthur legend has long been debated by scholars. One school of thought, citing entries in the Historia Brittonum (History of
the Britons) and Annales Cambriae (Welsh Annals), sees Arthur as a genuine historical figure, a Romano - British leader who fought against the invading Anglo -
Saxons some time in the late 5th to early 6th century. The Historia Brittonum, a 9th - century Latin historical compilation attributed in some late manuscripts
to a Welsh cleric called Nennius, contains the first datable mention of King Arthur, listing twelve battles that Arthur fought. These culminate in the Battle of
Badon, where he is said to have single - handedly killed 960 men. Recent studies, however, question the reliability of the Historia Brittonum.
</item 1>

<item 2>
Tiberius Coruncanius
Tiberius Coruncanius (died 241 BC) was a consul of the Roman Republic in 280 BC. As a military commander in that year and the following, he was known for the
battles against Pyrrhus of Epirus that led to the expression "Pyrrhic victory". He was the first plebeian Pontifex Maximus, and possibly the first teacher of
Roman law to offer public instruction.
</item 2>

<item 3>
Catellus
Catellus () was a legendary king of the Britons, as recounted in Geoffrey of Monmouth's work "Historia Regum Britanniae". According to Geoffrey, he was the son
of King Gerennus and was succeeded by his son, Millus. In some versions of the "Brut y Brenhinedd", a series of Welsh versions of Geoffrey's "Historia",
Catellus is succeeded by his son Coel, who is then succeeded by his own son Porrex II.
</item 3>

<item 4>
Greeks
Greek surnames were widely in use by the 9th century supplanting the ancient tradition of using the father’s name, however Greek surnames are most commonly
patronymics. Commonly, Greek male surnames end in -s, which is the common ending for Greek masculine proper nouns in the nominative case. Exceptionally, some
end in -ou, indicating the genitive case of this proper noun for patronymic reasons. Although surnames in mainland Greece are static today, dynamic and changing
patronymic usage survives in middle names where the genitive of father's first name is commonly the middle name (this usage having been passed on to the
Russians). In Cyprus, by contrast, surnames follow the ancient tradition of being given according to the father’s name. Finally, in addition to Greek-derived
surnames many have Latin, Turkish and Italian origin.
</item 4>

<item 5>
Isildur
Isildur is a fictional character in J. R. R. Tolkien's legendarium. He appears in the author's books "The Lord of the Rings", "The Silmarillion", and
"Unfinished Tales".
</item 5>

<item 6>
Alboin
However, the "Prosopography of the Later Roman Empire" interprets events and sources differently, believing that Alboin married Chlothsind when already a king
in or shortly before 561, the year of Chlothar's death.
</item 6>

<item 7>
Déagol
Déagol is a fictional character in J. R. R. Tolkien's legendarium. His story is related in "The Fellowship of the Ring", the first of three volumes comprising
Tolkien's most famous novel, "The Lord of the Rings", in the chapter "The Shadow of the Past".
</item 7>

<item 8>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 8>

<item 9>
Apollo
The etymology of the name is uncertain. The spelling Ἀπόλλων (pronounced [a.pól.lɔːn] in Classical Attic) had almost superseded all other forms by the beginning
of the common era, but the Doric form Apellon (Ἀπέλλων), is more archaic, derived from an earlier *Ἀπέλjων. It probably is a cognate to the Doric month
Apellaios (Ἀπελλαῖος), and the offerings apellaia (ἀπελλαῖα) at the initiation of the young men during the family-festival apellai (ἀπέλλαι). According to some
scholars the words are derived from the Doric word apella (ἀπέλλα), which originally meant "wall," "fence for animals" and later "assembly within the limits of
the square."
</item 9>

<item 10>
Magnus Fiennes
Magnus Fiennes was born in Suffolk, England in 1965, a son of photographer Mark Fiennes and novelist Jennifer Lash. He married Maya Docik in 1995, and they have
two daughters. One of six siblings, he is brother to actors Ralph Fiennes and Joseph Fiennes, and film makers Sophie Fiennes and Martha Fiennes. Another
brother, Jacob, is a conservationist. His foster brother, Michael Emery, is an archaeologist.
</item 10>

<item 11>
Jason and the Argonauts (1963 film)
Men from all over Greece compete for the honor. Because their ship is named the Argo after her builder, Argus (Laurence Naismith), the crew are dubbed the
Argonauts. Among them are Hercules (Nigel Green), Hylas (John Cairney), and Acastus (Gary Raymond), the son of Pelias, sent by his father to sabotage the
voyage.
</item 11>

<item 12>
Alcidice
Alcidice (Ancient Greek: Ἀλκιδίκη) was in Greek mythology the daughter of Aleus, king of Arcadia. She married Salmoneus, king of Elis and bore a daughter, Tyro.
After her death Salmoneus married Sidero.
</item 12>

<item 13>
Alboin
Alboin was probably born in the 530s in Pannonia, the son of Audoin and his wife, Rodelinda. She may have been the niece of King Theodoric and betrothed to
Audoin through the mediation of Emperor Justinian. Like his father, Alboin was raised a pagan, although Audoin had at one point attempted to gain Byzantine
support against his neighbours by professing himself a Christian. Alboin took as his first wife the Christian Chlothsind, daughter of the Frankish King
Chlothar. This marriage, which took place soon after the death of the Frankish ruler Theudebald in 555, is thought to reflect Audoin's decision to distance
himself from the Byzantines, traditional allies of the Lombards, who had been lukewarm when it came to supporting Audoin against the Gepids. The new Frankish
alliance was important because of the Franks' known hostility to the Byzantine empire, providing the Lombards with more than one option.
</item 13>

<item 14>
Greeks
The Denyen seem to have been inhabitants of the city Adana in Cilicia. Pottery similar to that of Mycenae itself has been found in Tarsus of Cilicia and it
seems that some refugees from the Aegean went there after the collapse of the Mycenean civilization. These Cilicians seem to have been called Dananiyim, the
same word as Danaoi who attacked Egypt in 1191 BC along with the Quaouash (or Weshesh) who may be Achaeans. They were also called Danuna according to a Hittite
inscription and the same name is mentioned in the Amarna letters. Julius Pokorny reconstructs the name from the PIE root da:-: "flow, river", da:-nu: "any
moving liquid, drops", da: navo "people living by the river, Skyth. nomadic people (in Rigveda water-demons, fem.Da:nu primordial goddess), in Greek Danaoi,
Egypt. Danuna". It is also possible that the name Danaans is pre-Greek.
</item 14>

<item 15>
Aegialeus (King of Argos)
Aegialeus was identified as one of the Epigoni, who avenged their fathers' disastrous attack on the city of Thebes by retaking the city, by both Pausanias and
Hellanikos. While his father was the only one of the Seven Against Thebes who did not die in the battle, Aegialeus was the only one of the leaders of the
Epigoni who was killed when they retook the city. Laodamas, the son of Eteocles, killed him at Glisas, and he was buried at Pagae in Megaris. Adrastus died of
grief after his son's death, and Diomedes, Adrastus' grandson by his daughter Deipyle, succeeded him. Aegialeus' son was Cyanippus, who took the throne
following the exile of Diomedes. He was worshipped as a hero at Pegae in Megaris, and it was believed that his body had been conveyed thither from Thebes and
been buried there
</item 15>

<item 16>
Excalibur
In Arthurian romance, a number of explanations are given for Arthur's possession of Excalibur. In Robert de Boron's Merlin, the first tale to mention the
``sword in the stone ''motif, Arthur obtained the British throne by pulling a sword from an anvil sitting atop a stone that appeared in a churchyard on
Christmas Eve. In this account, the act could not be performed except by`` the true king,'' meaning the divinely appointed king or true heir of Uther Pendragon.
This sword is thought by many to be the famous Excalibur, and its identity is made explicit in the later Prose Merlin, part of the Lancelot - Grail cycle. This
version also appears in the 1938 Arthurian novel The Sword in the Stone by British author T.H. White, and the Disney adaptation. They both quote the line from
Thomas Malory in the 15th century; ``Whoso Pulleth Out This Sword of this Stone and Anvil, is Rightwise King Born of all England ''. The challenge of drawing a
sword from a stone also appears in the Arthurian legends of Galahad, whose achievement of the task indicates that he is destined to find the Holy Grail,
</item 16>

<item 17>
Pyrrhic victory
"Pyrrhic victory" is named after King Pyrrhus of Epirus, whose army suffered irreplaceable casualties in defeating the Romans at the Battle of Heraclea in 280
BC and the Battle of Asculum in 279 BC, during the Pyrrhic War. After the latter battle, Plutarch relates in a report by Dionysius:
</item 17>

<item 18>
Leo Harris
Leo A. Harris (August 6, 1904 – April 22, 1990) was an American athlete, coach, and athletic director. He played college football at Stanford University,
coached football and basketball at Fresno State College, and was the first athletic director for the University of Oregon, bringing success to a financially
troubled system. He was also known for his handshake deal with Walt Disney that permitted the University of Oregon to use the likeness of Donald Duck as the
basis for its mascot, the Oregon Duck.
</item 18>

<item 19>
Aeson
During Jason's absence, Pelias intended to kill Aeson. However, Aeson committed suicide by drinking bull's blood. His wife killed herself as well, and Pelias
murdered their infant son Promachus.
</item 19>

<item 20>
Cherin
Cherin was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Porrex II and he was
succeeded by his three sons in turn, Fulgenius, Edadus, and Andragius.
</item 20>

<item 21>
Crucifixion of Jesus
An early non-Christian reference to the crucifixion of Jesus is likely to be Mara Bar-Serapion's letter to his son, written sometime after AD 73 but before the
3rd century AD. The letter includes no Christian themes and the author is presumed to be a pagan. The letter refers to the retributions that followed the unjust
treatment of three wise men: Socrates, Pythagoras, and "the wise king" of the Jews. Some scholars see little doubt that the reference to the execution of the
"king of the Jews" is about the crucifixion of Jesus, while others place less value in the letter, given the possible ambiguity in the reference.
</item 21>

<item 22>
Paul Leo
Paul Leo was the youngest son of the Classical Philologist Friedrich Leo (1851-1914) and Cécile Leo née Hensel (1858-1928). Both parents came from families who
were assimilated German Jews, having converted to Lutheranism in the early 19th century. After the death of their father, the family lived in reduced
circumstances that were made worse by the Depression of the 1920s.
</item 22>

<item 23>
Polemon II of Pontus
Polemon II's father died in 8 BC. His mother then married King Archelaus of Cappadocia, and the family had moved to Cappadocia, where Polemon II was raised,
along with his siblings, at the court of his stepfather. Archelaus died in 17, whereupon Polemon II and his mother moved back to Pontus. From 17 until 38,
Polemon II lived as a private citizen in Pontus and assisted his mother in the administration of their realm. When his mother died in 38, Polemon II succeeded
his mother as the sole ruler of Pontus, Colchis and Cilicia.
</item 23>

<item 24>
Kir Fard
Kir Fard was an Armenian Roupenian nobleman who held the fortress of Kalonoros, later known as Alanya, until 1221, when it was besieged by the Seljuq Sultan
Alaeddin Keykubad I. He surrendered his fortress in exchange for the fief of Akşehir, and gave his daughter Hunat Hatun in marriage to Kayqubad, who later
fathered Kaykhusraw II.
</item 24>

<item 25>
Epigoni
In Greek mythology, Epigoni (; from , meaning "offspring") are the sons of the Argive heroes who had fought and been killed in the first Theban war, the subject
of the "Thebaid", in which Polynices and six allies (the Seven Against Thebes) attacked Thebes because Polynices' brother, Eteocles, refused to give up the
throne as promised. The second Theban war, also called the war of the Epigoni, occurred ten years later, when the Epigoni, wishing to avenge the death of their
fathers, attacked Thebes.
</item 25>

<item 26>
Eldol
Eldol () is a legendary king of Britain in Geoffrey of Monmouth's c. 1136 work "Historia Regum Britanniae" ("The History of the Kings of Britain").
</item 26>

<item 27>
Hellenistic period
Antigonus II, a student of Zeno of Citium, spent most of his rule defending Macedon against Epirus and cementing Macedonian power in Greece, first against the
Athenians in the Chremonidean War, and then against the Achaean League of Aratus of Sicyon. Under the Antigonids, Macedonia was often short on funds, the
Pangaeum mines were no longer as productive as under Philip II, the wealth from Alexander's campaigns had been used up and the countryside pillaged by the
Gallic invasion. A large number of the Macedonian population had also been resettled abroad by Alexander or had chosen to emigrate to the new eastern Greek
cities. Up to two thirds of the population emigrated, and the Macedonian army could only count on a levy of 25,000 men, a significantly smaller force than under
Philip II.
</item 27>

<item 28>
Aragorn
Aragorn Middle - Earth character Full Name Aragorn II Elessar Telcontar Race Men Gender Male Kingdoms and Cultures Reunited Kingdom Dúnedain House of Isildur
Númenórean Title (s) King of the Reunited Kingdom Birth 1 March, T.A. 2931 Death 1 March, F.A.
</item 28>

<item 29>
Nick Bottom
Nick Bottom is a character in Shakespeare's "A Midsummer Night's Dream" who provides comic relief throughout the play. A weaver by trade, he is famously known
for getting his head transformed into that of a donkey by the elusive Puck. Bottom and Puck are the only two characters who converse with and progress the three
central stories in the whole play. Puck is first introduced in the fairies' story and creates the drama of the lovers' story by messing up who loves whom, and
places the donkey head on Bottom's in his story. Similarly, Bottom is performing in a play in his story intending it to be presented in the lovers' story, as
well as interacting with Titania in the fairies' story.
</item 29>

<item 30>
Hieronymus of Cardia
He wrote a history of the Diadochi and their descendants, encompassing the period from the death of Alexander to the war with Pyrrhus (323–272 BC), which is one
of the chief authorities used by Diodorus Siculus (xviii.–xx.) and also by Plutarch in his life of Pyrrhus.
</item 30>

<item 31>
Alexandria Bucephalous
Alexandria Bucephalous (also variously known as Alexandria Bucephalus, Alexandria Bucephala, Bucephala, or Bucephalia), was a city founded by Alexander the
Great in memory of his beloved horse Bucephalus. Founded in May 326 BC, the town was located on the Hydaspes (Jhelum River), east of the Indus River. Bucephalus
had died after the Battle of the Hydaspes in 326 BC. The garrison was settled with Greek and Iranian veterans and Pauravas locals. It had large dockyards,
suggesting it was intended as a center of commerce.
</item 31>

<item 32>
Aragorn
2931 Death 1 March, F.A. 120 (age 210) Once Owned Andúril Ring of Barahir Sceptre of Annúminas Notable Aliases Elessar (Elfstone) Telcontar (``Strider '')
Thorongil (`` Eagle of the Star'') Estel (``Hope '') Family Spouse (s) Arwen Parentage Arathorn II and Gilraen; Elrond (foster father) Children Eldarion, at
least two daughters Other Notable Relations Isildur Anárion Elendil Elros Book Appearances The Fellowship of the Ring The Two Towers The Return of the King
Portrayed By Viggo Mortensen Major character in The Fellowship of the Ring The Two Towers The Return of the King Portrayals in adaptations The Lord of the
Rings: The Fellowship of the Ring (film) The Lord of the Rings: The Two Towers (film) The Lord of the Rings: The Return of the King (film)
</item 32>

<item 33>
Golden Fleece
In Greek mythology, the Golden Fleece (Greek: χρυσόμαλλον δέρας chrysómallon déras) is the fleece of the gold - haired winged ram, which was held in Colchis.
The fleece is a symbol of authority and kingship. It figures in the tale of the hero Jason and his crew of Argonauts, who set out on a quest for the fleece by
order of King Pelias, in order to place Jason rightfully on the throne of Iolcus in Thessaly. Through the help of Medea, they acquire the Golden Fleece. The
story is of great antiquity and was current in the time of Homer (eighth century BC). It survives in various forms, among which the details vary.
</item 33>

<item 34>
Porrex II
Porrex II was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Millus and he was
succeeded by his son, Cherin.
</item 34>

<item 35>
Cap of invisibility
In classical mythology, the Cap of Invisibility (Ἅϊδος κυνέην (H) aïdos kuneēn in Greek, lit. dog - skin of Hades) is a helmet or cap that can turn the wearer
invisible. It is also known as the Cap of Hades, Helm of Hades, or Helm of Darkness. Wearers of the cap in Greek myths include Athena, the goddess of wisdom,
the messenger god Hermes, and the hero Perseus. The Cap of Invisibility enables the user to become invisible to other supernatural entities, functioning much
like the cloud of mist that the gods surround themselves in to become undetectable.
</item 35>

<item 36>
Crimthann mac Fidaig
Crimthann Mór, son of Fidach , also written Crimthand Mór, was a semi-mythological king of Munster and High King of Ireland of the 4th century. He gained
territory in Britain and Gaul, but died poisoned by his sister Mongfind. It is possible that he was also recognised as king of Scotland or Alba. As his Gaelic
name means fox, Crimthand Mór mac Fidaig becomes Great Fox, son of Woodsman (Fidach) in English. This Crimthann is to be distinguished from two previous High
Kings of Ireland of the same name, two Kings of Leinster, and another King of Munster, among others. Importantly, he is included in the Baile Chuinn
Chétchathaig (summary), and is thus the last High King of Ireland from Munster until Brian Bóruma, over six hundred years later.
</item 36>

<item 37>
Dione (mythology)
Dione (; "Dios" "She-Zeus" or "dios" "divine one") is the name of four women in ancient Greek mythology, and one in the Phoenician religion described in the
"Sanchuniathon". "Dione" is translated as "Goddess", and given the same etymological derivation as the names "Zeus", "Diana", et al. Very little information
exists about these nymphs or goddesses, although at least one is described as beautiful and is sometimes associated with water or the sea. Perhaps this same one
was worshiped as a mother goddess who presided over the oracle at Dodona, Greece and was called the mother of Aphrodite.
</item 37>

<item 38>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 38>

<item 39>
Peredurus
Peredurus () is a legendary king of the Britons in Geoffrey of Monmouth's pseudohistorical chronicle "Historia Regum Britanniae". According to Geoffrey, he was
the youngest son of King Morvidus and brother of Gorbonianus, Archgallo, Elidurus, and Ingenius.
</item 39>

<item 40>
Virgil
In the Middle Ages, Virgil's reputation was such that it inspired legends associating him with magic and prophecy. From at least the 3rd century, Christian
thinkers interpreted Eclogues 4, which describes the birth of a boy ushering in a golden age, as a prediction of Jesus' birth. As such, Virgil came to be seen
on a similar level as the Hebrew prophets of the Bible as one who had heralded Christianity.
</item 40>

<item 41>
Artystone
Artystone (Greek Ἀρτυστώνη "Artystone"; Elamite "Ir-taš-du-na", "Ir-da-iš-du-na"; from Old Persian *"Artastūnā", "pillar of Arta, the deified true") was a
Persian princess, daughter of king Cyrus the Great, and sister or half-sister of Cambyses II, Atossa and Smerdis (Bardiyā). Along with Atossa and her niece
Parmys, Artystone married king Darius I. It is argued that by marrying the female offspring of Cyrus, the founder of the empire, the new king aimed to prevent
his rule from being contested.
</item 41>

<item 42>
Aragorn
Aragorn II, son of Arathorn is a fictional character from J. R. R. Tolkien's legendarium. He is one of the main protagonists of "The Lord of the Rings". Aragorn
was a Ranger of the North, first introduced with the name Strider at Bree, as the Hobbits continued to call him throughout "The Lord of the Rings". He was
eventually revealed to be the heir of Isildur and rightful claimant to the thrones of Arnor and Gondor. He was also a confidant of Gandalf and an integral part
of the quest to destroy the One Ring and defeat the Dark Lord Sauron.
</item 42>

<item 43>
Hellenistic period
Astronomers like Hipparchus (c. 190 – c. 120 BC) built upon the measurements of the Babylonian astronomers before him, to measure the precession of the Earth.
Pliny reports that Hipparchus produced the first systematic star catalog after he observed a new star (it is uncertain whether this was a nova or a comet) and
wished to preserve astronomical record of the stars, so that other new stars could be discovered. It has recently been claimed that a celestial globe based on
Hipparchus's star catalog sits atop the broad shoulders of a large 2nd-century Roman statue known as the Farnese Atlas. Another astronomer, Aristarchos of Samos
developed a heliocentric system.
</item 43>

<item 44>
Tintin and the Golden Fleece
Tintin and the Golden Fleece (in the original French, "Tintin et le Mystère de La Toison d'or", meaning "Tintin and the Mystery of the Golden Fleece") is a film
first released in France on 6 December 1961. Featuring characters from "The Adventures of Tintin" comic book series written and drawn by the Belgian
writer-artist Hergé, it was a live-action film with actors made-up to look like the characters and featured an original storyline not based on any of the books.
</item 44>

<item 45>
Neck Amphora by Exekias (Berlin F 1720)
The Neck Amphora by Exekias ia a neck amphora in the black figure style by the Attic vase painter and potter Exekias. It is found in the possession of the
Antikensammlung Berlin under the inventory number "F 1720" and is on display in the Altes Museum. It depicts Herakles' battle with the Nemean lion on one side
and the sons of Theseus on the other (their earliest appearance in Athenian art). The amphora could only be restored for the first time almost a hundred and
fifty years after its original discovery due to negligence and political difficulties.
</item 45>

<item 46>
Athanasius of Alexandria
Conflict with Arius and Arianism as well as successive Roman emperors shaped Athanasius's career. In 325, at the age of 27, Athanasius began his leading role
against the Arians as his bishop's assistant during the First Council of Nicaea. Roman emperor Constantine the Great had convened the council in May–August 325
to address the Arian position that the Son of God, Jesus of Nazareth, is of a distinct substance from the Father. Three years after that council, Athanasius
succeeded his mentor as archbishop of Alexandria. In addition to the conflict with the Arians (including powerful and influential Arian churchmen led by
Eusebius of Nicomedia), he struggled against the Emperors Constantine, Constantius II, Julian the Apostate and Valens. He was known as "Athanasius Contra
Mundum" (Latin for Athanasius Against the World).
</item 46>

<item 47>
Herodes Atticus
Herodes Atticus (, "Hērōidēs ho Attikos"; 177), or Atticus Herodes, was a distinguished and rich Greek aristocrat and sophist who served as a Roman senator.
Appointed consul at Rome in 143, he was the first Greek to hold the rank of "consul ordinarius", as opposed to "consul suffectus". In Latin, his full name was
given as Lucius Vibullius Hipparchus Tiberius Claudius Atticus Herodes (). According to Philostratus, Herodes Atticus was a notable proponent of the Second
Sophistic. M.I. Finley described Herodes Atticus as "patron of the arts and letters (and himself a writer and scholar of importance), public benefactor on an
imperial scale, not only in Athens but elsewhere in Greece and Asia Minor, holder of many important posts, friend and kinsman of emperors."
</item 47>

<item 48>
Greeks
Notable Greek seafarers include people such as Pytheas of Marseilles, Scylax of Caryanda who sailed to Iberia and beyond, Nearchus, the 6th century merchant and
later monk Cosmas Indicopleustes (Cosmas who sailed to India) and the explorer of the Northwestern passage Juan de Fuca. In later times, the Romioi plied the
sea-lanes of the Mediterranean and controlled trade until an embargo imposed by the Roman Emperor on trade with the Caliphate opened the door for the later
Italian pre-eminence in trade.
</item 48>

<item 49>
Gomer
Gomer (גֹּמֶר, Standard Hebrew "Gómer", Tiberian Hebrew "Gōmer", ; ) was the eldest son of Japheth (and of the Japhetic line), and father of Ashkenaz, Riphath,
and Togarmah, according to the "Table of Nations" in the Hebrew Bible (Genesis 10).
</item 49>

<item 50>
Greeks
In Homer's Iliad, the names Danaans (or Danaoi: Δαναοί) and Argives (Argives: Αργείοι) are used to designate the Greek forces opposed to the Trojans. The myth
of Danaus, whose origin is Egypt, is a foundation legend of Argos. His daughters Danaides, were forced in Tartarus to carry a jug to fill a bathtub without a
bottom. This myth is connected with a task that can never be fulfilled (Sisyphos) and the name can be derived from the PIE root *danu: "river". There is not any
satisfactory theory on their origin. Some scholars connect Danaans with the Denyen, one of the groups of the sea peoples who attacked Egypt during the reign of
Ramesses III (1187-1156 BCE). The same inscription mentions the Weshesh who might have been the Achaeans. The Denyen seem to have been inhabitants of the city
Adana in Cilicia.
</item 50>
=== END ITEM id=e1e9d5c5c4390580 ===

=== ITEM id=d2cf4b3ae107d4d4 ===
Gold sentences and facts:
Sentence 0: Navardún is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 54 inhabitants.
  Fact 0.0: Navardún is a municipality located in the province of Zaragoza.
  Fact 0.1: Navardún is located in Aragon, Spain.
  Fact 0.2: According to the 2004 census (INE), the Navardún municipality has a population of 54 inhabitants.
Sentence 1: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous Conciergerie, former palace of the kings of France, in Paris.
  Fact 1.0: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite.
  Fact 1.1: The Palais des Papes and the Royal palace of Olite were built during the 13th and 14th centuries for the kings of Navarre.
  Fact 1.2: The Malbork Castle was built for the master of the Teutonic order.
  Fact 1.3: The Malbork Castle is an example of Brick Gothic architecture.
  Fact 1.4: Partial survivals of former royal residences include the Doge's Palace of Venice.
  Fact 1.5: Partial survivals of former royal residences include the Palau de la Generalitat in Barcelona.
  Fact 1.6: The Palau de la Generalitat was built in the 15th century for the kings of Aragon.
  Fact 1.7: Partial survivals of former royal residences include the famous Conciergerie, former palace of the kings of France, in Paris.
Sentence 2: Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and with him the rule of the House of Barcelona came to an end.
  Fact 2.0: Martin the Humane (29 July 1356 – 31 May 1410) was also called the Elder and the Ecclesiastic.
  Fact 2.1: Martin the Humane was King of Aragon, Valencia, Sardinia and Corsica.
  Fact 2.2: Martin the Humane was Count of Barcelona from 1396.
  Fact 2.3: Martin the Humane was King of Sicily from 1409 as Martin II.
  Fact 2.4: Martin the Humane failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna.
  Fact 2.5: The failure to secure Frederic's accession ended the rule of the House of Barcelona.

Retrieved items:
<item 1>
Josep Domènech i Estapà
Catalana de Gas i electricitat building and water tower (1908), the Church of Our Lady of Carmen (Església de la Mare de Déu del Carme) and Carmelite convent
(1910-1921, finished by his son Josep Domènech i Mansana) and Magoria station (1912). He also headed the construction of the Hospital Clínic (1895-1906), based
on a design by Ignasi C. Bartrolí (1881). In the town of Viladrau, he built the Hotel Bofill (1898).
</item 1>

<item 2>
Josep Domènech i Estapà
His works in Barcelona include the church of Sant Andreu del Palomar (1881, with Pere Falqués), Teatre Poliorama and Reial Acadèmia de les Ciències (1883),
Palau de la Justícia - Palace of Justice courthouse (1887-1908, with Enric Sagnier i Villavecchia), Palau Montaner, now the Delegación del Gobierno Español
(Delegation of the Spanish Government) in Barcelona (1889-1896, with Lluís Domènech i Montaner), the University of Barcelona's Faculty of Medicine (1904),
Modelo prison (1904, with Salvador Vinyals i Sabaté), the Amparo de Santa Lucía / Empar de Santa Llúcia home for the blind, which eventually became the Museu de
la Ciència de Barcelona, now known as CosmoCaixa Barcelona (1904-1909), the Fabra Observatory (1906), Catalana de Gas i electricitat building and water tower
(1908),
</item 2>

<item 3>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 3>

<item 4>
Museu d'Art Jaume Morera
The Museu d'Art Jaume Morera (Jaume Morera Art Museum) is a museum in Lleida (Catalonia) created by the Diputació de Lleida and the Lleida City Council ("La
Paeria") with the collaboration of the painter Jaume Morera i Galícia. It is the museum of modern and contemporary art of the city of Lleida. Today is
municipally owned and receives financial support from the "Diputació de Lleida" and the Department of Culture of the Generalitat of Catalonia. Its entrance is
free.
</item 4>

<item 5>
Gothic architecture
The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the
kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal
residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous
Conciergerie, former palace of the kings of France, in Paris.
</item 5>

<item 6>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 6>

<item 7>
Palau Güell
The Palau Güell (, ) is a mansion designed by the architect Antoni Gaudí for the industrial tycoon Eusebi Güell and built between 1886 and 1888. It is situated
on the Carrer Nou de la Rambla, in the El Raval neighbourhood of the city of Barcelona in Catalonia, Spain. It is part of the UNESCO World Heritage Site "Works
of Antoni Gaudí".
</item 7>

<item 8>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 8>

<item 9>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 9>

<item 10>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 10>
=== END ITEM id=d2cf4b3ae107d4d4 ===
