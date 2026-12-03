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

This file has 5 items.

=== ITEM id=bba648946bf3c96d ===
Gold sentences and facts:
Sentence 0: For the ancient Egyptians, green had very positive associations. The hieroglyph for green represented a growing papyrus sprout, showing the close connection between green, vegetation, vigor and growth. In wall paintings, the ruler of the underworld, Osiris, was typically portrayed with a green face, because green was the symbol of good health and rebirth. Palettes of green facial makeup, made with malachite, were found in tombs. It was worn by both the living and dead, particularly around the eyes, to protect them from evil. Tombs also often contained small green amulets in the shape of scarab beetles made of malachite, which would protect and give vigor to the deceased. It also symbolized the sea, which was called the "Very Green."
  Fact 0.0: For the ancient Egyptians, green had very positive associations.
  Fact 0.1: The hieroglyph for green represented a growing papyrus sprout.
  Fact 0.2: The hieroglyph for green showed the close connection between green, vegetation, vigor and growth.
  Fact 0.3: In wall paintings, Osiris, the ruler of the underworld, was typically portrayed with a green face.
  Fact 0.4: Green was the symbol of good health and rebirth for the ancient Egyptians.
  Fact 0.5: Palettes of green facial makeup, made with malachite, were found in tombs.
  Fact 0.6: Green facial makeup was worn by both the living and the dead, particularly around the eyes.
  Fact 0.7: Green facial makeup was worn to protect the wearer from evil.
  Fact 0.8: Tombs often contained small green malachite amulets in the shape of scarab beetles.
  Fact 0.9: The green malachite scarab amulets would protect and give vigor to the deceased.
  Fact 0.10: Green also symbolized the sea, which was called the 'Very Green.'
Sentence 1: Hapi, sometimes transliterated as Hapy, is one of the Four sons of Horus in ancient Egyptian religion, depicted in funerary literature as protecting the throne of Osiris in the Underworld. Hapi was the son of Heru-ur and Isis or Serqet. He is not to be confused with another god of the same name. He is commonly depicted with the head of a hamadryas baboon, and is tasked with protecting the lungs of the deceased, hence the common depiction of a hamadryas baboon head sculpted as the lid of the canopic jar that held the lungs. Hapi is in turn protected by the goddess Nephthys. When his image appears on the side of a coffin, he is usually aligned with the side intended to face north. When embalming practices changed during the Third Intermediate Period and the mummified organs were placed back inside the body, an amulet of Hapi would be included in the body cavity.
  Fact 1.0: Hapi, sometimes transliterated as Hapy, is one of the Four sons of Horus in ancient Egyptian religion.
  Fact 1.1: Hapi is depicted in funerary literature as protecting the throne of Osiris in the Underworld.
  Fact 1.2: Hapi was the son of Heru-ur and Isis or Serqet.
  Fact 1.3: Hapi is not to be confused with another god of the same name.
  Fact 1.4: Hapi is commonly depicted with the head of a hamadryas baboon.
  Fact 1.5: Hapi is tasked with protecting the lungs of the deceased.
  Fact 1.6: The hamadryas baboon head depicting Hapi is commonly sculpted as the lid of the canopic jar that held the lungs.
  Fact 1.7: Hapi is protected by the goddess Nephthys.
  Fact 1.8: When Hapi's image appears on the side of a coffin, he is usually aligned with the side intended to face north.
  Fact 1.9: When embalming practices changed during the Third Intermediate Period, the mummified organs were placed back inside the body.
  Fact 1.10: After that change, an amulet of Hapi would be included in the body cavity.

Retrieved items:
<item 1>
Pinedjem I
Pinedjem I was the High Priest of Amun at Thebes in Ancient Egypt from 1070 to 1032 BC and the "de facto" ruler of the south of the country from 1054 BC. He was
the son of the High Priest Piankh. However, many Egyptologists today believe that the succession in the Amun priesthood actually ran from Piankh to Herihor to
Pinedjem I.
</item 1>

<item 2>
The Reaper (Grave Digger album)
The Reaper is the fifth studio album by the German Power metal and speed metal band Grave Digger. It was released on 2 November 1993 for the label GUN Records.
This was the band's return after a long , released seven years after their previous album "Stronger Than Ever".
</item 2>

<item 3>
Ancient Egyptian agriculture
The civilization of Ancient Egypt was indebted to the Nile River and its dependable seasonal flooding. The river's predictability and the fertile soil allowed
the Egyptians to build an empire on the basis of great agricultural wealth. Egyptians are credited as being one of the first groups of people to practice
agriculture on a large scale. This was possible because of the ingenuity of the Egyptians as they developed basin irrigation. Their farming practices allowed
them to grow staple food crops, especially grains such as wheat and barley, and industrial crops, such as flax and papyrus.
</item 3>

<item 4>
Ramose and the Tomb Robbers
Ramose and the Tomb Robbers is a 2003 historical novel by British-born Australian author Carole Wilkinson. It is set in ancient Egypt.
</item 4>

<item 5>
Hellenistic period
The worship of dynastic ruler cults was also a feature of this period, most notably in Egypt, where the Ptolemies adopted earlier Pharaonic practice, and
established themselves as god-kings. These cults were usually associated with a specific temple in honor of the ruler such as the Ptolemaieia at Alexandria and
had their own festivals and theatrical performances. The setting up of ruler cults was more based on the systematized honors offered to the kings (sacrifice,
proskynesis, statues, altars, hymns) which put them on par with the gods (isotheism) than on actual belief of their divine nature. According to Peter Green,
these cults did not produce genuine belief of the divinity of rulers among the Greeks and Macedonians. The worship of Alexander was also popular, as in the long
lived cult at Erythrae and of course, at Alexandria, where his tomb was located.
</item 5>

<item 6>
The Pharaohs' Woman
The Pharaohs' Woman () is a 1960 historical period drama film directed by Victor Tourjansky and starring John Drew Barrymore. The film is set in Ancient Egypt
during the 31st century BCE (shortly after the unification of Upper and Lower Egypt) and pertains to a love story set against the backdrop of a power struggle
between a prince of the former ruling dynasty of Lower Egypt and the new overlords from Upper Egypt. It was the first feature film shot in Techniscope.
</item 6>

<item 7>
Egypt
On 18 January 2014, the interim government successfully institutionalised a more secular constitution. The president is elected to a four-year term and may
serve 2 terms. The parliament may impeach the president. Under the constitution, there is a guarantee of gender equality and absolute freedom of thought. The
military retains the ability to appoint the national Minister of Defence for the next 8 years. Under the constitution, political parties may not be based on
"religion, race, gender or geography".
</item 7>

<item 8>
North African elephant
The North African elephant ("Loxodonta africana pharaohensis") was a subspecies of the African bush elephant ("Loxodonta africana"), or possibly a separate
elephant species, that existed in North Africa, north of the Sahara, until becoming extinct in Roman times. These were the famous war elephants used by Carthage
in the Punic Wars, their conflict with the Roman Republic. Although the subspecies has been formally described, it has not been widely recognized by
taxonomists. Other names for this animal include the "North African forest elephant", "Carthaginian elephant", and "Atlas elephant". Originally, its natural
range probably extended across North Africa and down to the present Sudanese and Eritrean coasts.
</item 8>

<item 9>
La naissance d'Osiris
La naissance d'Osiris, ou La fête Pamilie ("The Birth of Osiris, or The Festival of Pamylia") is a one-act opera by Jean-Philippe Rameau, first performed on 12
October 1754 at Fontainebleau to celebrate the birth of the future King Louis XVI. The libretto is by Rameau's frequent collaborator Louis de Cahusac. Cahusac
styled the work a "ballet allégorique" ("allegorical ballet"), but it is usually categorised as an "acte de ballet". Its slender plot tells of Jupiter's
announcement to a group of Egyptian shepherds of the birth of the god Osiris, who symbolises the baby prince. The piece may have started life as part of a
larger work, "Les beaux jours de l'Amour", an "opéra-ballet" Rameau and Cahusac planned but never completed for reasons which are still uncertain.
</item 9>

<item 10>
Muammar Gaddafi
After Nasser died in November 1970, his successor, Anwar Sadat, suggested that rather than a unified state, they create a political federation, implemented in
April 1971; in doing so, Egypt, Syria and Sudan got large grants of Libyan oil money. In February 1972, Gaddafi and Sadat signed an unofficial charter of
merger, but it was never implemented as relations broke down the following year. Sadat became increasingly wary of Libya's radical direction, and the September
1973 deadline for implementing the Federation passed by with no action taken.
</item 10>

<item 11>
Green
For the ancient Egyptians, green had very positive associations. The hieroglyph for green represented a growing papyrus sprout, showing the close connection
between green, vegetation, vigor and growth. In wall paintings, the ruler of the underworld, Osiris, was typically portrayed with a green face, because green
was the symbol of good health and rebirth. Palettes of green facial makeup, made with malachite, were found in tombs. It was worn by both the living and dead,
particularly around the eyes, to protect them from evil. Tombs also often contained small green amulets in the shape of scarab beetles made of malachite, which
would protect and give vigor to the deceased. It also symbolized the sea, which was called the "Very Green."
</item 11>

<item 12>
Egypt
Egypt also hosts an unknown number of refugees and asylum seekers, estimated to be between 500,000 and 3 million. There are some 70,000 Palestinian refugees,
and about 150,000 recently arrived Iraqi refugees, but the number of the largest group, the Sudanese, is contested.[nb 1] The once-vibrant and ancient Greek and
Jewish communities in Egypt have almost disappeared, with only a small number remaining in the country, but many Egyptian Jews visit on religious or other
occasions and tourism. Several important Jewish archaeological and historical sites are found in Cairo, Alexandria and other cities.
</item 12>

<item 13>
Mark Lehner
Mark Lehner is an American archaeologist with more than 30 years of experience excavating in Egypt. He was born in North Dakota in 1950. His approach, as
director of Ancient Egypt Research Associates (AERA), is to conduct interdisciplinary archaeological investigation. Every excavated object is examined by
specialists to create an overall picture of an archaeological site—from the buildings down to the pollen spores. His international team currently runs the Giza
Plateau Mapping Project, excavating and mapping the ancient city of the builders of the Giza pyramid complex, which dates to the fourth dynasty of Egypt. He
discovered that Pyramid G1-a, one of the subsidiary pyramids of the Great Pyramid, belonged to Hetepheres I; it was originally thought to belong to Queen
Meritites I.
</item 13>

<item 14>
Upper and Lower Egypt
The two kingdoms of Upper and Lower Egypt were united c. 3000 BC, but each maintained its own regalia: the hedjet or White Crown for Upper Egypt and the deshret
or Red Crown for Lower Egypt. Thus, the pharaohs were known as the rulers of the Two Lands, and wore the pschent, a double crown, each half representing
sovereignty of one of the kingdoms. Ancient Egyptian tradition credited Menes, now believed to be the same as Narmer, as the king who united Upper and Lower
Egypt. On the Narmer Palette the king is depicted wearing the Red Crown in one scene and the White crown in another, and thereby showing his rule over both
Lands.
</item 14>

<item 15>
Ancient Egyptian deities
The first written evidence of deities in Egypt comes from the Early Dynastic Period (c. 3100–2686 BC). Deities must have emerged sometime in the preceding
Predynastic Period (before 3100 BC) and grown out of prehistoric religious beliefs. Predynastic artwork depicts a variety of animal and human figures. Some of
these images, such as stars and cattle, are reminiscent of important features of Egyptian religion in later times, but in most cases there is not enough
evidence to say whether the images are connected with deities. As  Egyptian society grew more sophisticated, clearer signs of religious activity appeared. The
earliest known temples appeared in the last centuries of the predynastic era, along with images that resemble the iconographies of known deities: the falcon
that represents Horus and several other gods, the crossed arrows that stand for Neith, and the enigmatic "Set animal" that represents Set.
</item 15>

<item 16>
Hapi (Son of Horus)
Hapi, sometimes transliterated as Hapy, is one of the Four sons of Horus in ancient Egyptian religion, depicted in funerary literature as protecting the throne
of Osiris in the Underworld. Hapi was the son of Heru-ur and Isis or Serqet. He is not to be confused with another god of the same name. He is commonly depicted
with the head of a hamadryas baboon, and is tasked with protecting the lungs of the deceased, hence the common depiction of a hamadryas baboon head sculpted as
the lid of the canopic jar that held the lungs. Hapi is in turn protected by the goddess Nephthys. When his image appears on the side of a coffin, he is usually
aligned with the side intended to face north. When embalming practices changed during the Third Intermediate Period and the mummified organs were placed back
inside the body, an amulet of Hapi would be included in the body cavity.
</item 16>

<item 17>
History of medicine
The earliest known physician is also credited to ancient Egypt: Hesy - Ra, ``Chief of Dentists and Physicians ''for King Djoser in the 27th century BCE. Also,
the earliest known woman physician, Peseshet, practiced in Ancient Egypt at the time of the 4th dynasty. Her title was`` Lady Overseer of the Lady Physicians.''
In addition to her supervisory role, Peseshet trained midwives at an ancient Egyptian medical school in Sais.
</item 17>

<item 18>
Religion in ancient Rome
In the wake of religious riots in Egypt, the emperor Decius decreed that all subjects of the Empire must actively seek to benefit the state through witnessed
and certified sacrifice to "ancestral gods" or suffer a penalty: only Jews were exempt. Decius' edict appealed to whatever common mos maiores might reunite a
politically and socially fractured Empire and its multitude of cults; no ancestral gods were specified by name. The fulfillment of sacrificial obligation by
loyal subjects would define them and their gods as Roman. Roman oaths of loyalty were traditionally collective; the Decian oath has been interpreted as a design
to root out individual subversives and suppress their cults, but apostasy was sought, rather than capital punishment. A year after its due deadline, the edict
expired.
</item 18>

<item 19>
Kubera
Originally described as the chief of evil spirits in Vedic - era texts, Kubera acquired the status of a Deva (god) only in the Purana s and the Hindu epics. The
scriptures describe that Kubera once ruled Lanka, but was overthrown by his demon half - brother Ravana, later settling in the city of Alaka in the Himalayas.
Descriptions of the ``glory ''and`` splendours'' of Kubera's city are found in many scriptures.
</item 19>

<item 20>
Greeks
In Homer's Iliad, the names Danaans (or Danaoi: Δαναοί) and Argives (Argives: Αργείοι) are used to designate the Greek forces opposed to the Trojans. The myth
of Danaus, whose origin is Egypt, is a foundation legend of Argos. His daughters Danaides, were forced in Tartarus to carry a jug to fill a bathtub without a
bottom. This myth is connected with a task that can never be fulfilled (Sisyphos) and the name can be derived from the PIE root *danu: "river". There is not any
satisfactory theory on their origin. Some scholars connect Danaans with the Denyen, one of the groups of the sea peoples who attacked Egypt during the reign of
Ramesses III (1187-1156 BCE). The same inscription mentions the Weshesh who might have been the Achaeans. The Denyen seem to have been inhabitants of the city
Adana in Cilicia.
</item 20>

<item 21>
Egypt
Cairo University is ranked as 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking) and 551-600 according to QS World University
Rankings. American University in Cairo is ranked as 360 according to QS World University Rankings and Al-Azhar University, Alexandria University and Ain Shams
University fall in the 701+ range. Egypt is currently opening new research institutes for the aim of modernising research in the nation, the most recent example
of which is Zewail City of Science and Technology.
</item 21>

<item 22>
Cats in ancient Egypt
Cats (Felis silvestris catus), known in ancient Egypt as ``Mau '', were considered sacred in ancient Egyptian society. Based on recent DNA comparisons of living
species, it has been estimated that cats were first domesticated from the Middle Eastern subspecies of the wildcat about 10,000 years ago in the Fertile
Crescent. Thousands of years later, the peoples in what would later be Upper and Lower Egypt had a religion centering on the worship of animals, including cats.
</item 22>

<item 23>
Osorkon III
Usermaatre Setepenamun Osorkon III Si-Ese was Pharaoh of Egypt in the 8th Century BC. He is the same person as the Crown Prince and High Priest of Amun Osorkon
B, son of Takelot II by his Great Royal Wife Karomama II. Prince Osorkon B is best attested by his Chronicle—which consists of a series of texts documenting his
activities at Thebes—on the Bubastite Portal at Karnak.  He later reigned as king Osorkon III in Upper Egypt for twenty-eight years after defeating the rival
forces of Pedubast I/Shoshenq VI who had apparently resisted the authority of his father here. Osorkon ruled the last five years of his reign in coregency with
his son, Takelot III, according to Karnak Nile Level Text No. 13. Osorkon III's formal titulary was long and elaborate: Usermaatre Setepenamun, Osorkon Si-Ese
Meryamun, Netjer-Heqa-waset.
</item 23>

<item 24>
Ahmose-Henuttamehu
Ahmose-Henuttamehu was a daughter of Pharaoh Seqenenre Tao by his sister-wife Ahmose Inhapy. She was probably married to her half-brother Pharaoh Ahmose I,
since her titles include King’s Wife ("hmt-nisw"), Great King’s Wife ("hmt-niswt-wrt"), King’s Daughter ("s3t-niswt") and King’s Sister ("snt-niswt").
Ahmose-Henuttamehu was a half-sister to the Great Royal Wife and God's Wife of Amun Ahmose-Nefertari.
</item 24>

<item 25>
Hetepheres II
During the reign of Khufu, Hetepheres II married her brother, the Crown Prince Kawab, with whom she had at least one child, a daughter named Meresankh III.
After the death of her first husband, she married another of her brothers, Djedefra who later succeeded Khufu as king of Egypt.
</item 25>

<item 26>
Egypt
Ethnic Egyptians are by far the largest ethnic group in the country, constituting 91% of the total population. Ethnic minorities include the Abazas, Turks,
Greeks, Bedouin Arab tribes living in the eastern deserts and the Sinai Peninsula, the Berber-speaking Siwis (Amazigh) of the Siwa Oasis, and the Nubian
communities clustered along the Nile. There are also tribal Beja communities concentrated in the south-eastern-most corner of the country, and a number of Dom
clans mostly in the Nile Delta and Faiyum who are progressively becoming assimilated as urbanisation increases.
</item 26>

<item 27>
Peredurus
Peredurus () is a legendary king of the Britons in Geoffrey of Monmouth's pseudohistorical chronicle "Historia Regum Britanniae". According to Geoffrey, he was
the youngest son of King Morvidus and brother of Gorbonianus, Archgallo, Elidurus, and Ingenius.
</item 27>

<item 28>
Aegialeus (King of Argos)
Aegialeus was identified as one of the Epigoni, who avenged their fathers' disastrous attack on the city of Thebes by retaking the city, by both Pausanias and
Hellanikos. While his father was the only one of the Seven Against Thebes who did not die in the battle, Aegialeus was the only one of the leaders of the
Epigoni who was killed when they retook the city. Laodamas, the son of Eteocles, killed him at Glisas, and he was buried at Pagae in Megaris. Adrastus died of
grief after his son's death, and Diomedes, Adrastus' grandson by his daughter Deipyle, succeeded him. Aegialeus' son was Cyanippus, who took the throne
following the exile of Diomedes. He was worshipped as a hero at Pegae in Megaris, and it was believed that his body had been conveyed thither from Thebes and
been buried there
</item 28>

<item 29>
An-Nekhel Fortress
The Fortress of an-Nekhel is a Ksar (castle) located in the Nekhel Municipality of the Sinai Peninsula in Egypt. It holds a strategic location at the exact
center of the peninsula. Excavations at the site have revealed remains dating from Ancient Egypt. It has historically been an important stop and staging ground
for Muslim pilgrims undertaking the Hajj or Umra, holy Muslim pilgrimages.
</item 29>

<item 30>
Beyond the Grave
Beyond the Grave is the fourth book in "The 39 Clues" series first published in June 2, 2009 and written by Jude Watson. Thematically the novel uses Biblical
knowledge, prophecy, and spiritual topics to explore the afterlife. Amy and Dan Cahill, the protagonists, travel to Egypt because of a clue they discovered in
"The Sword Thief". The symbols in the middle of the book translate "Alistair was there the night they died."
</item 30>

<item 31>
Egypt
The Byzantines were able to regain control of the country after a brief Sasanian Persian invasion early in the 7th century amidst the Byzantine–Sasanian War of
602–628 during which they established a new short-lived province for ten years known as Sasanian Egypt, until 639–42, when Egypt was invaded and conquered by
the Islamic Empire by the Muslim Arabs. When they defeated the Byzantine Armies in Egypt, the Arabs brought Sunni Islam to the country. Early in this period,
Egyptians began to blend their new faith with indigenous beliefs and practices, leading to various Sufi orders that have flourished to this day. These earlier
rites had survived the period of Coptic Christianity.
</item 31>

<item 32>
Hellenistic period
Ptolemy's family ruled Egypt until the Roman conquest of 30 BC. All the male rulers of the dynasty took the name Ptolemy. Ptolemaic queens, some of whom were
the sisters of their husbands, were usually called Cleopatra, Arsinoe or Berenice. The most famous member of the line was the last queen, Cleopatra VII, known
for her role in the Roman political battles between Julius Caesar and Pompey, and later between Octavian and Mark Antony. Her suicide at the conquest by Rome
marked the end of Ptolemaic rule in Egypt though Hellenistic culture continued to thrive in Egypt throughout the Roman and Byzantine periods until the Muslim
conquest.
</item 32>

<item 33>
Egypt
With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and
Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square
kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely
inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other
major cities in the Nile Delta.
</item 33>

<item 34>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 34>

<item 35>
Ashur-nirari V
Ashur-nirari V was a son of Adad-nirari III, and preceded by his brother, Ashur-dan III. He inherited a difficult situation from his predecessor. The Assyrian
rulership was severely limited by the influence of court dignitaries, particularly that of Shamshi-ilu, who was the commander-in-chief (turtanu). According to
the eponym canon, for four years the king was compelled to stay "in the land." It was customary for the Assyrian king to campaign every year, and such an
indication usually meant the kingship had been seriously weakened. In his fourth and fifth regnal years, however, he campaigned to Namri (Namar). In 746 BC, a
revolt broke out again, and in the following year the throne was seized by Tiglath-Pileser III, who may have been his brother or his son, or, alternatively, a
usurper with no relationship to the previous royal house at all.
</item 35>

<item 36>
Flooding of the Nile
The flooding of the Nile (Arabic: عيد وفاء النيل ‎, translit. eid wafa al - nayl) has been an important natural cycle in Egypt since ancient times. It is
celebrated by Egyptians as an annual holiday for two weeks starting August 15, known as Wafaa El - Nil. It is also celebrated in the Coptic Church by
ceremonially throwing a martyr's relic into the river, hence the name, The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba `al - shahīd ‎). Ancient
Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
</item 36>

<item 37>
History of timekeeping devices
The oldest known sundial is from Egypt; it dates back to around 1500 BC (19th Dynasty), and was discovered in the Valley of the Kings in 2013. Sundials have
their origin in shadow clocks, which were the first devices used for measuring the parts of a day. Ancient Egyptian obelisks, constructed about 3500 BC, are
also among the earliest shadow clocks.
</item 37>

<item 38>
Oxyrhynchus
For more than 1000 years, the inhabitants of Bahnasa dumped garbage at a series of sites out in the desert sands beyond the town limits. The fact that the town
was built on a canal rather than on the Nile itself was important, because this meant that the area did not flood every year with the rising of the river, as
did the districts along the riverbank. When the canals dried up, the water table fell and never rose again. The area west of the Nile has virtually no rain, so
the garbage dumps of Oxyrhynchus were gradually covered with sand and were forgotten for another 1000 years.
</item 38>

<item 39>
History of Rome
After 650 BC, the Etruscans became dominant in Italy and expanded into north - central Italy. Roman tradition claimed that Rome had been under the control of
seven kings from 753 to 509 BC beginning with the mythical Romulus who was said to have founded the city of Rome along with his brother Remus. The last three
kings were said to be Etruscan (at least partially) -- namely Tarquinius Priscus, Servius Tullius and Tarquinius Superbus. (Priscus is said by the ancient
literary sources to be the son of a Greek refugee and an Etruscan mother.) Their names refer to the Etruscan town of Tarquinia.
</item 39>

<item 40>
Ministry of Finance (Egypt)
The Ministry of Finance of Egypt is part of the Cabinet of Egypt. It is responsible for increasing the rate of economic growth and job creation, thus
contributing to raising the standard of living of the individual and society as a whole. The current minister is Amr El-Garhy. It is located in Ministry of
Finance Towers, Nasr City.
</item 40>

<item 41>
Gamal Abdel Nasser
During the presidential referendum in Egypt, Nasser was re-elected to a second term as UAR president and took his oath on 25 March 1965. He was the only
candidate for the position, with virtually all of his political opponents forbidden by law from running for office, and his fellow party members reduced to mere
followers. That same year, Nasser had the Muslim Brotherhood chief ideologue Sayyed Qutb imprisoned. Qutb was charged and found guilty by the court of plotting
to assassinate Nasser, and was executed in 1966. Beginning in 1966, as Egypt's economy slowed and government debt became increasingly burdensome, Nasser began
to ease state control over the private sector, encouraging state-owned bank loans to private business and introducing incentives to increase exports. During the
60's, the Egyptian economy went from sluggishness to the verge of collapse, the society became less free, and Nasser's appeal waned considerably.
</item 41>

<item 42>
Gamal Abdel Nasser
By the end of 1957, Nasser nationalized all remaining British and French assets in Egypt, including the tobacco, cement, pharmaceutical, and phosphate
industries. When efforts to offer tax incentives and attract outside investments yielded no tangible results, he nationalized more companies and made them a
part of his economic development organization. He stopped short of total government control: two-thirds of the economy was still in private hands. This effort
achieved a measure of success, with increased agricultural production and investment in industrialization. Nasser initiated the Helwan steelworks, which
subsequently became Egypt's largest enterprise, providing the country with product and tens of thousands of jobs. Nasser also decided to cooperate with the
Soviet Union in the construction of the Aswan Dam to replace the withdrawal of US funds.
</item 42>

<item 43>
Ur
Ur (Sumerian: Urim; Sumerian Cuneiform: 𒋀𒀕𒆠 URIM or 𒋀𒀊𒆠 URIM; Akkadian: Uru; Arabic: أور ‎ ‎) was an important Sumerian city - state in ancient Mesopotamia,
located at the site of modern Tell el - Muqayyar (Arabic: تل المقير ‎ ‎) in south Iraq's Dhi Qar Governorate. Although Ur was once a coastal city near the mouth
of the Euphrates on the Persian Gulf, the coastline has shifted and the city is now well inland, on the south bank of the Euphrates, 16 kilometres (9.9 mi) from
Nasiriyah in modern - day Iraq.
</item 43>

<item 44>
Egypt
Although Egypt was a majority Christian country before the 7th Century, after Islam arrived, the country was slowly Islamified to become a majority Muslim
country. Egypt emerged as a centre of politics and culture in the Muslim world. Under Anwar Sadat, Islam became the official state religion and Sharia the main
source of law. It is estimated that 15 million Egyptians follow Native Sufi orders, with the Sufi leadership asserting that the numbers are much greater as many
Egyptian Sufis are not officially registered with a Sufi order.
</item 44>

<item 45>
Rosetta Stone
The stone, carved in black granodiorite during the Hellenistic period, is believed to have originally been displayed within a temple, possibly at nearby Sais.
It was probably moved during the early Christian or medieval period, and was eventually used as building material in the construction of Fort Julien near the
town of Rashid (Rosetta) in the Nile Delta. It was rediscovered there in July 1799 by a French soldier named Pierre - François Bouchard during the Napoleonic
campaign in Egypt. It was the first Ancient Egyptian bilingual text recovered in modern times, and it aroused widespread public interest with its potential to
decipher this previously untranslated hieroglyphic language. Lithographic copies and plaster casts began circulating among European museums and scholars.
Meanwhile, British troops defeated the French in Egypt in 1801, and the original stone came into British possession under the Capitulation of Alexandria and was
transported to London. It has been on public display at the British Museum almost continuously since 1802, and is the most - visited object there.
</item 45>

<item 46>
Giza pyramid complex
The pyramids of Giza and others are thought to have been constructed to house the remains of the deceased Pharaohs who ruled over Ancient Egypt. A portion of
the Pharaoh's spirit called his ka was believed to remain with his corpse. Proper care of the remains was necessary in order for the ``former Pharaoh to perform
his new duties as king of the dead. ''. It's theorized the pyramid not only served as a tomb for the Pharaoh, but also as a storage pit for various items he
would need in the afterlife.`` The people of Ancient Egypt believed that death on Earth was the start of a journey to the next world. The embalmed body of the
King was entombed underneath or within the pyramid to protect it and allow his transformation and ascension to the afterlife.''
</item 46>

<item 47>
Egypt
The Pew Forum on Religion & Public Life ranks Egypt as the fifth worst country in the world for religious freedom. The United States Commission on International
Religious Freedom, a bipartisan independent agency of the US government, has placed Egypt on its watch list of countries that require close monitoring due to
the nature and extent of violations of religious freedom engaged in or tolerated by the government. According to a 2010 Pew Global Attitudes survey, 84% of
Egyptians polled supported the death penalty for those who leave Islam; 77% supported whippings and cutting off of hands for theft and robbery; and 82% support
stoning a person who commits adultery.
</item 47>

<item 48>
Cap of invisibility
In classical mythology, the Cap of Invisibility (Ἅϊδος κυνέην (H) aïdos kuneēn in Greek, lit. dog - skin of Hades) is a helmet or cap that can turn the wearer
invisible. It is also known as the Cap of Hades, Helm of Hades, or Helm of Darkness. Wearers of the cap in Greek myths include Athena, the goddess of wisdom,
the messenger god Hermes, and the hero Perseus. The Cap of Invisibility enables the user to become invisible to other supernatural entities, functioning much
like the cloud of mist that the gods surround themselves in to become undetectable.
</item 48>

<item 49>
Egypt
Egypt has one of the longest histories of any modern country, arising in the tenth millennium BC as one of the world's first nation states. Considered a cradle
of civilisation, Ancient Egypt experienced some of the earliest developments of writing, agriculture, urbanisation, organised religion and central government.
Iconic monuments such as the Giza Necropolis and its Great Sphinx, as well the ruins of Memphis, Thebes, Karnak, and the Valley of the Kings, reflect this
legacy and remain a significant focus of archaeological study and popular interest worldwide. Egypt's rich cultural heritage is an integral part of its national
identity, having endured, and at times assimilated, various foreign influences, including Greek, Persian, Roman, Arab, Ottoman, and European. Although
Christianised in the first century of the Common Era, it was subsequently Islamised due to the Islamic conquests of the seventh century.
</item 49>

<item 50>
God
There are many names for God, and different names are attached to different cultural ideas about God's identity and attributes. In the ancient Egyptian era of
Atenism, possibly the earliest recorded monotheistic religion, this deity was called Aten, premised on being the one "true" Supreme Being and Creator of the
Universe. In the Hebrew Bible and Judaism, "He Who Is", "I Am that I Am", and the tetragrammaton YHWH are used as names of God, while Yahweh and Jehovah are
sometimes used in Christianity as vocalizations of YHWH. In the Christian doctrine of the Trinity, God, consubstantial in three persons, is called the Father,
the Son, and the Holy Spirit. In Judaism, it is common to refer to God by the titular names Elohim or Adonai, the latter of which is believed by some scholars
to descend from the Egyptian Aten. In Islam, the name Allah, "Al-El", or "Al-Elah" ("the God") is used, while Muslims also have a multitude of titular names for
God. In Hinduism, Brahman is often considered a monistic deity.
</item 50>
=== END ITEM id=bba648946bf3c96d ===

=== ITEM id=afdf516000f6bbd4 ===
Gold sentences and facts:
Sentence 0: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 0.0: Myanmar is also known as Burma.
  Fact 0.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 0.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 0.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 0.4: Myanmar lies to the southeast of the Himalayas.
  Fact 0.5: The Bay of Bengal is to the west of Myanmar.
  Fact 0.6: The Andaman Sea is to the south of Myanmar.
  Fact 0.7: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 1: Nam Khan is a river in Laos. It flows through Luang Prabang. It is a major tributary of the river Mekong, with which it joins at Luang Prabang.
  Fact 1.0: Nam Khan is a river in Laos.
  Fact 1.1: Nam Khan flows through Luang Prabang.
  Fact 1.2: Nam Khan is a major tributary of the river Mekong.
  Fact 1.3: Nam Khan joins the Mekong at Luang Prabang.
Sentence 2: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 2.0: Western European states discovered new maritime trade routes that allowed them to avoid the Ottoman trade monopoly.
  Fact 2.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 2.2: The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century.
  Fact 2.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 2.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern.
  Fact 2.5: The Ajuran Empire's new coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 3: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 3.0: The Toungoo dynasty regrouped and defeated the Portuguese in 1613.
  Fact 3.1: The Toungoo dynasty defeated Siam in 1614.
  Fact 3.2: The Toungoo dynasty restored a smaller, more manageable kingdom.
  Fact 3.3: The restored Toungoo kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 3.4: The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century.
  Fact 3.5: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 3.6: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 3.7: Trade and secular administrative reforms of the Toungoo kings built a prosperous economy for more than 80 years.
  Fact 3.8: From the 1720s onward, the Toungoo kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 3.9: From the 1720s onward, the Toungoo kingdom faced a nagging rebellion in Lan Na.
  Fact 3.10: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 3.11: Hanthawaddy forces sacked Ava in 1752.
  Fact 3.12: The sacking of Ava in 1752 ended the 266-year-old Toungoo Dynasty.

Retrieved items:
<item 1>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 1>

<item 2>
Ho Chi Minh trail
Hồ Chí Minh Trail Southeastern Laos Ho Chi Minh Trail, 1967 Type Logistical system Site information Controlled by National Liberation Front Site history Built
1959 -- 1975 In use 1959 -- 1975 Battles / wars Operation Barrel Roll Operation Steel Tiger Operation Tiger Hound Operation Commando Hunt Cambodian Incursion
Operation Lam Son 719 Ho Chi Minh Campaign Operation Left Jab Operation Honorable Dragon Operation Diamond Arrow Project Copper Operation Phiboonpol Operation
Sayasila Operation Bedrock Operation Thao La Operation Black Lion Garrison information Past commanders Võ Bẩm Phan Trọng Tuệ Đồng Sỹ Nguyên Hoàng Thế Thiện
Garrison 5,000 -- 60,000
</item 2>

<item 3>
Nam Khan
Nam Khan is a river in Laos. It flows through Luang Prabang. It is a major tributary of the river Mekong, with which it joins at Luang Prabang.
</item 3>

<item 4>
Laotian diaspora
The Laotian diaspora consists of roughly 800,000 (2.5 million estimated 2018 by Seangdao Somsy LHK LLX) people, both descendants of early emigrants from Laos,
as well as more recent refugees who escaped the country following its communist takeover as a result of the Laotian Civil War. The overwhelming majority of
overseas Laotians live in just three countries: Thailand, the United States, and France.
</item 4>

<item 5>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 5>

<item 6>
Route 3 (Laos)
Route 3 is an important link in the north of Laos between China and Thailand. The 197 km route begins in the provincial capital Luang Namtha, Louang Namtha
Province, Laos. It runs southwestwards reaching the provincial capital of Ban Houayxay, Bokeo Province, on river Mekong. On completion of the Fourth Thai-Lao
Friendship Bridge it will end there. China is interested in improving traffic routes to Southeast Asia, to be financed with together with Thailand. China has
the main share in the expansion of highways in Laos. The Laotian section is part of the Kunming–Bangkok Expressway, which is part of the Asian Highway AH3.
</item 6>

<item 7>
Myanmar
The Burmese regime has attempted to forcibly expel Rohingya and bring in non-Rohingyas to replace them—this policy has resulted in the expulsion of
approximately half of the 800,000 Rohingya from Burma, while the Rohingya people have been described as "among the world's least wanted" and "one of the world's
most persecuted minorities." But the origin of ‘most persecuted minority’ statement is unclear.
</item 7>

<item 8>
Khong District, Laos
Khong is a district ("muang") of Champassack Province in southwestern Laos. The district borders Cambodia in the far south and is famous for the Khonephapheng
Waterfalls and the Si Phan Don (4000 Islands) area.
</item 8>

<item 9>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 9>

<item 10>
Na Khaulom
Na Khaulom or Ban Na Khaulom is a village in Bolikhamsai Province, in western Laos. It lies in Paksan District, to the east by road from Nong Boua and Paksan
near the border with Thailand.Na Khaulom is the eastern point of the road leading out of Paksan. At Na Khaulom the road splits north-south. The small town of
Borikham lies to the north.
</item 10>
=== END ITEM id=afdf516000f6bbd4 ===

=== ITEM id=8bc9ec67357b22cd ===
Gold sentences and facts:
Sentence 0: The Tucson metro area is served by many local television stations and is the 68th largest designated market area (DMA) in the U.S. with 433,310 homes (0.39% of the total U.S.). It is limited to the three counties of southeastern Arizona (Pima, Santa Cruz, and Cochise) The major television networks serving Tucson are: KVOA 4 (NBC), KGUN 9 (ABC), KMSB-TV 11 (Fox), KOLD-TV 13 (CBS), KTTU 18 (My Network TV) and KWBA 58 (The CW). KUAT-TV 6 is a PBS affiliate run by the University of Arizona (as is sister station KUAS 27).
  Fact 0.0: The Tucson metro area is served by many local television stations.
  Fact 0.1: The Tucson metro area is the 68th largest designated market area (DMA) in the U.S.
  Fact 0.2: The Tucson DMA has 433,310 homes.
  Fact 0.3: The Tucson DMA has 0.39% of the total U.S. homes.
  Fact 0.4: The Tucson DMA is limited to the three counties of southeastern Arizona: Pima, Santa Cruz, and Cochise.
  Fact 0.5: KVOA 4 is an NBC station serving Tucson.
  Fact 0.6: KGUN 9 is an ABC station serving Tucson.
  Fact 0.7: KMSB-TV 11 is a Fox station serving Tucson.
  Fact 0.8: KOLD-TV 13 is a CBS station serving Tucson.
  Fact 0.9: KTTU 18 is a My Network TV station serving Tucson.
  Fact 0.10: KWBA 58 is a The CW station serving Tucson.
  Fact 0.11: KUAT-TV 6 is a PBS affiliate.
  Fact 0.12: KUAT-TV 6 is run by the University of Arizona.
  Fact 0.13: Sister station KUAS 27 is run by the University of Arizona.
Sentence 1: Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
  Fact 1.0: Summit is a census-designated place (CDP) in Pima County, Arizona, United States.
  Fact 1.1: The population of Summit was 3,702 at the 2000 census.
Sentence 2: Pima County Natural Resources, Parks and Recreation is the agency within Pima County, Arizona that manages the natural resources, parks, and recreation offerings within Pima County including Tucson, AZ.
  Fact 2.0: Pima County Natural Resources, Parks and Recreation is an agency within Pima County, Arizona.
  Fact 2.1: Pima County Natural Resources, Parks and Recreation manages the natural resources of Pima County.
  Fact 2.2: Pima County Natural Resources, Parks and Recreation manages the parks of Pima County.
  Fact 2.3: Pima County Natural Resources, Parks and Recreation manages the recreation offerings of Pima County.
  Fact 2.4: Pima County Natural Resources, Parks and Recreation's responsibilities include Tucson, AZ.

Retrieved items:
<item 1>
KPSD-FM
KPSD-FM (97.1 FM) is a radio station licensed to Eagle Butte, South Dakota. The station is owned by the South Dakota Bureau of Information and
Telecommunication, and is an affiliate of South Dakota Public Broadcasting's radio network.
</item 1>

<item 2>
KRSU (FM)
KRSU (88.5 FM) is a radio station licensed to Appleton, Minnesota. The station is owned by Minnesota Public Radio (MPR), and airs MPR's "Classical Music
Network", originating from KSJN in Minneapolis/St. Paul.
</item 2>

<item 3>
WKHK
WKHK is a Country formatted broadcast radio station licensed to Colonial Heights, Virginia, serving Richmond and Petersburg in Virginia. WKHK is owned and
operated by SummitMedia. The station's studios and offices are located west of Richmond proper in unincorporated Chesterfield County, and its transmitter is
located in Bensley, Virginia.
</item 3>

<item 4>
KQSC
KQSC (1530 AM) is a radio station licensed to broadcast from Colorado Springs, Colorado, United States, with a daytime power of 15,000 watts, and can be heard
by day from the outskirts of Denver to the state's border with New Mexico.
</item 4>

<item 5>
WCCO-TV
WCCO-TV, virtual channel 4 (UHF digital channel 32), is a CBS owned-and-operated television station, licensed to Minneapolis, Minnesota, United States and
serving the Twin Cities television market. The station is owned by the CBS Television Stations subsidiary of CBS Corporation. WCCO-TV's studios are located on
South 11th Street along Nicollet Mall in downtown Minneapolis, and its transmitter is located at the Telefarm complex in Shoreview, Minnesota.
</item 5>

<item 6>
KKSS
KKSS (97.3 FM) is a commercial radio station located in Santa Fe, New Mexico, broadcasting to the Santa Fe and Albuquerque, New Mexico, area. KKSS airs an
urban-leaning rhythmic Top 40 music format branded as "Kiss 97.3". Owned by American General Media, its studios are located in Northeast Albuquerque (a mile
north of Central Avenue) and the transmitter tower is located west of Los Alamos.
</item 6>

<item 7>
Summit Township, Clay County, Iowa
Summit Township is a township in Clay County, Iowa, USA. As of the 2000 census, its population was 452. Spencer Municipal Airport is located in the township.
</item 7>

<item 8>
KKVU
KKVU (104.5 FM, "U 104.5") is a commercial radio station licensed to Stevensville, Montana, serving the Missoula, Montana area, owned by Simmons Media Ventures,
LLC, through licensee Missoula Broadcasting Company, LLC. KKVU airs an Adult Top 40 music format.
</item 8>

<item 9>
Summit, Arizona
Summit is a census-designated place (CDP) in Pima County, Arizona, United States. The population was 3,702 at the 2000 census.
</item 9>

<item 10>
Plymouth
Plymouth is the regional television centre of BBC South West. A team of journalists are headquartered at Plymouth for the ITV West Country regional station,
after a merger with ITV West forced ITV Westcountry to close on 16 February 2009. The main local newspapers serving Plymouth are The Herald and Western Morning
News with Radio Plymouth , BBC Radio Devon, Heart South West , and Pirate FM being the main local radio stations.
</item 10>
=== END ITEM id=8bc9ec67357b22cd ===

=== ITEM id=fd54693287ba3a67 ===
Gold sentences and facts:
Sentence 0: The Polish nobility enjoyed many rights that were not available to the noble classes of other countries and, typically, each new monarch conceded them further privileges. Those privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth. Despite having a king, Poland was called the nobility's Commonwealth because the king was elected by all interested members of hereditary nobility and Poland was considered to be the property of this class, not of the king or the ruling dynasty. This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal dynasty (first the Piasts, then the Jagiellons), and the selection by the nobility of the Polish king from among the dynasty's female-line descendants.
  Fact 0.0: The Polish nobility enjoyed many rights that were not available to the noble classes of other countries.
  Fact 0.1: Each new monarch typically conceded further privileges to the Polish nobility.
  Fact 0.2: Those privileges became the basis of the Golden Liberty in the Polish–Lithuanian Commonwealth.
  Fact 0.3: Poland was called the nobility's Commonwealth despite having a king.
  Fact 0.4: The king of Poland was elected by all interested members of the hereditary nobility.
  Fact 0.5: Poland was considered to be the property of the nobility class, not of the king or the ruling dynasty.
  Fact 0.6: This state of affairs grew up in part because of the extinction of the male-line descendants of the old royal dynasty.
  Fact 0.7: The old royal dynasties were the Piasts and then the Jagiellons.
  Fact 0.8: The nobility selected the Polish king from among the dynasty's female-line descendants.
Sentence 1: By the end of May, drafts were formally presented. In mid-June, the main Tripartite negotiations started. The discussion was focused on potential guarantees to central and east European countries should a German aggression arise. The USSR proposed to consider that a political turn towards Germany by the Baltic states would constitute an "indirect aggression" towards the Soviet Union. Britain opposed such proposals, because they feared the Soviets' proposed language could justify a Soviet intervention in Finland and the Baltic states, or push those countries to seek closer relations with Germany. The discussion about a definition of "indirect aggression" became one of the sticking points between the parties, and by mid-July, the tripartite political negotiations effectively stalled, while the parties agreed to start negotiations on a military agreement, which the Soviets insisted must be entered into simultaneously with any political agreement.
  Fact 1.0: By the end of May, drafts were formally presented.
  Fact 1.1: In mid-June, the main Tripartite negotiations started.
  Fact 1.2: The discussion was focused on potential guarantees to central and east European countries should a German aggression arise.
  Fact 1.3: The USSR proposed to consider that a political turn towards Germany by the Baltic states would constitute an 'indirect aggression' towards the Soviet Union.
  Fact 1.4: Britain opposed such proposals.
  Fact 1.5: Britain feared the Soviets' proposed language could justify a Soviet intervention in Finland and the Baltic states.
  Fact 1.6: Britain feared the Soviets' proposed language could push Finland and the Baltic states to seek closer relations with Germany.
  Fact 1.7: The definition of 'indirect aggression' became one of the sticking points between the parties.
  Fact 1.8: By mid-July, the tripartite political negotiations effectively stalled.
  Fact 1.9: While the tripartite political negotiations stalled, the parties agreed to start negotiations on a military agreement.
  Fact 1.10: The Soviets insisted that the military agreement must be entered into simultaneously with any political agreement.
Sentence 2: The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
  Fact 2.0: The Warsaw Treaty's organization was two-fold.
  Fact 2.1: The Political Consultative Committee handled political matters of the Warsaw Treaty.
  Fact 2.2: The Combined Command of Pact Armed Forces controlled the assigned multi-national forces.
  Fact 2.3: The Combined Command of Pact Armed Forces had headquarters in Warsaw, Poland.
  Fact 2.4: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization commands and controls all the military forces of the member countries.
  Fact 2.5: The Supreme Commander of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Minister of Defense of the USSR.
  Fact 2.6: The Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of the USSR.
  Fact 2.7: The Warsaw Treaty was ostensibly an international collective security alliance.
  Fact 2.8: The USSR dominated the Warsaw Treaty armed forces.

Retrieved items:
<item 1>
Potsdam Conference
The Potsdam Conference (German: Potsdamer Konferenz) was held at Cecilienhof, the home of Crown Prince Wilhelm, in Potsdam, occupied Germany, from 17 July to 2
August 1945. (In some older documents it is also referred to as the Berlin Conference of the Three Heads of Government of the USSR, USA and UK.) Participants
were the Soviet Union, the United Kingdom, and the United States. The three powers were represented by Communist Party General Secretary Joseph Stalin, Prime
Ministers Winston Churchill and, later, Clement Attlee, and President Harry S. Truman.
</item 1>

<item 2>
Warsaw Pact
The Warsaw Pact (formally, the Treaty of Friendship, Co-operation, and Mutual Assistance, sometimes, informally WarPac, akin in format to NATO) was a collective
defense treaty among Soviet Union and seven Soviet satellite states in Central and Eastern Europe in existence during the Cold War. The Warsaw Pact was the
military complement to the Council for Mutual Economic Assistance (CoMEcon), the regional economic organization for the communist states of Central and Eastern
Europe. The Warsaw Pact was created in reaction to the integration of West Germany into NATO in 1955 per the Paris Pacts of 1954, but it is also considered to
have been motivated by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 2>

<item 3>
Molotov–Ribbentrop Pact
In August 1940, the Soviet Union briefly suspended its deliveries under their commercial agreement after their relations were strained following disagreement
over policy in Romania, the Soviet war with Finland, Germany falling behind in its deliveries of goods under the pact and with Stalin worried that Hitler's war
with the West might end quickly after France signed an armistice. The suspension created significant resource problems for Germany. By the end of August,
relations improved again as the countries had redrawn the Hungarian and Romanian borders, settled some Bulgarian claims and Stalin was again convinced that
Germany would face a long war in the west with Britain's improvement in its air battle with Germany and the execution of an agreement between the United States
and Britain regarding destroyers and bases. However, in late August, Germany arranged its own occupation of Romania, targeting oil fields. The move raised
tensions with the Soviets, who responded that Germany was supposed to have consulted with the Soviet Union under Article III of the Molotov–Ribbentrop Pact.
</item 3>

<item 4>
Warsaw Pact
Before creation of Warsaw Pact, fearing Germany rearmed, Czechoslovak leadership sought to create security pact with East Germany and Poland. These states
protested strongly against re-militarization of West Germany. The Warsaw Pact was primarily put in place as a consequence of the rearming of West Germany inside
NATO. Soviet leaders, as many European countries in both western and eastern side, feared Germany being once again a military power as a direct threat and
German militarism remained a fresh memory among Soviets and Eastern Europeans. As Soviet Union had already bilateral treaties with all of its eastern
satellites, the Pact has been long considered 'superfluous', and because of the rushed way in which it was conceived, NATO officials labeled it as a 'cardboard
castle'. Previously, in March 1954, the USSR, fearing the restoration of German Militarism in West Germany, requested admission to NATO.
</item 4>

<item 5>
Molotov–Ribbentrop Pact
By the end of May, drafts were formally presented. In mid-June, the main Tripartite negotiations started. The discussion was focused on potential guarantees to
central and east European countries should a German aggression arise. The USSR proposed to consider that a political turn towards Germany by the Baltic states
would constitute an "indirect aggression" towards the Soviet Union. Britain opposed such proposals, because they feared the Soviets' proposed language could
justify a Soviet intervention in Finland and the Baltic states, or push those countries to seek closer relations with Germany. The discussion about a definition
of "indirect aggression" became one of the sticking points between the parties, and by mid-July, the tripartite political negotiations effectively stalled,
while the parties agreed to start negotiations on a military agreement, which the Soviets insisted must be entered into simultaneously with any political
agreement.
</item 5>

<item 6>
Warsaw Pact
The eight member countries of the Warsaw Pact pledged the mutual defense of any member who would be attacked. Relations among the treaty signatories were based
upon mutual non-intervention in the internal affairs of the member countries, respect for national sovereignty, and political independence. However, almost all
governments of those member states were indirectly controlled by the Soviet Union.
</item 6>

<item 7>
Warsaw Pact
The Warsaw Pact, formally known as the Treaty of Friendship, Cooperation and Mutual Assistance, was a collective defence treaty signed in Warsaw, Poland among
the Soviet Union and seven Soviet satellite states of Central and Eastern Europe during the Cold War. The Warsaw Pact was the military complement to the Council
for Mutual Economic Assistance (CoMEcon), the regional economic organization for the socialist states of Central and Eastern Europe. The Warsaw Pact was created
in reaction to the integration of West Germany into NATO in 1955 per the London and Paris Conferences of 1954, but it is also considered to have been motivated
by Soviet desires to maintain control over military forces in Central and Eastern Europe.
</item 7>

<item 8>
Warsaw Pact
The strategy behind the formation of the Warsaw Pact was driven by the desire of the Soviet Union to dominate Central and Eastern Europe. This policy was driven
by ideological and geostrategic reasons. Ideologically, the Soviet Union arrogated the right to define socialism and communism and act as the leader of the
global socialist movement. A corollary to this idea was the necessity of intervention if a country appeared to be violating core socialist ideas and Communist
Party functions, which was explicitly stated in the Brezhnev Doctrine. Geostrategic principles also drove the Soviet Union to prevent invasion of its territory
by Western European powers.
</item 8>

<item 9>
Warsaw Pact
The Warsaw Treaty's organization was two-fold: the Political Consultative Committee handled political matters, and the Combined Command of Pact Armed Forces
controlled the assigned multi-national forces, with headquarters in Warsaw, Poland. Furthermore, the Supreme Commander of the Unified Armed Forces of the Warsaw
Treaty Organization which commands and controls all the military forces of the member countries was also a First Deputy Minister of Defense of the USSR, and the
Chief of Combined Staff of the Unified Armed Forces of the Warsaw Treaty Organization was also a First Deputy Chief of the General Staff of the Armed Forces of
the USSR. Therefore, although ostensibly an international collective security alliance, the USSR dominated the Warsaw Treaty armed forces.
</item 9>

<item 10>
Molotov–Ribbentrop Pact
On 22 August, one day after the talks broke down with France and Britain, Moscow revealed that Ribbentrop would visit Stalin the next day. This happened while
the Soviets were still negotiating with the British and French missions in Moscow. With the Western nations unwilling to accede to Soviet demands, Stalin
instead entered a secret Nazi–Soviet pact. On 24 August a 10-year non-aggression pact was signed with provisions that included: consultation, arbitration if
either party disagreed, neutrality if either went to war against a third power, no membership of a group "which is directly or indirectly aimed at the other".
</item 10>
=== END ITEM id=fd54693287ba3a67 ===

=== ITEM id=f2ee32ff32b0aefc ===
Gold sentences and facts:
Sentence 0: Wittenberg is a district () in the east of Saxony-Anhalt, Germany. Neighboring districts are (from west clockwise) Anhalt-Bitterfeld, the district-free city of Dessau-Roßlau, the districts of Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster in Brandenburg, and the district of Nordsachsen in the Free State of Saxony.
  Fact 0.0: Wittenberg is a district in the east of Saxony-Anhalt, Germany.
  Fact 0.1: Neighboring districts, listed clockwise from the west, are Anhalt-Bitterfeld, Dessau-Roßlau, Potsdam-Mittelmark, Teltow-Fläming, Elbe-Elster and Nordsachsen.
  Fact 0.2: Dessau-Roßlau is a district-free city.
  Fact 0.3: Potsdam-Mittelmark, Teltow-Fläming and Elbe-Elster are districts in Brandenburg.
  Fact 0.4: Nordsachsen is a district in the Free State of Saxony.
Sentence 1: Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught, and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
  Fact 1.0: Martin Luther had harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints.
  Fact 1.1: Theologians appear to agree that Luther adhered to the Marian decrees of the ecumenical councils and dogmas of the church.
  Fact 1.2: Luther held fast to the belief that Mary was a perpetual virgin.
  Fact 1.3: Luther held fast to the belief that Mary was the Theotokos or Mother of God.
  Fact 1.4: Special attention is given to the assertion that Luther, some three hundred years before the 1854 dogmatization of the Immaculate Conception by Pope Pius IX, was a firm adherent of that view.
  Fact 1.5: Others maintain that Luther in later years changed his position on the Immaculate Conception.
  Fact 1.6: The Immaculate Conception was undefined in the Church at that time.
  Fact 1.7: The others maintain that Luther kept maintaining the sinlessness of Mary throughout her life.
  Fact 1.8: For Luther, early in his life, the Assumption of Mary was an understood fact.
  Fact 1.9: Luther later stated that the Bible did not say anything about the Assumption and he stopped celebrating its feast.
  Fact 1.10: Important to Luther was the belief that Mary and the saints do live on after death.
  Fact 1.11: Luther preached, taught, and argued about the veneration of Mary throughout his career as a priest-professor-reformer.
  Fact 1.12: Luther's veneration of Mary ranged in verbosity from childlike piety to sophisticated polemics.
  Fact 1.13: Luther's views on Mary are intimately linked to his Christocentric theology and its consequences for liturgy and piety.
  Fact 1.14: While revering Mary, Luther came to criticize the 'Papists' for blurring the line between high admiration of the grace of God in a human being and religious service given to another creature.
  Fact 1.15: Luther considered the Roman Catholic practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry.
  Fact 1.16: Luther's final thoughts on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death.
Sentence 2: Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe -- Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences, insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
  Fact 2.0: There were significant earlier attempts to reform the Catholic Church before Luther, such as those of Jan Hus, Peter Waldo, and John Wycliffe.
  Fact 2.1: Martin Luther is widely acknowledged to have started the Reformation with the Ninety-five Theses.
  Fact 2.2: Luther began by criticising the sale of indulgences.
  Fact 2.3: Luther insisted that the Pope had no authority over purgatory.
  Fact 2.4: Luther insisted that the Catholic doctrine of the merits of the saints had no foundation in the Bible.
  Fact 2.5: The Protestant Reformation came to incorporate complete reliance on Scripture as a source of proper belief (sola scriptura).
  Fact 2.6: The Protestant Reformation came to incorporate the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide).
  Fact 2.7: The core motivation behind these doctrinal changes was theological.
  Fact 2.8: Many other factors played a part in the Reformation, including the rise of nationalism.
  Fact 2.9: Other factors included the Western Schism that eroded loyalty to the Papacy.
  Fact 2.10: Other factors included the perceived corruption of the Roman Curia.
  Fact 2.11: Other factors included the impact of humanism.
  Fact 2.12: Other factors included the new learning of the Renaissance that questioned much traditional thought.
Sentence 3: Candidacy is a rite which takes place during Roman Catholic seminary formation, by which the Church recognizes the seminarian as worthy of being ordained (hence, they become a "candidate" for ordination to the priesthood). Permanent deacons in the Roman Catholic Church also go through Candidacy or being recognized as worthy of being ordained just before their ordination as permanent deacons.
  Fact 3.0: Candidacy is a rite which takes place during Roman Catholic seminary formation.
  Fact 3.1: Through Candidacy, the Church recognizes the seminarian as worthy of being ordained.
  Fact 3.2: A seminarian who goes through Candidacy becomes a 'candidate' for ordination to the priesthood.
  Fact 3.3: Permanent deacons in the Roman Catholic Church also go through Candidacy.
  Fact 3.4: Permanent deacons are recognized as worthy of being ordained through Candidacy just before their ordination as permanent deacons.

Retrieved items:
<item 1>
Reformation
Although there had been significant earlier attempts to reform the Catholic Church before Luther -- such as those of Jan Hus, Peter Waldo, and John Wycliffe --
Martin Luther is widely acknowledged to have started the Reformation with the Ninety - five Theses. Luther began by criticising the sale of indulgences,
insisting that the Pope had no authority over purgatory and that the Catholic doctrine of the merits of the saints had no foundation in the Bible. The
Protestant Reformation, however, would come to incorporate doctrinal changes such as a complete reliance on Scripture as a source of proper belief (sola
scriptura) and the belief that faith in Jesus, and not good works, is the only way to obtain God's pardon for sin (sola fide). The core motivation behind these
changes was theological, though many other factors played a part, including the rise of nationalism, the Western Schism that eroded loyalty to the Papacy, the
perceived corruption of the Roman Curia, the impact of humanism, and the new learning of the Renaissance that questioned much traditional thought.
</item 1>

<item 2>
Mary, mother of Jesus
Important to him was the belief that Mary and the saints do live on after death. "Throughout his career as a priest-professor-reformer, Luther preached, taught,
and argued about the veneration of Mary with a verbosity that ranged from childlike piety to sophisticated polemics. His views are intimately linked to his
Christocentric theology and its consequences for liturgy and piety." Luther, while revering Mary, came to criticize the "Papists" for blurring the line, between
high admiration of the grace of God wherever it is seen in a human being, and religious service given to another creature. He considered the Roman Catholic
practice of celebrating saints' days and making intercessory requests addressed especially to Mary and other departed saints to be idolatry. His final thoughts
on Marian devotion and veneration are preserved in a sermon preached at Wittenberg only a month before his death:
</item 2>

<item 3>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 3>

<item 4>
Roman Catholic Archdiocese of Washington
Archdiocese of Washington Archidioecesis Vashingtonensis Location Country United States Territory District of Columbia plus counties of Montgomery, Prince
George's, St. Mary's, Calvert, and Charles in Maryland Ecclesiastical province Washington Statistics Area 2,104 sq mi (5,450 km) Population - Total - Catholics
(as of 2014) 2,867,377 630,823 (22.0%) Parishes 139 Information Denomination Roman Catholic Rite Roman Rite Established November 15, 1947 (70 years ago)
Cathedral Cathedral of St. Matthew the Apostle Patron saint St. Matthew Current leadership Pope Francis Metropolital Archbishop Cardinal Donald Wuerl Auxiliary
Bishops Mario E. Dorsonville Roy Edward Campbell Emeritus Bishops Theodore Edgar Cardinal McCarrick Francisco González Valer Website www.adw.org
</item 4>

<item 5>
Ambroise-Marie Carré
Both before and after the war, he preached many sermons and participated in conferences in France and abroad (especially in the Netherlands, Switzerland, Italy,
and Belgium). He preached the Lenten sermons many times at Notre Dame de Paris, and in 1964, Paul VI called him to present spiritual exercises at the Vatican.
He was elected to the Académie française on 26 June 1975, replacing Jean Cardinal Daniélou, a post he held until his death on 15 January 2004 at Ancourt, in
France.
</item 5>

<item 6>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 6>

<item 7>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 7>

<item 8>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 8>

<item 9>
Heresy
Within six years of the official criminalization of heresy by the Emperor, the first Christian heretic to be executed, Priscillian, was condemned in 386 by
Roman secular officials for sorcery, and put to death with four or five followers. However, his accusers were excommunicated both by Ambrose of Milan and Pope
Siricius, who opposed Priscillian's heresy, but "believed capital punishment to be inappropriate at best and usually unequivocally evil". For some years after
the Reformation, Protestant churches were also known to execute those they considered heretics, including Catholics. The last known heretic executed by sentence
of the Roman Catholic Church was Spanish schoolmaster Cayetano Ripoll in 1826. The number of people executed as heretics under the authority of the various
"ecclesiastical authorities"[note 1] is not known.[note 2] One of the first examples of the word as translated from the Nag Hammadi's Apocalypse of Peter was"
they will cleave to the name of a dead man thinking that they will become pure.
</item 9>

<item 10>
Mary, mother of Jesus
Despite Martin Luther's harsh polemics against his Roman Catholic opponents over issues concerning Mary and the saints, theologians appear to agree that Luther
adhered to the Marian decrees of the ecumenical councils and dogmas of the church. He held fast to the belief that Mary was a perpetual virgin and the Theotokos
or Mother of God. Special attention is given to the assertion that Luther, some three-hundred years before the dogmatization of the Immaculate Conception by
Pope Pius IX in 1854, was a firm adherent of that view. Others maintain that Luther in later years changed his position on the Immaculate Conception, which, at
that time was undefined in the Church, maintaining however the sinlessness of Mary throughout her life. For Luther, early in his life, the Assumption of Mary
was an understood fact, although he later stated that the Bible did not say anything about it and stopped celebrating its feast. Important to him was the belief
that Mary and the saints do live on after death.
</item 10>
=== END ITEM id=f2ee32ff32b0aefc ===
