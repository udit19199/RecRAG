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

=== ITEM id=e984b341988a6674 ===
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
Mildrith
Mildrith was the daughter of King Merewalh of Magonsaete, a sub-kingdom of Mercia, and Domne Eafe (also sometimes named as Saint Eormenburga), herself the great
granddaughter of King Æthelberht of Kent, and as such appearing in the so-called Kentish Royal Legend.
</item 1>

<item 2>
Pinedjem I
Pinedjem I was the High Priest of Amun at Thebes in Ancient Egypt from 1070 to 1032 BC and the "de facto" ruler of the south of the country from 1054 BC. He was
the son of the High Priest Piankh. However, many Egyptologists today believe that the succession in the Amun priesthood actually ran from Piankh to Herihor to
Pinedjem I.
</item 2>

<item 3>
Crimthann mac Fidaig
Crimthann Mór, son of Fidach , also written Crimthand Mór, was a semi-mythological king of Munster and High King of Ireland of the 4th century. He gained
territory in Britain and Gaul, but died poisoned by his sister Mongfind. It is possible that he was also recognised as king of Scotland or Alba. As his Gaelic
name means fox, Crimthand Mór mac Fidaig becomes Great Fox, son of Woodsman (Fidach) in English. This Crimthann is to be distinguished from two previous High
Kings of Ireland of the same name, two Kings of Leinster, and another King of Munster, among others. Importantly, he is included in the Baile Chuinn
Chétchathaig (summary), and is thus the last High King of Ireland from Munster until Brian Bóruma, over six hundred years later.
</item 3>

<item 4>
Greeks
In Homer's Iliad, the names Danaans (or Danaoi: Δαναοί) and Argives (Argives: Αργείοι) are used to designate the Greek forces opposed to the Trojans. The myth
of Danaus, whose origin is Egypt, is a foundation legend of Argos. His daughters Danaides, were forced in Tartarus to carry a jug to fill a bathtub without a
bottom. This myth is connected with a task that can never be fulfilled (Sisyphos) and the name can be derived from the PIE root *danu: "river". There is not any
satisfactory theory on their origin. Some scholars connect Danaans with the Denyen, one of the groups of the sea peoples who attacked Egypt during the reign of
Ramesses III (1187-1156 BCE). The same inscription mentions the Weshesh who might have been the Achaeans. The Denyen seem to have been inhabitants of the city
Adana in Cilicia.
</item 4>

<item 5>
Keturah
Keturah (Hebrew: קְטוּרָה ‎, Modern Ktura, Tiberian Qəṭûrā; possibly meaning ``incense '') was a concubine and wife of the Biblical patriarch Abraham. According
to the Book of Genesis, Abraham married Keturah after the death of his first wife, Sarah. Abraham and Keturah had six sons.
</item 5>

<item 6>
Giza pyramid complex
The pyramids of Giza and others are thought to have been constructed to house the remains of the deceased Pharaohs who ruled over Ancient Egypt. A portion of
the Pharaoh's spirit called his ka was believed to remain with his corpse. Proper care of the remains was necessary in order for the ``former Pharaoh to perform
his new duties as king of the dead. ''. It's theorized the pyramid not only served as a tomb for the Pharaoh, but also as a storage pit for various items he
would need in the afterlife.`` The people of Ancient Egypt believed that death on Earth was the start of a journey to the next world. The embalmed body of the
King was entombed underneath or within the pyramid to protect it and allow his transformation and ascension to the afterlife.''
</item 6>

<item 7>
Egypt
Although Egypt was a majority Christian country before the 7th Century, after Islam arrived, the country was slowly Islamified to become a majority Muslim
country. Egypt emerged as a centre of politics and culture in the Muslim world. Under Anwar Sadat, Islam became the official state religion and Sharia the main
source of law. It is estimated that 15 million Egyptians follow Native Sufi orders, with the Sufi leadership asserting that the numbers are much greater as many
Egyptian Sufis are not officially registered with a Sufi order.
</item 7>

<item 8>
Bodindecha
Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok
Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the
"Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane
(เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
</item 8>

<item 9>
Neck Amphora by Exekias (Berlin F 1720)
The Neck Amphora by Exekias ia a neck amphora in the black figure style by the Attic vase painter and potter Exekias. It is found in the possession of the
Antikensammlung Berlin under the inventory number "F 1720" and is on display in the Altes Museum. It depicts Herakles' battle with the Nemean lion on one side
and the sons of Theseus on the other (their earliest appearance in Athenian art). The amphora could only be restored for the first time almost a hundred and
fifty years after its original discovery due to negligence and political difficulties.
</item 9>

<item 10>
Egypt
With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and
Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square
kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely
inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other
major cities in the Nile Delta.
</item 10>

<item 11>
Palermo
As the Roman Empire was falling apart, Palermo fell under the control of several Germanic tribes. The first were the Vandals in 440 AD under the rule of their
king Geiseric. The Vandals had occupied all the Roman provinces in North Africa by 455 establishing themselves as a significant force. They acquired Corsica,
Sardinia and Sicily shortly afterwards. However, they soon lost these newly acquired possessions to the Ostrogoths. The Ostrogothic conquest under Theodoric the
Great began in 488; Theodoric supported Roman culture and government unlike the Germanic Goths. The Gothic War took place between the Ostrogoths and the Eastern
Roman Empire, also known as the Byzantine Empire. Sicily was the first part of Italy to be taken under control of General Belisarius who was commissioned by
Eastern Emperor. Justinian I solidified his rule in the following years.
</item 11>

<item 12>
Egypt
Egypt has one of the longest histories of any modern country, arising in the tenth millennium BC as one of the world's first nation states. Considered a cradle
of civilisation, Ancient Egypt experienced some of the earliest developments of writing, agriculture, urbanisation, organised religion and central government.
Iconic monuments such as the Giza Necropolis and its Great Sphinx, as well the ruins of Memphis, Thebes, Karnak, and the Valley of the Kings, reflect this
legacy and remain a significant focus of archaeological study and popular interest worldwide. Egypt's rich cultural heritage is an integral part of its national
identity, having endured, and at times assimilated, various foreign influences, including Greek, Persian, Roman, Arab, Ottoman, and European. Although
Christianised in the first century of the Common Era, it was subsequently Islamised due to the Islamic conquests of the seventh century.
</item 12>

<item 13>
Upper and Lower Egypt
The two kingdoms of Upper and Lower Egypt were united c. 3000 BC, but each maintained its own regalia: the hedjet or White Crown for Upper Egypt and the deshret
or Red Crown for Lower Egypt. Thus, the pharaohs were known as the rulers of the Two Lands, and wore the pschent, a double crown, each half representing
sovereignty of one of the kingdoms. Ancient Egyptian tradition credited Menes, now believed to be the same as Narmer, as the king who united Upper and Lower
Egypt. On the Narmer Palette the king is depicted wearing the Red Crown in one scene and the White crown in another, and thereby showing his rule over both
Lands.
</item 13>

<item 14>
Osorkon III
Usermaatre Setepenamun Osorkon III Si-Ese was Pharaoh of Egypt in the 8th Century BC. He is the same person as the Crown Prince and High Priest of Amun Osorkon
B, son of Takelot II by his Great Royal Wife Karomama II. Prince Osorkon B is best attested by his Chronicle—which consists of a series of texts documenting his
activities at Thebes—on the Bubastite Portal at Karnak.  He later reigned as king Osorkon III in Upper Egypt for twenty-eight years after defeating the rival
forces of Pedubast I/Shoshenq VI who had apparently resisted the authority of his father here. Osorkon ruled the last five years of his reign in coregency with
his son, Takelot III, according to Karnak Nile Level Text No. 13. Osorkon III's formal titulary was long and elaborate: Usermaatre Setepenamun, Osorkon Si-Ese
Meryamun, Netjer-Heqa-waset.
</item 14>

<item 15>
Cats in ancient Egypt
Cats (Felis silvestris catus), known in ancient Egypt as ``Mau '', were considered sacred in ancient Egyptian society. Based on recent DNA comparisons of living
species, it has been estimated that cats were first domesticated from the Middle Eastern subspecies of the wildcat about 10,000 years ago in the Fertile
Crescent. Thousands of years later, the peoples in what would later be Upper and Lower Egypt had a religion centering on the worship of animals, including cats.
</item 15>

<item 16>
Hetepheres II
During the reign of Khufu, Hetepheres II married her brother, the Crown Prince Kawab, with whom she had at least one child, a daughter named Meresankh III.
After the death of her first husband, she married another of her brothers, Djedefra who later succeeded Khufu as king of Egypt.
</item 16>

<item 17>
North African elephant
The North African elephant (Loxodonta africana pharaoensis) was a subspecies of the African bush elephant (Loxodonta africana), or possibly a separate elephant
species, that existed in North Africa north of the Sahara until becoming extinct in Roman times. These were the famous war elephants used by Carthage in the
Punic Wars, their conflict with the Roman Republic. Although the subspecies has been formally described, it has not been widely recognized by taxonomists. Other
names for this animal include the North African forest elephant, Carthaginian elephant, and Atlas elephant. Originally, its natural range probably extended
across North Africa and down to the present Sudanese and Eritrean coasts.
</item 17>

<item 18>
Green
For the ancient Egyptians, green had very positive associations. The hieroglyph for green represented a growing papyrus sprout, showing the close connection
between green, vegetation, vigor and growth. In wall paintings, the ruler of the underworld, Osiris, was typically portrayed with a green face, because green
was the symbol of good health and rebirth. Palettes of green facial makeup, made with malachite, were found in tombs. It was worn by both the living and dead,
particularly around the eyes, to protect them from evil. Tombs also often contained small green amulets in the shape of scarab beetles made of malachite, which
would protect and give vigor to the deceased. It also symbolized the sea, which was called the "Very Green."
</item 18>

<item 19>
Golden Fleece
In Greek mythology, the Golden Fleece (Greek: χρυσόμαλλον δέρας chrysómallon déras) is the fleece of the gold - haired winged ram, which was held in Colchis.
The fleece is a symbol of authority and kingship. It figures in the tale of the hero Jason and his crew of Argonauts, who set out on a quest for the fleece by
order of King Pelias, in order to place Jason rightfully on the throne of Iolcus in Thessaly. Through the help of Medea, they acquire the Golden Fleece. The
story is of great antiquity and was current in the time of Homer (eighth century BC). It survives in various forms, among which the details vary.
</item 19>

<item 20>
Egypt
Cairo University is ranked as 401-500 according to the Academic Ranking of World Universities (Shanghai Ranking) and 551-600 according to QS World University
Rankings. American University in Cairo is ranked as 360 according to QS World University Rankings and Al-Azhar University, Alexandria University and Ain Shams
University fall in the 701+ range. Egypt is currently opening new research institutes for the aim of modernising research in the nation, the most recent example
of which is Zewail City of Science and Technology.
</item 20>

<item 21>
God
There are many names for God, and different names are attached to different cultural ideas about God's identity and attributes. In the ancient Egyptian era of
Atenism, possibly the earliest recorded monotheistic religion, this deity was called Aten, premised on being the one "true" Supreme Being and Creator of the
Universe. In the Hebrew Bible and Judaism, "He Who Is", "I Am that I Am", and the tetragrammaton YHWH are used as names of God, while Yahweh and Jehovah are
sometimes used in Christianity as vocalizations of YHWH. In the Christian doctrine of the Trinity, God, consubstantial in three persons, is called the Father,
the Son, and the Holy Spirit. In Judaism, it is common to refer to God by the titular names Elohim or Adonai, the latter of which is believed by some scholars
to descend from the Egyptian Aten. In Islam, the name Allah, "Al-El", or "Al-Elah" ("the God") is used, while Muslims also have a multitude of titular names for
God. In Hinduism, Brahman is often considered a monistic deity.
</item 21>

<item 22>
Egypt
The Byzantines were able to regain control of the country after a brief Sasanian Persian invasion early in the 7th century amidst the Byzantine–Sasanian War of
602–628 during which they established a new short-lived province for ten years known as Sasanian Egypt, until 639–42, when Egypt was invaded and conquered by
the Islamic Empire by the Muslim Arabs. When they defeated the Byzantine Armies in Egypt, the Arabs brought Sunni Islam to the country. Early in this period,
Egyptians began to blend their new faith with indigenous beliefs and practices, leading to various Sufi orders that have flourished to this day. These earlier
rites had survived the period of Coptic Christianity.
</item 22>

<item 23>
Umayyad Caliphate
Most historians[who?] consider Caliph Muawiyah (661–80) to have been the second ruler of the Umayyad dynasty, even though he was the first to assert the
Umayyads' right to rule on a dynastic principle. It was really the caliphate of Uthman Ibn Affan (644–656), a member of Umayyad clan himself, that witnessed the
revival and then the ascendancy of the Umayyad clan to the corridors of power. Uthman placed some of the trusted members of his clan at prominent and strong
positions throughout the state. Most notable was the appointment of Marwan ibn al-Hakam, Uthman's first cousin, as his top advisor, which created a stir among
the Hashimite companions of Muhammad, as Marwan along with his father Al-Hakam ibn Abi al-'As had been permanently exiled from Medina by Muhammad during his
lifetime. Uthman also appointed as governor of Kufa his half-brother, Walid ibn Uqba, who was accused by Hashmites of leading prayer while under the influence
of alcohol.
</item 23>

<item 24>
Ancient Egyptian agriculture
The civilization of Ancient Egypt was indebted to the Nile River and its dependable seasonal flooding. The river's predictability and the fertile soil allowed
the Egyptians to build an empire on the basis of great agricultural wealth. Egyptians are credited as being one of the first groups of people to practice
agriculture on a large scale. This was possible because of the ingenuity of the Egyptians as they developed basin irrigation. Their farming practices allowed
them to grow staple food crops, especially grains such as wheat and barley, and industrial crops, such as flax and papyrus.
</item 24>

<item 25>
Qin Zhong
Qin Zhong or Zhong of Qin (, died 822 BC) was the fourth ruler of the state of Qin (r. 844 to 822 BC) during China's Zhou dynasty. Qin at the time was a small
fief that had been granted to his great-grandfather Feizi for his work breeding horses for King Xiao of Zhou. Qin Zhong succeeded his father Gongbo, who died in
845 BC. Their ancestral name was Ying ().
</item 25>

<item 26>
Gongbo
Gongbo (, died 845 BC) was the third ruler of the ancient Chinese state of Qin, founded when his grandfather Feizi was granted a small fief at Qin by King Xiao
of Zhou. Gongbo succeeded his father, the Marquis of Qin, who died in 848 BC, and ruled for three years. He died in 845 BC and was succeeded by his son Qin
Zhong.
</item 26>

<item 27>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered; Banquo's son, Fleance,
escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 27>

<item 28>
Gamal Abdel Nasser
During the presidential referendum in Egypt, Nasser was re-elected to a second term as UAR president and took his oath on 25 March 1965. He was the only
candidate for the position, with virtually all of his political opponents forbidden by law from running for office, and his fellow party members reduced to mere
followers. That same year, Nasser had the Muslim Brotherhood chief ideologue Sayyed Qutb imprisoned. Qutb was charged and found guilty by the court of plotting
to assassinate Nasser, and was executed in 1966. Beginning in 1966, as Egypt's economy slowed and government debt became increasingly burdensome, Nasser began
to ease state control over the private sector, encouraging state-owned bank loans to private business and introducing incentives to increase exports. During the
60's, the Egyptian economy went from sluggishness to the verge of collapse, the society became less free, and Nasser's appeal waned considerably.
</item 28>

<item 29>
Holy of Holies
The Holy of Holies was covered by a veil, and no one was allowed to enter except the High Priest, and even he could only enter once a year on Yom Kippur (the
day of atonement), to offer the blood of sacrifice and incense before the mercy seat. The Bible reports that in the wilderness, on the day that the tabernacle
was first raised up, the cloud of the Lord covered the tabernacle (Exodus 40: 33 - 40: 34). There are other times that this was recorded, and instructions were
given that the Lord would appear in the cloud upon the mercy seat (kapporet), and at that time the priests should not enter into the tabernacle (Leviticus 16:
2). According to the Hebrew Bible, the Holy of Holies contained the Ark of the Covenant with representation of Cherubim. Upon completion of the dedication of
the Tabernacle, the Voice of God spoke to Moses ``from between the Cherubim ''(Numbers 7: 89).
</item 29>

<item 30>
Nile
The Nile (Arabic: النيل‎, written as al-Nīl; pronounced as an-Nīl) is a major north-flowing river in northeastern Africa, and is the longest river in Africa and
the disputed longest river in the world (Brazilian government claims that the Amazon River is longer than the Nile). The Nile, which is about 6,650 km (4,130
mi) long, is an "international" river as its drainage basin covers eleven countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the
Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.The river
Nile has two major tributaries, the White Nile and Blue Nile. The White Nile is considered to be the headwaters and primary stream of the Nile itself. The Blue
Nile, however, is the source of most of the water and silt. The White Nile is longer and rises in the Great Lakes region of central Africa, with the most
distant source still undetermined but located in either Rwanda or Burundi.
</item 30>

<item 31>
La naissance d'Osiris
La naissance d'Osiris, ou La fête Pamilie ("The Birth of Osiris, or The Festival of Pamylia") is a one-act opera by Jean-Philippe Rameau, first performed on 12
October 1754 at Fontainebleau to celebrate the birth of the future King Louis XVI. The libretto is by Rameau's frequent collaborator Louis de Cahusac. Cahusac
styled the work a "ballet allégorique" ("allegorical ballet"), but it is usually categorised as an "acte de ballet". Its slender plot tells of Jupiter's
announcement to a group of Egyptian shepherds of the birth of the god Osiris, who symbolises the baby prince. The piece may have started life as part of a
larger work, "Les beaux jours de l'Amour", an "opéra-ballet" Rameau and Cahusac planned but never completed for reasons which are still uncertain.
</item 31>

<item 32>
An-Nekhel Fortress
The Fortress of an-Nekhel is a Ksar (castle) located in the Nekhel Municipality of the Sinai Peninsula in Egypt. It holds a strategic location at the exact
center of the peninsula. Excavations at the site have revealed remains dating from Ancient Egypt. It has historically been an important stop and staging ground
for Muslim pilgrims undertaking the Hajj or Umra, holy Muslim pilgrimages.
</item 32>

<item 33>
Cap of invisibility
In classical mythology, the Cap of Invisibility (Ἅϊδος κυνέην (H) aïdos kuneēn in Greek, lit. dog - skin of Hades) is a helmet or cap that can turn the wearer
invisible. It is also known as the Cap of Hades, Helm of Hades, or Helm of Darkness. Wearers of the cap in Greek myths include Athena, the goddess of wisdom,
the messenger god Hermes, and the hero Perseus. The Cap of Invisibility enables the user to become invisible to other supernatural entities, functioning much
like the cloud of mist that the gods surround themselves in to become undetectable.
</item 33>

<item 34>
Religion in ancient Rome
In 295, a certain Maximilian refused military service; in 298 Marcellus renounced his military oath. Both were executed for treason; both were Christians. At
some time around 302, a report of ominous haruspicy in Diocletian's domus and a subsequent (but undated) dictat of placatory sacrifice by the entire military
triggered a series of edicts against Christianity. The first (303 AD) "ordered the destruction of church buildings and Christian texts, forbade services to be
held, degraded ofﬁcials who were Christians, re-enslaved imperial freedmen who were Christians, and reduced the legal rights of all Christians... [Physical] or
capital punishments were not imposed on them" but soon after, several Christians suspected of attempted arson in the palace were executed. The second edict
threatened Christian priests with imprisonment and the third offered them freedom if they performed sacrifice. An edict of 304 enjoined universal sacrifice to
traditional gods, in terms that recall the Decian edict.
</item 34>

<item 35>
Rosetta Stone
The stone, carved in black granodiorite during the Hellenistic period, is believed to have originally been displayed within a temple, possibly at nearby Sais.
It was probably moved during the early Christian or medieval period, and was eventually used as building material in the construction of Fort Julien near the
town of Rashid (Rosetta) in the Nile Delta. It was rediscovered there in July 1799 by a French soldier named Pierre - François Bouchard during the Napoleonic
campaign in Egypt. It was the first Ancient Egyptian bilingual text recovered in modern times, and it aroused widespread public interest with its potential to
decipher this previously untranslated hieroglyphic language. Lithographic copies and plaster casts began circulating among European museums and scholars.
Meanwhile, British troops defeated the French in Egypt in 1801, and the original stone came into British possession under the Capitulation of Alexandria and was
transported to London. It has been on public display at the British Museum almost continuously since 1802, and is the most - visited object there.
</item 35>

<item 36>
Ahmose-Henuttamehu
Ahmose-Henuttamehu was a daughter of Pharaoh Seqenenre Tao by his sister-wife Ahmose Inhapy. She was probably married to her half-brother Pharaoh Ahmose I,
since her titles include King’s Wife ("hmt-nisw"), Great King’s Wife ("hmt-niswt-wrt"), King’s Daughter ("s3t-niswt") and King’s Sister ("snt-niswt").
Ahmose-Henuttamehu was a half-sister to the Great Royal Wife and God's Wife of Amun Ahmose-Nefertari.
</item 36>

<item 37>
Africa
In the late 19th century, the European imperial powers engaged in a major territorial scramble and occupied most of the continent, creating many colonial
territories, and leaving only two fully independent states: Ethiopia (known to Europeans as ``Abyssinia ''), and Liberia. Egypt and Sudan were never formally
incorporated into any European colonial empire; however, after the British occupation of 1882, Egypt was effectively under British administration until 1922.
</item 37>

<item 38>
Ministry of Finance (Egypt)
The Ministry of Finance of Egypt is part of the Cabinet of Egypt. It is responsible for increasing the rate of economic growth and job creation, thus
contributing to raising the standard of living of the individual and society as a whole. The current minister is Amr El-Garhy. It is located in Ministry of
Finance Towers, Nasr City.
</item 38>

<item 39>
Religion in ancient Rome
In the wake of religious riots in Egypt, the emperor Decius decreed that all subjects of the Empire must actively seek to benefit the state through witnessed
and certified sacrifice to "ancestral gods" or suffer a penalty: only Jews were exempt. Decius' edict appealed to whatever common mos maiores might reunite a
politically and socially fractured Empire and its multitude of cults; no ancestral gods were specified by name. The fulfillment of sacrificial obligation by
loyal subjects would define them and their gods as Roman. Roman oaths of loyalty were traditionally collective; the Decian oath has been interpreted as a design
to root out individual subversives and suppress their cults, but apostasy was sought, rather than capital punishment. A year after its due deadline, the edict
expired.
</item 39>

<item 40>
Giovanni Battista Caviglia
Giovanni Battista Caviglia (1770 in Genoa – September 7, 1845 in Paris) was an explorer, navigator and Italian Egyptologist. He was one of the pioneers of
Egyptian archeology of his time. He was influential in the excavation of the Sphinx of Giza near Cairo.
</item 40>

<item 41>
Mark Lehner
Mark Lehner is an American archaeologist with more than 30 years of experience excavating in Egypt. He was born in North Dakota in 1950. His approach, as
director of Ancient Egypt Research Associates (AERA), is to conduct interdisciplinary archaeological investigation. Every excavated object is examined by
specialists to create an overall picture of an archaeological site—from the buildings down to the pollen spores. His international team currently runs the Giza
Plateau Mapping Project, excavating and mapping the ancient city of the builders of the Giza pyramid complex, which dates to the fourth dynasty of Egypt. He
discovered that Pyramid G1-a, one of the subsidiary pyramids of the Great Pyramid, belonged to Hetepheres I; it was originally thought to belong to Queen
Meritites I.
</item 41>

<item 42>
Apollonian and Dionysian
Although the use of the concepts of the Apollonian and Dionysian is linked to Nietzsche's The Birth of Tragedy, the terms were used before him in German
culture. The poet Hölderlin spoke of them, while Winckelmann talked of Bacchus, the god of wine. Rudolf Steiner as well treated in depth of the Apollonian and
Dionysian (called ``Apollinisches und Dionysisches ''in German) and placed them in the general history and spiritual evolution of mankind.
</item 42>

<item 43>
King Kobra III
King Kobra III, released in 1988 on New Renaissance Records, was the first and last album by the Edwards, Michael-Phillips, Northrup, Hart and Appice line-up of
King Kobra. After the demise of the original line-up, remaining members Carmine Appice and David Michael-Phillips teamed up with Johnny Edwards, Jeff Northrup
and Larry Hart, all 3 members of the Sacramento, CA band Northrup at the time.
</item 43>

<item 44>
Nick Bottom
Nick Bottom is a character in Shakespeare's "A Midsummer Night's Dream" who provides comic relief throughout the play. A weaver by trade, he is famously known
for getting his head transformed into that of a donkey by the elusive Puck. Bottom and Puck are the only two characters who converse with and progress the three
central stories in the whole play. Puck is first introduced in the fairies' story and creates the drama of the lovers' story by messing up who loves whom, and
places the donkey head on Bottom's in his story. Similarly, Bottom is performing in a play in his story intending it to be presented in the lovers' story, as
well as interacting with Titania in the fairies' story.
</item 44>

<item 45>
Mercury (planet)
Mercury is the smallest and innermost planet in the Solar System. Its orbital period around the Sun of 88 days is the shortest of all the planets in the Solar
System. It is named after the Roman deity Mercury, the messenger to the gods.
</item 45>

<item 46>
Hellenistic period
The worship of dynastic ruler cults was also a feature of this period, most notably in Egypt, where the Ptolemies adopted earlier Pharaonic practice, and
established themselves as god-kings. These cults were usually associated with a specific temple in honor of the ruler such as the Ptolemaieia at Alexandria and
had their own festivals and theatrical performances. The setting up of ruler cults was more based on the systematized honors offered to the kings (sacrifice,
proskynesis, statues, altars, hymns) which put them on par with the gods (isotheism) than on actual belief of their divine nature. According to Peter Green,
these cults did not produce genuine belief of the divinity of rulers among the Greeks and Macedonians. The worship of Alexander was also popular, as in the long
lived cult at Erythrae and of course, at Alexandria, where his tomb was located.
</item 46>

<item 47>
History of medicine
The earliest known physician is also credited to ancient Egypt: Hesy - Ra, ``Chief of Dentists and Physicians ''for King Djoser in the 27th century BCE. Also,
the earliest known woman physician, Peseshet, practiced in Ancient Egypt at the time of the 4th dynasty. Her title was`` Lady Overseer of the Lady Physicians.''
In addition to her supervisory role, Peseshet trained midwives at an ancient Egyptian medical school in Sais.
</item 47>

<item 48>
Classical music
Burgh (2006), suggests that the roots of Western classical music ultimately lie in ancient Egyptian art music via cheironomy and the ancient Egyptian orchestra,
which dates to 2695 BC. This was followed by early Christian liturgical music, which itself dates back to the Ancient Greeks[citation needed]. The development
of individual tones and scales was made by ancient Greeks such as Aristoxenus and Pythagoras. Pythagoras created a tuning system and helped to codify musical
notation. Ancient Greek instruments such as the aulos (a reed instrument) and the lyre (a stringed instrument similar to a small harp) eventually led to the
modern-day instruments of a classical orchestra. The antecedent to the early period was the era of ancient music before the fall of the Roman Empire (476 AD).
Very little music survives from this time, most of it from ancient Greece.
</item 48>

<item 49>
Nile
The Nile (Arabic: النيل ‎) is a major north - flowing river in northeastern Africa, and is commonly regarded as the longest river in the world, though some
sources cite the Amazon River as the longest. The Nile, which is 6,853 km (4,258 miles) long, is an ``international ''river as its drainage basin covers eleven
countries, namely, Tanzania, Uganda, Rwanda, Burundi, the Democratic Republic of the Congo, Kenya, Ethiopia, Eritrea, South Sudan, Republic of the Sudan and
Egypt. In particular, the Nile is the primary water source of Egypt and Sudan.
</item 49>

<item 50>
Nightcrawler (comics)
After hinting for many years that Mystique was indeed Nightcrawler's biological mother, it was confirmed by writer Scott Lobdell in X-Men Unlimited # 4. In
2003, it was revealed that although Mystique was married to a wealthy German, Herr Wagner, Nightcrawler's father was Azazel, a member of a race of demonic -
looking mutants known as the Neyaphem which date back to Biblical times that were banished to another dimension by a race of angelic mutants. The storyline was
furthered by the revelation that fellow X-Man Archangel's healing blood did not heal Nightcrawler, and in fact caused him great pain.
</item 50>

<item 51>
Egypt
The Pew Forum on Religion & Public Life ranks Egypt as the fifth worst country in the world for religious freedom. The United States Commission on International
Religious Freedom, a bipartisan independent agency of the US government, has placed Egypt on its watch list of countries that require close monitoring due to
the nature and extent of violations of religious freedom engaged in or tolerated by the government. According to a 2010 Pew Global Attitudes survey, 84% of
Egyptians polled supported the death penalty for those who leave Islam; 77% supported whippings and cutting off of hands for theft and robbery; and 82% support
stoning a person who commits adultery.
</item 51>

<item 52>
Lake Manzala
Lake Manzala ( "baḥīrat manzala"), also Manzaleh, is a brackish lake, sometimes called a lagoon, in northeastern Egypt on the Nile Delta near Port Said and a
few miles from the ancient ruins at Tanis. It is the largest of the northern deltaic lakes of Egypt. As of 2008 it is 47 km long and 30 km wide.
</item 52>

<item 53>
History of timekeeping devices
The oldest known sundial is from Egypt; it dates back to around 1500 BC (19th Dynasty), and was discovered in the Valley of the Kings in 2013. Sundials have
their origin in shadow clocks, which were the first devices used for measuring the parts of a day. Ancient Egyptian obelisks, constructed about 3500 BC, are
also among the earliest shadow clocks.
</item 53>

<item 54>
Coptic language
Coptic or Coptic Egyptian (Bohairic: ϯⲙⲉⲧⲣⲉⲙⲛ̀ⲭⲏⲙⲓ ti. met. rem. ən. k ēmi and Sahidic: ⲧⲙⲛ̄ⲧⲣⲙ̄ⲛ̄ⲕⲏⲙⲉ t. mənt. rəm. ən. kēme) is the latest stage of the
Egyptian language, a northern Afro - Asiatic language spoken in Egypt until at least the 17th century. Egyptian began to be written in the Coptic alphabet, an
adaptation of the Greek alphabet with the addition of six or seven signs from demotic to represent Egyptian sounds the Greek language did not have, in the first
century AD.
</item 54>

<item 55>
Primus inter pares
Primus inter pares (Ancient Greek: Πρῶτος μεταξὺ ἴσων, prōtos metaxỳ ísōn) is a Latin phrase meaning first among equals. It is typically used as an honorary
title for those who are formally equal to other members of their group but are accorded unofficial respect, traditionally owing to their seniority in office.
Historically, the princeps senatus of the Roman Senate was such a figure and initially bore only the distinction that he was allowed to speak first during
debate. Also, Constantine the Great was given the role of primus inter pares. However, the term is also often used ironically or self - deprecatingly by leaders
with much higher status as a form of respect, camaraderie, or propaganda. After the fall of the Republic, Roman emperors initially referred to themselves only
as princeps despite having power of life and death over their ``fellow citizens ''.
</item 55>

<item 56>
Egypt
On 18 January 2014, the interim government successfully institutionalised a more secular constitution. The president is elected to a four-year term and may
serve 2 terms. The parliament may impeach the president. Under the constitution, there is a guarantee of gender equality and absolute freedom of thought. The
military retains the ability to appoint the national Minister of Defence for the next 8 years. Under the constitution, political parties may not be based on
"religion, race, gender or geography".
</item 56>

<item 57>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene (Banquet Scene), causing Macbeth to react with alarm during a public feast.
</item 57>

<item 58>
History of Rome
After 650 BC, the Etruscans became dominant in Italy and expanded into north - central Italy. Roman tradition claimed that Rome had been under the control of
seven kings from 753 to 509 BC beginning with the mythical Romulus who was said to have founded the city of Rome along with his brother Remus. The last three
kings were said to be Etruscan (at least partially) -- namely Tarquinius Priscus, Servius Tullius and Tarquinius Superbus. (Priscus is said by the ancient
literary sources to be the son of a Greek refugee and an Etruscan mother.) Their names refer to the Etruscan town of Tarquinia.
</item 58>

<item 59>
Egypt
Ethnic Egyptians are by far the largest ethnic group in the country, constituting 91% of the total population. Ethnic minorities include the Abazas, Turks,
Greeks, Bedouin Arab tribes living in the eastern deserts and the Sinai Peninsula, the Berber-speaking Siwis (Amazigh) of the Siwa Oasis, and the Nubian
communities clustered along the Nile. There are also tribal Beja communities concentrated in the south-eastern-most corner of the country, and a number of Dom
clans mostly in the Nile Delta and Faiyum who are progressively becoming assimilated as urbanisation increases.
</item 59>

<item 60>
Umayyad Caliphate
The Umayyads have met with a largely negative reception from later Islamic historians, who have accused them of promoting a kingship (mulk, a term with
connotations of tyranny) instead of a true caliphate (khilafa). In this respect it is notable that the Umayyad caliphs referred to themselves not as khalifat
rasul Allah ("successor of the messenger of God", the title preferred by the tradition), but rather as khalifat Allah ("deputy of God"). The distinction seems
to indicate that the Umayyads "regarded themselves as God's representatives at the head of the community and saw no need to share their religious power with, or
delegate it to, the emergent class of religious scholars." In fact, it was precisely this class of scholars, based largely in Iraq, that was responsible for
collecting and recording the traditions that form the primary source material for the history of the Umayyad period. In reconstructing this history, therefore,
it is necessary to rely mainly on sources, such as the histories of Tabari and Baladhuri, that were written in the Abbasid court at Baghdad.
</item 60>

<item 61>
The Reaper (Grave Digger album)
The Reaper is the fifth studio album by the German Power metal and speed metal band Grave Digger. It was released on 2 November 1993 for the label GUN Records.
This was the band's return after a long , released seven years after their previous album "Stronger Than Ever".
</item 61>

<item 62>
Banquo
Lord Banquo , the Thane of Lochaber, is a character in William Shakespeare's 1606 play "Macbeth". In the play, he is at first an ally to Macbeth (both are
generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will not
be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 62>

<item 63>
Hellenistic period
Ptolemy's family ruled Egypt until the Roman conquest of 30 BC. All the male rulers of the dynasty took the name Ptolemy. Ptolemaic queens, some of whom were
the sisters of their husbands, were usually called Cleopatra, Arsinoe or Berenice. The most famous member of the line was the last queen, Cleopatra VII, known
for her role in the Roman political battles between Julius Caesar and Pompey, and later between Octavian and Mark Antony. Her suicide at the conquest by Rome
marked the end of Ptolemaic rule in Egypt though Hellenistic culture continued to thrive in Egypt throughout the Roman and Byzantine periods until the Muslim
conquest.
</item 63>

<item 64>
Kappa Fornacis
In terms of an object on the celestial sphere, Kappa Fornacis is a fifth magnitude star that lies close to the border between the northerly border of Fornax
with Cetus. At magnitude 5.2, it is approximately the seventh-brightest star in the constellation.
</item 64>

<item 65>
Godsmack
In 2002, Erna was asked to write and perform a song for the soundtrack to The Scorpion King. The motion picture was the third in the Mummy saga, and was a
spin-off prequel of the Mummy series. The song Godsmack wrote and performed was titled "I Stand Alone" and the song became the number 1 single at Rock Radio and
the most played Active Rock song in 2002 for 14 weeks straight. It was also used in the game Prince of Persia: Warrior Within.
</item 65>

<item 66>
Dione (mythology)
Dione (; "Dios" "She-Zeus" or "dios" "divine one") is the name of four women in ancient Greek mythology, and one in the Phoenician religion described in the
"Sanchuniathon". "Dione" is translated as "Goddess", and given the same etymological derivation as the names "Zeus", "Diana", et al. Very little information
exists about these nymphs or goddesses, although at least one is described as beautiful and is sometimes associated with water or the sea. Perhaps this same one
was worshiped as a mother goddess who presided over the oracle at Dodona, Greece and was called the mother of Aphrodite.
</item 66>

<item 67>
Ramose and the Tomb Robbers
Ramose and the Tomb Robbers is a 2003 historical novel by British-born Australian author Carole Wilkinson. It is set in ancient Egypt.
</item 67>

<item 68>
Ancient Egyptian deities
The first written evidence of deities in Egypt comes from the Early Dynastic Period (c. 3100–2686 BC). Deities must have emerged sometime in the preceding
Predynastic Period (before 3100 BC) and grown out of prehistoric religious beliefs. Predynastic artwork depicts a variety of animal and human figures. Some of
these images, such as stars and cattle, are reminiscent of important features of Egyptian religion in later times, but in most cases there is not enough
evidence to say whether the images are connected with deities. As  Egyptian society grew more sophisticated, clearer signs of religious activity appeared. The
earliest known temples appeared in the last centuries of the predynastic era, along with images that resemble the iconographies of known deities: the falcon
that represents Horus and several other gods, the crossed arrows that stand for Neith, and the enigmatic "Set animal" that represents Set.
</item 68>

<item 69>
Epigoni
In Greek mythology, Epigoni (; from , meaning "offspring") are the sons of the Argive heroes who had fought and been killed in the first Theban war, the subject
of the "Thebaid", in which Polynices and six allies (the Seven Against Thebes) attacked Thebes because Polynices' brother, Eteocles, refused to give up the
throne as promised. The second Theban war, also called the war of the Epigoni, occurred ten years later, when the Epigoni, wishing to avenge the death of their
fathers, attacked Thebes.
</item 69>

<item 70>
Kubera
Originally described as the chief of evil spirits in Vedic - era texts, Kubera acquired the status of a Deva (god) only in the Purana s and the Hindu epics. The
scriptures describe that Kubera once ruled Lanka, but was overthrown by his demon half - brother Ravana, later settling in the city of Alaka in the Himalayas.
Descriptions of the ``glory ''and`` splendours'' of Kubera's city are found in many scriptures.
</item 70>

<item 71>
Liu Yin (Southern Han)
Liu Yin (劉隱) (874 – April 4, 911), formally Prince Xiang of Nanhai (南海襄王), later further posthumously honored Emperor Xiang (襄皇帝) with the temple name of
Liezong (烈宗) by his younger brother Liu Yan, was a warlord late in the Chinese dynasty Tang Dynasty and Tang's succeeding dynasty Later Liang of the Five
Dynasties and Ten Kingdoms period, who ruled Qinghai Circuit (清海, headquartered in modern Guangzhou, Guangdong) as its military governor ("Jiedushi"). It was on
the basis of his rule that Liu Yan was later able to establish the state of Southern Han.
</item 71>

<item 72>
Mandate of Heaven
The prosperous Shang dynasty saw its rule filled with many outstanding accomplishments. Notably, the dynasty lasted for a considerable time during which 31
kings ruled over an extended period of 17 generations. During this period, the dynasty enjoyed a period of peace and tranquility in which citizens could make a
good living. The government was originally able to control most of its internal affairs due to the firm support provided by the people. As time went on,
however, the rulers' abuse of the other social classes led to social unrest and instability. The corruption in this dynasty created the conditions necessary for
a new ruling house to rise -- the Zhou dynasty. Rebellion against the Shang was led by Zhou Wu. They created the Mandate of Heaven to explain their right to
assume rule and presumed that the only way to hold the mandate was to rule well in the eyes of Heaven. They believed that the Shang ruling house had become
morally corrupt, and that the Shang leaders' loss of virtue entitled their own house to take over. The overthrow of the Shang Dynasty, they said, was in
accordance with the mandate given by Heaven.
</item 72>

<item 73>
Hagar
Hagar (/ heɪˈɡɑːr / hay - GAR; Hebrew: הָגָר, Modern Hagar, Tiberian Hāgār, of uncertain origin Arabic: هاجر ‎ ‎ Hājar; Latin: Agar) is a biblical person in the
Book of Genesis. She was an Egyptian handmaid of Sarai (Sarah), who gave her to Abraham to bear a child. The product of the union was Abraham's firstborn,
Ishmael, the progenitor of the Ishmaelites. Various commentators have connected her to the Hagrites, perhaps as their eponymous ancestor.
</item 73>

<item 74>
Gamal Abdel Nasser
By the end of 1957, Nasser nationalized all remaining British and French assets in Egypt, including the tobacco, cement, pharmaceutical, and phosphate
industries. When efforts to offer tax incentives and attract outside investments yielded no tangible results, he nationalized more companies and made them a
part of his economic development organization. He stopped short of total government control: two-thirds of the economy was still in private hands. This effort
achieved a measure of success, with increased agricultural production and investment in industrialization. Nasser initiated the Helwan steelworks, which
subsequently became Egypt's largest enterprise, providing the country with product and tens of thousands of jobs. Nasser also decided to cooperate with the
Soviet Union in the construction of the Aswan Dam to replace the withdrawal of US funds.
</item 74>

<item 75>
Muammar Gaddafi
After Nasser died in November 1970, his successor, Anwar Sadat, suggested that rather than a unified state, they create a political federation, implemented in
April 1971; in doing so, Egypt, Syria and Sudan got large grants of Libyan oil money. In February 1972, Gaddafi and Sadat signed an unofficial charter of
merger, but it was never implemented as relations broke down the following year. Sadat became increasingly wary of Libya's radical direction, and the September
1973 deadline for implementing the Federation passed by with no action taken.
</item 75>

<item 76>
Flooding of the Nile
The flooding of the Nile (Arabic: عيد وفاء النيل ‎, translit. eid wafa al - nayl) has been an important natural cycle in Egypt since ancient times. It is
celebrated by Egyptians as an annual holiday for two weeks starting August 15, known as Wafaa El - Nil. It is also celebrated in the Coptic Church by
ceremonially throwing a martyr's relic into the river, hence the name, The Martyr's Finger (Coptic: ⲡⲓⲧⲏⲃ ⲛⲙⲁⲣⲧⲏⲣⲟⲥ, Arabic: Esba `al - shahīd ‎). Ancient
Egyptians believed that the Nile flooded every year because of Isis's tears of sorrow for her dead husband, Osiris.
</item 76>

<item 77>
Romance of the Underworld
Romance of the Underworld is a 1928 American silent film drama produced and distributed by Fox Film Corporation. Directed by Irving Cummings and starring Mary
Astor. It is taken from a stage play called "A Romance of the Underworld" by Paul Armstrong. A previous version of the story was filmed as "A Romance of the
Underworld" in 1918 by director James Kirkwood with Catherine Calvert in Astor's part. The 1928 film is extant at the Museum of Modern Art. And also in a
European archive.
</item 77>

<item 78>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 78>

<item 79>
Peredurus
Peredurus () is a legendary king of the Britons in Geoffrey of Monmouth's pseudohistorical chronicle "Historia Regum Britanniae". According to Geoffrey, he was
the youngest son of King Morvidus and brother of Gorbonianus, Archgallo, Elidurus, and Ingenius.
</item 79>

<item 80>
Ur
Ur (Sumerian: Urim; Sumerian Cuneiform: 𒋀𒀕𒆠 URIM or 𒋀𒀊𒆠 URIM; Akkadian: Uru; Arabic: أور ‎ ‎) was an important Sumerian city - state in ancient Mesopotamia,
located at the site of modern Tell el - Muqayyar (Arabic: تل المقير ‎ ‎) in south Iraq's Dhi Qar Governorate. Although Ur was once a coastal city near the mouth
of the Euphrates on the Persian Gulf, the coastline has shifted and the city is now well inland, on the south bank of the Euphrates, 16 kilometres (9.9 mi) from
Nasiriyah in modern - day Iraq.
</item 80>

<item 81>
Beyond the Grave
Beyond the Grave is the fourth book in "The 39 Clues" series first published in June 2, 2009 and written by Jude Watson. Thematically the novel uses Biblical
knowledge, prophecy, and spiritual topics to explore the afterlife. Amy and Dan Cahill, the protagonists, travel to Egypt because of a clue they discovered in
"The Sword Thief". The symbols in the middle of the book translate "Alistair was there the night they died."
</item 81>

<item 82>
Gamal Abdel Nasser
Simultaneous with Israel's February raid, the Baghdad Pact was formed between some regional allies of the UK. Nasser considered the Baghdad Pact a threat to his
efforts to eliminate British military influence in the Middle East, and a mechanism to undermine the Arab League and "perpetuate [Arab] subservience to Zionism
and [Western] imperialism". Nasser felt that if he was to maintain Egypt's regional leadership position he needed to acquire modern weaponry to arm his
military. When it became apparent to him that Western countries would not supply Egypt under acceptable financial and military terms, Nasser turned to the
Eastern Bloc and concluded a US$320,000,000 armaments agreement with Czechoslovakia on 27 September. Through the Czechoslovakian arms deal, the balance of power
between Egypt and Israel was more or less equalized and Nasser's role as the Arab leader defying the West was enhanced.
</item 82>

<item 83>
Umayyad Caliphate
Uthman also consolidated Muawiyah's governorship of Syria by granting him control over a larger area and appointed his foster brother Abdullah ibn Saad as the
Governor of Egypt. However, since Uthman never named an heir, he cannot be considered the founder of a dynasty.
</item 83>

<item 84>
Roman Republic
The exact date of transition can be a matter of interpretation. Historians have variously proposed Julius Caesar's crossing of the Rubicon River in 49 BC,
Caesar's appointment as dictator for life in 44 BC, and the defeat of Mark Antony and Cleopatra at the Battle of Actium in 31 BC. However, most use the same
date as did the ancient Romans themselves, the Roman Senate's grant of extraordinary powers to Octavian and his adopting the title Augustus in 27 BC, as the
defining event ending the Republic.
</item 84>

<item 85>
List of English monarchs
This list of kings and queens of the Kingdom of England begins with Alfred the Great, King of Wessex, one of the petty kingdoms to rule a portion of modern
England. Alfred styled himself King of the Anglo - Saxons and while he was not the first king to lay claim to rule all of the English, his rule represents the
first unbroken line of Kings to rule the whole of England, the House of Wessex. The last monarch of a distinct kingdom of England was Queen Anne, who became
Queen of Great Britain when England merged with Scotland to form a union in 1707. For monarchs after Queen Anne, see List of British monarchs.
</item 85>

<item 86>
North African elephant
The North African elephant ("Loxodonta africana pharaohensis") was a subspecies of the African bush elephant ("Loxodonta africana"), or possibly a separate
elephant species, that existed in North Africa, north of the Sahara, until becoming extinct in Roman times. These were the famous war elephants used by Carthage
in the Punic Wars, their conflict with the Roman Republic. Although the subspecies has been formally described, it has not been widely recognized by
taxonomists. Other names for this animal include the "North African forest elephant", "Carthaginian elephant", and "Atlas elephant". Originally, its natural
range probably extended across North Africa and down to the present Sudanese and Eritrean coasts.
</item 86>

<item 87>
Eldol
Eldol () is a legendary king of Britain in Geoffrey of Monmouth's c. 1136 work "Historia Regum Britanniae" ("The History of the Kings of Britain").
</item 87>

<item 88>
The Thinker
The Thinker () is a bronze sculpture by Auguste Rodin, usually placed on a stone pedestal. The work shows a nude male figure of heroic size sitting on a rock
with his chin resting on one hand as though deep in thought, often used as an image to represent philosophy. There are about 28 full-sized castings, in which
the figure is about 186 cm high, though not all were made during Rodin's lifetime and under his supervision. There are various other versions, as well, several
in plaster, and studies and posthumous castings exist in a range of sizes. Rodin first conceived the figure as part of his work "The Gates of Hell" commissioned
in 1880, but the first of the familiar monumental bronze castings did not appear until 1904.
</item 88>

<item 89>
Oxyrhynchus
For more than 1000 years, the inhabitants of Bahnasa dumped garbage at a series of sites out in the desert sands beyond the town limits. The fact that the town
was built on a canal rather than on the Nile itself was important, because this meant that the area did not flood every year with the rising of the river, as
did the districts along the riverbank. When the canals dried up, the water table fell and never rose again. The area west of the Nile has virtually no rain, so
the garbage dumps of Oxyrhynchus were gradually covered with sand and were forgotten for another 1000 years.
</item 89>

<item 90>
Imbaba Bridge
The Imbaba Bridge is a major railway bridge located in Cairo, Egypt across the Nile River. It is located about 935 kilometers downstream from Aswan Dam. Imbaba
Bridge is currently the only railway bridge across the Nile in Cairo. The current version of the bridge was built between 1912 and 1924 by the Belgian firm
Baume-Marpent.
</item 90>

<item 91>
List of British monarchy records
The longest - lived British monarch and ruler is Queen Elizabeth II, the current monarch, who is aged 7004334780000000000 ♠ 91 years, 240 days.
</item 91>

<item 92>
Septimius Severus
Septimius Severus (; ; 11 April 145 – 4 February 211), also known as Severus, was Roman emperor from 193 to 211. He was born in Leptis Magna in the Roman
province of Africa. As a young man he advanced through the "cursus honorum"—the customary succession of offices—under the reigns of Marcus Aurelius and
Commodus. Severus seized power after the death of Emperor Pertinax in 193 during the Year of the Five Emperors.
</item 92>

<item 93>
Ashur-nirari V
Ashur-nirari V was a son of Adad-nirari III, and preceded by his brother, Ashur-dan III. He inherited a difficult situation from his predecessor. The Assyrian
rulership was severely limited by the influence of court dignitaries, particularly that of Shamshi-ilu, who was the commander-in-chief (turtanu). According to
the eponym canon, for four years the king was compelled to stay "in the land." It was customary for the Assyrian king to campaign every year, and such an
indication usually meant the kingship had been seriously weakened. In his fourth and fifth regnal years, however, he campaigned to Namri (Namar). In 746 BC, a
revolt broke out again, and in the following year the throne was seized by Tiglath-Pileser III, who may have been his brother or his son, or, alternatively, a
usurper with no relationship to the previous royal house at all.
</item 93>

<item 94>
Nile
It flows north through Tanzania, Lake Victoria, Uganda and South Sudan.  The Blue Nile begins at Lake Tana in Ethiopia and flows into Sudan from the southeast.
The two rivers meet just north of the Sudanese capital of Khartoum.The northern section of the river flows north almost entirely through the Sudanese desert to
Egypt, then ends in a large delta and flows into the Mediterranean Sea. Egyptian civilization and Sudanese kingdoms have depended on the river since ancient
times. Most of the population and cities of Egypt lie along those parts of the Nile valley north of Aswan, and nearly all the cultural and historical sites of
Ancient Egypt are found along river banks.
</item 94>

<item 95>
Religion in ancient Rome
Livy presents these as signs of widespread failure in Roman religio. The major prodigies included the spontaneous combustion of weapons, the apparent shrinking
of the sun's disc, two moons in a daylit sky, a cosmic battle between sun and moon, a rain of red-hot stones, a bloody sweat on statues, and blood in fountains
and on ears of corn: all were expiated by sacrifice of "greater victims". The minor prodigies were less warlike but equally unnatural; sheep become goats, a hen
become a cock (and vice versa) – these were expiated with "lesser victims". The discovery of an androgynous four-year-old child was expiated by its drowning and
the holy procession of 27 virgins to the temple of Juno Regina, singing a hymn to avert disaster: a lightning strike during the hymn rehearsals required further
expiation. Religious restitution is proved only by Rome's victory.
</item 95>

<item 96>
Hapi (Son of Horus)
Hapi, sometimes transliterated as Hapy, is one of the Four sons of Horus in ancient Egyptian religion, depicted in funerary literature as protecting the throne
of Osiris in the Underworld. Hapi was the son of Heru-ur and Isis or Serqet. He is not to be confused with another god of the same name. He is commonly depicted
with the head of a hamadryas baboon, and is tasked with protecting the lungs of the deceased, hence the common depiction of a hamadryas baboon head sculpted as
the lid of the canopic jar that held the lungs. Hapi is in turn protected by the goddess Nephthys. When his image appears on the side of a coffin, he is usually
aligned with the side intended to face north. When embalming practices changed during the Third Intermediate Period and the mummified organs were placed back
inside the body, an amulet of Hapi would be included in the body cavity.
</item 96>

<item 97>
Aegialeus (King of Argos)
Aegialeus was identified as one of the Epigoni, who avenged their fathers' disastrous attack on the city of Thebes by retaking the city, by both Pausanias and
Hellanikos. While his father was the only one of the Seven Against Thebes who did not die in the battle, Aegialeus was the only one of the leaders of the
Epigoni who was killed when they retook the city. Laodamas, the son of Eteocles, killed him at Glisas, and he was buried at Pagae in Megaris. Adrastus died of
grief after his son's death, and Diomedes, Adrastus' grandson by his daughter Deipyle, succeeded him. Aegialeus' son was Cyanippus, who took the throne
following the exile of Diomedes. He was worshipped as a hero at Pegae in Megaris, and it was believed that his body had been conveyed thither from Thebes and
been buried there
</item 97>

<item 98>
Egypt
Egypt also hosts an unknown number of refugees and asylum seekers, estimated to be between 500,000 and 3 million. There are some 70,000 Palestinian refugees,
and about 150,000 recently arrived Iraqi refugees, but the number of the largest group, the Sudanese, is contested.[nb 1] The once-vibrant and ancient Greek and
Jewish communities in Egypt have almost disappeared, with only a small number remaining in the country, but many Egyptian Jews visit on religious or other
occasions and tourism. Several important Jewish archaeological and historical sites are found in Cairo, Alexandria and other cities.
</item 98>

<item 99>
The Pharaohs' Woman
The Pharaohs' Woman () is a 1960 historical period drama film directed by Victor Tourjansky and starring John Drew Barrymore. The film is set in Ancient Egypt
during the 31st century BCE (shortly after the unification of Upper and Lower Egypt) and pertains to a love story set against the backdrop of a power struggle
between a prince of the former ruling dynasty of Lower Egypt and the new overlords from Upper Egypt. It was the first feature film shot in Techniscope.
</item 99>

<item 100>
One Ring
The One Ring was forged by the Dark Lord Sauron during the Second Age to gain dominion over the free peoples of Middle - earth. In disguise as Annatar, or
``Lord of Gifts '', he aided the Elven smiths of Eregion and their leader Celebrimbor in the making of the Rings of Power. He then forged the One Ring himself
in the fires of Mount Doom.
</item 100>
=== END ITEM id=e984b341988a6674 ===
