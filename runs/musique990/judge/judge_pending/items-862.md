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

This file has 4 items.

=== ITEM id=3c680d599713ca01 ===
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
Ahmose-Henuttamehu
Ahmose-Henuttamehu was a daughter of Pharaoh Seqenenre Tao by his sister-wife Ahmose Inhapy. She was probably married to her half-brother Pharaoh Ahmose I,
since her titles include King’s Wife ("hmt-nisw"), Great King’s Wife ("hmt-niswt-wrt"), King’s Daughter ("s3t-niswt") and King’s Sister ("snt-niswt").
Ahmose-Henuttamehu was a half-sister to the Great Royal Wife and God's Wife of Amun Ahmose-Nefertari.
</item 1>

<item 2>
Hellenistic period
Ptolemy's family ruled Egypt until the Roman conquest of 30 BC. All the male rulers of the dynasty took the name Ptolemy. Ptolemaic queens, some of whom were
the sisters of their husbands, were usually called Cleopatra, Arsinoe or Berenice. The most famous member of the line was the last queen, Cleopatra VII, known
for her role in the Roman political battles between Julius Caesar and Pompey, and later between Octavian and Mark Antony. Her suicide at the conquest by Rome
marked the end of Ptolemaic rule in Egypt though Hellenistic culture continued to thrive in Egypt throughout the Roman and Byzantine periods until the Muslim
conquest.
</item 2>

<item 3>
Religion in ancient Rome
In the wake of religious riots in Egypt, the emperor Decius decreed that all subjects of the Empire must actively seek to benefit the state through witnessed
and certified sacrifice to "ancestral gods" or suffer a penalty: only Jews were exempt. Decius' edict appealed to whatever common mos maiores might reunite a
politically and socially fractured Empire and its multitude of cults; no ancestral gods were specified by name. The fulfillment of sacrificial obligation by
loyal subjects would define them and their gods as Roman. Roman oaths of loyalty were traditionally collective; the Decian oath has been interpreted as a design
to root out individual subversives and suppress their cults, but apostasy was sought, rather than capital punishment. A year after its due deadline, the edict
expired.
</item 3>

<item 4>
Green
For the ancient Egyptians, green had very positive associations. The hieroglyph for green represented a growing papyrus sprout, showing the close connection
between green, vegetation, vigor and growth. In wall paintings, the ruler of the underworld, Osiris, was typically portrayed with a green face, because green
was the symbol of good health and rebirth. Palettes of green facial makeup, made with malachite, were found in tombs. It was worn by both the living and dead,
particularly around the eyes, to protect them from evil. Tombs also often contained small green amulets in the shape of scarab beetles made of malachite, which
would protect and give vigor to the deceased. It also symbolized the sea, which was called the "Very Green."
</item 4>

<item 5>
Egypt
With over 90 million inhabitants, Egypt is the most populous country in North Africa and the Arab World, the third-most populous in Africa (after Nigeria and
Ethiopia), and the fifteenth-most populous in the world. The great majority of its people live near the banks of the Nile River, an area of about 40,000 square
kilometres (15,000 sq mi), where the only arable land is found. The large regions of the Sahara desert, which constitute most of Egypt's territory, are sparsely
inhabited. About half of Egypt's residents live in urban areas, with most spread across the densely populated centres of greater Cairo, Alexandria and other
major cities in the Nile Delta.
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
Hapi (Son of Horus)
Hapi, sometimes transliterated as Hapy, is one of the Four sons of Horus in ancient Egyptian religion, depicted in funerary literature as protecting the throne
of Osiris in the Underworld. Hapi was the son of Heru-ur and Isis or Serqet. He is not to be confused with another god of the same name. He is commonly depicted
with the head of a hamadryas baboon, and is tasked with protecting the lungs of the deceased, hence the common depiction of a hamadryas baboon head sculpted as
the lid of the canopic jar that held the lungs. Hapi is in turn protected by the goddess Nephthys. When his image appears on the side of a coffin, he is usually
aligned with the side intended to face north. When embalming practices changed during the Third Intermediate Period and the mummified organs were placed back
inside the body, an amulet of Hapi would be included in the body cavity.
</item 7>

<item 8>
Egypt
Although Egypt was a majority Christian country before the 7th Century, after Islam arrived, the country was slowly Islamified to become a majority Muslim
country. Egypt emerged as a centre of politics and culture in the Muslim world. Under Anwar Sadat, Islam became the official state religion and Sharia the main
source of law. It is estimated that 15 million Egyptians follow Native Sufi orders, with the Sufi leadership asserting that the numbers are much greater as many
Egyptian Sufis are not officially registered with a Sufi order.
</item 8>

<item 9>
Cats in ancient Egypt
Cats (Felis silvestris catus), known in ancient Egypt as ``Mau '', were considered sacred in ancient Egyptian society. Based on recent DNA comparisons of living
species, it has been estimated that cats were first domesticated from the Middle Eastern subspecies of the wildcat about 10,000 years ago in the Fertile
Crescent. Thousands of years later, the peoples in what would later be Upper and Lower Egypt had a religion centering on the worship of animals, including cats.
</item 9>

<item 10>
Hetepheres II
During the reign of Khufu, Hetepheres II married her brother, the Crown Prince Kawab, with whom she had at least one child, a daughter named Meresankh III.
After the death of her first husband, she married another of her brothers, Djedefra who later succeeded Khufu as king of Egypt.
</item 10>

<item 11>
Osorkon III
Usermaatre Setepenamun Osorkon III Si-Ese was Pharaoh of Egypt in the 8th Century BC. He is the same person as the Crown Prince and High Priest of Amun Osorkon
B, son of Takelot II by his Great Royal Wife Karomama II. Prince Osorkon B is best attested by his Chronicle—which consists of a series of texts documenting his
activities at Thebes—on the Bubastite Portal at Karnak.  He later reigned as king Osorkon III in Upper Egypt for twenty-eight years after defeating the rival
forces of Pedubast I/Shoshenq VI who had apparently resisted the authority of his father here. Osorkon ruled the last five years of his reign in coregency with
his son, Takelot III, according to Karnak Nile Level Text No. 13. Osorkon III's formal titulary was long and elaborate: Usermaatre Setepenamun, Osorkon Si-Ese
Meryamun, Netjer-Heqa-waset.
</item 11>

<item 12>
Hellenistic period
The worship of dynastic ruler cults was also a feature of this period, most notably in Egypt, where the Ptolemies adopted earlier Pharaonic practice, and
established themselves as god-kings. These cults were usually associated with a specific temple in honor of the ruler such as the Ptolemaieia at Alexandria and
had their own festivals and theatrical performances. The setting up of ruler cults was more based on the systematized honors offered to the kings (sacrifice,
proskynesis, statues, altars, hymns) which put them on par with the gods (isotheism) than on actual belief of their divine nature. According to Peter Green,
these cults did not produce genuine belief of the divinity of rulers among the Greeks and Macedonians. The worship of Alexander was also popular, as in the long
lived cult at Erythrae and of course, at Alexandria, where his tomb was located.
</item 12>

<item 13>
Egypt
The Pew Forum on Religion & Public Life ranks Egypt as the fifth worst country in the world for religious freedom. The United States Commission on International
Religious Freedom, a bipartisan independent agency of the US government, has placed Egypt on its watch list of countries that require close monitoring due to
the nature and extent of violations of religious freedom engaged in or tolerated by the government. According to a 2010 Pew Global Attitudes survey, 84% of
Egyptians polled supported the death penalty for those who leave Islam; 77% supported whippings and cutting off of hands for theft and robbery; and 82% support
stoning a person who commits adultery.
</item 13>

<item 14>
Egypt
Egypt has one of the longest histories of any modern country, arising in the tenth millennium BC as one of the world's first nation states. Considered a cradle
of civilisation, Ancient Egypt experienced some of the earliest developments of writing, agriculture, urbanisation, organised religion and central government.
Iconic monuments such as the Giza Necropolis and its Great Sphinx, as well the ruins of Memphis, Thebes, Karnak, and the Valley of the Kings, reflect this
legacy and remain a significant focus of archaeological study and popular interest worldwide. Egypt's rich cultural heritage is an integral part of its national
identity, having endured, and at times assimilated, various foreign influences, including Greek, Persian, Roman, Arab, Ottoman, and European. Although
Christianised in the first century of the Common Era, it was subsequently Islamised due to the Islamic conquests of the seventh century.
</item 14>

<item 15>
Pinedjem I
Pinedjem I was the High Priest of Amun at Thebes in Ancient Egypt from 1070 to 1032 BC and the "de facto" ruler of the south of the country from 1054 BC. He was
the son of the High Priest Piankh. However, many Egyptologists today believe that the succession in the Amun priesthood actually ran from Piankh to Herihor to
Pinedjem I.
</item 15>

<item 16>
Upper and Lower Egypt
The two kingdoms of Upper and Lower Egypt were united c. 3000 BC, but each maintained its own regalia: the hedjet or White Crown for Upper Egypt and the deshret
or Red Crown for Lower Egypt. Thus, the pharaohs were known as the rulers of the Two Lands, and wore the pschent, a double crown, each half representing
sovereignty of one of the kingdoms. Ancient Egyptian tradition credited Menes, now believed to be the same as Narmer, as the king who united Upper and Lower
Egypt. On the Narmer Palette the king is depicted wearing the Red Crown in one scene and the White crown in another, and thereby showing his rule over both
Lands.
</item 16>

<item 17>
Ramose and the Tomb Robbers
Ramose and the Tomb Robbers is a 2003 historical novel by British-born Australian author Carole Wilkinson. It is set in ancient Egypt.
</item 17>

<item 18>
Kubera
Originally described as the chief of evil spirits in Vedic - era texts, Kubera acquired the status of a Deva (god) only in the Purana s and the Hindu epics. The
scriptures describe that Kubera once ruled Lanka, but was overthrown by his demon half - brother Ravana, later settling in the city of Alaka in the Himalayas.
Descriptions of the ``glory ''and`` splendours'' of Kubera's city are found in many scriptures.
</item 18>

<item 19>
Ancient Egyptian deities
The first written evidence of deities in Egypt comes from the Early Dynastic Period (c. 3100–2686 BC). Deities must have emerged sometime in the preceding
Predynastic Period (before 3100 BC) and grown out of prehistoric religious beliefs. Predynastic artwork depicts a variety of animal and human figures. Some of
these images, such as stars and cattle, are reminiscent of important features of Egyptian religion in later times, but in most cases there is not enough
evidence to say whether the images are connected with deities. As  Egyptian society grew more sophisticated, clearer signs of religious activity appeared. The
earliest known temples appeared in the last centuries of the predynastic era, along with images that resemble the iconographies of known deities: the falcon
that represents Horus and several other gods, the crossed arrows that stand for Neith, and the enigmatic "Set animal" that represents Set.
</item 19>

<item 20>
Mark Lehner
Mark Lehner is an American archaeologist with more than 30 years of experience excavating in Egypt. He was born in North Dakota in 1950. His approach, as
director of Ancient Egypt Research Associates (AERA), is to conduct interdisciplinary archaeological investigation. Every excavated object is examined by
specialists to create an overall picture of an archaeological site—from the buildings down to the pollen spores. His international team currently runs the Giza
Plateau Mapping Project, excavating and mapping the ancient city of the builders of the Giza pyramid complex, which dates to the fourth dynasty of Egypt. He
discovered that Pyramid G1-a, one of the subsidiary pyramids of the Great Pyramid, belonged to Hetepheres I; it was originally thought to belong to Queen
Meritites I.
</item 20>
=== END ITEM id=3c680d599713ca01 ===

=== ITEM id=fdb1958f23507709 ===
Gold sentences and facts:
Sentence 0: Orlando furioso RV 819 (, Teatro San Angelo, Venice 1714) is a three-act opera surviving in manuscript in Antonio Vivaldi's personal library, only partly related to his better known Orlando furioso (RV 728) of 1727. It is a recomposition of an "Orlando furioso" written by Giovanni Alberto Ristori which had been very successfully staged by Vivaldi and his father's "impresa" in 1713, and whose music survives in a few fragments retained in the score of RV 819. Therefore, Vivaldi's first cataloguer Peter Ryom did not assign the opera a RV number, but catalogued it as RV Anh. 84. The libretto was by Grazio Braccioli.
  Fact 0.0: Orlando furioso RV 819 is a three-act opera.
  Fact 0.1: Orlando furioso RV 819 was staged at Teatro San Angelo in Venice in 1714.
  Fact 0.2: Orlando furioso RV 819 survives in manuscript in Antonio Vivaldi's personal library.
  Fact 0.3: Orlando furioso RV 819 is only partly related to Vivaldi's better known Orlando furioso (RV 728) of 1727.
  Fact 0.4: Orlando furioso RV 819 is a recomposition of an 'Orlando furioso' written by Giovanni Alberto Ristori.
  Fact 0.5: Ristori's Orlando furioso was very successfully staged by Vivaldi and his father's 'impresa' in 1713.
  Fact 0.6: The music of Ristori's Orlando furioso survives in a few fragments retained in the score of RV 819.
  Fact 0.7: Peter Ryom, Vivaldi's first cataloguer, did not assign Orlando furioso RV 819 an RV number.
  Fact 0.8: Peter Ryom catalogued Orlando furioso RV 819 as RV Anh. 84.
  Fact 0.9: The libretto of Orlando furioso RV 819 was by Grazio Braccioli.
Sentence 1: Antonio Vivaldi wrote at least three settings of the hymn Gloria in excelsis Deo, whose words date probably from the 4th Century and which is an integral part of the Ordinary of the Mass. Two survive: RV 588 and RV 589. A third, RV 590, is mentioned only in the Kreuzherren catalogue and presumed lost. The RV 589 Gloria is a familiar and popular piece among sacred works by Vivaldi. It was probably written at about the same time as the RV 588, possibly in 1715.
  Fact 1.0: Antonio Vivaldi wrote at least three settings of the hymn Gloria in excelsis Deo.
  Fact 1.1: The words of the Gloria in excelsis Deo date probably from the 4th Century.
  Fact 1.2: The Gloria in excelsis Deo is an integral part of the Ordinary of the Mass.
  Fact 1.3: Two settings of the Gloria by Vivaldi survive: RV 588 and RV 589.
  Fact 1.4: A third Vivaldi setting, RV 590, is mentioned only in the Kreuzherren catalogue and presumed lost.
  Fact 1.5: The RV 589 Gloria is a familiar and popular piece among sacred works by Vivaldi.
  Fact 1.6: The RV 589 Gloria was probably written at about the same time as the RV 588 Gloria.
  Fact 1.7: The RV 589 Gloria was possibly written in 1715.
Sentence 2: The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy. Connecting the sestieri (districts) of San Marco and San Polo, it has been rebuilt several times since its first construction as a pontoon bridge in the 12th century, and is now a significant tourist attraction in the city.
  Fact 2.0: The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy.
  Fact 2.1: The Rialto Bridge connects the sestieri (districts) of San Marco and San Polo.
  Fact 2.2: The Rialto Bridge has been rebuilt several times since its first construction.
  Fact 2.3: The Rialto Bridge was first constructed as a pontoon bridge in the 12th century.
  Fact 2.4: The Rialto Bridge is now a significant tourist attraction in Venice.

Retrieved items:
<item 1>
10th Avenue Bridge
The 10th Avenue Bridge crosses the Mississippi River near downtown Minneapolis, Minnesota and also in proximity to the University of Minnesota. The bridge was
formerly called the Cedar Avenue Bridge from days prior to the construction of the I-35W bridge when it connected to Cedar Ave. The bridge connects 10th Avenue
Southeast, on the east side of the Mississippi River to 19th Avenue South, on the west side. The bridge is considered the crowning achievement of Minneapolis
city engineer Kristoffer Olsen Oustad, who was one of four prominent Norwegian-American men who designed major structures in the region. It was added to the
National Register of Historic Places in 1989, and also marks the downstream boundary of the Saint Anthony Falls Historic District. During the days immediately
following the I-35W bridge collapse, the 10th Avenue Bridge was closed to traffic, then later reopened; it was one of the most used locations from which to view
the wreckage and the recovery efforts.
</item 1>

<item 2>
Ducharme Bridge
The Ducharme Bridge (French: "Pont Ducharme") is a covered bridge with a lattice truss structure, which crosses the Bostonnais River in the center of La
Bostonnais, Quebec. The bridge was built in 1946 and it is long. It was classified as a historic monument in 2006, because it was a late example of an
elaborated town bridge, a truss developed by the Departement of colonization of Quebec at the turn of the 20th century. It was named after Romulus Ducharme, MLA
of Laviolette in 1936-1939 and 1944-1966.
</item 2>

<item 3>
Assut de l'Or Bridge
The Assut de l'Or Bridge (Valencian: "Pont de l'Assut de l'Or", Spanish: "Puente de la Presa del Oro") is a white single-pylon cable-stayed bridge in Valencia,
Spain designed by Valencian architect and civil engineer Santiago Calatrava and completed in December 2008. The name "l'Assut de l'Or" is Valencian for "the Dam
of the Gold" and refers to a dam that was located nearby, although locally it is referred to as "El Jamonero" (The Ham Holder) or "Pont de l'Arpa", Spanish:
"Puente del Arpa" (The Harp Bridge). Calatrava called it the Serreria Bridge.
</item 3>

<item 4>
Bridge of the Gods (land bridge)
The Bridge of the Gods was a natural dam created by the Bonneville Slide, a major landslide that dammed the Columbia River near present-day Cascade Locks,
Oregon in the Pacific Northwest of the United States. The river eventually breached the bridge and washed much of it away, but the event is remembered in local
legends of the Native Americans as the "Bridge of the Gods".
</item 4>

<item 5>
Johann Grabbe
A child prodigy, he became a member of the Bückeburg Court choir at 11, learned the organ from Cornelius Conradus, succeeded him as organist, and was then, like
Heinrich Schütz, awarded a scholarship to study with Giovanni Gabrieli in Venice. While there, Grabbe published his "Primo libro" of madrigals as his graduation
thesis.
</item 5>

<item 6>
Bridge of Sighs
The Bridge of Sighs (Italian: Ponte dei Sospiri) is a bridge located in Venice, northern Italy. The enclosed bridge is made of white limestone, has windows with
stone bars, passes over the Rio di Palazzo, and connects the New Prison (Prigioni Nuove) to the interrogation rooms in the Doge's Palace. It was designed by
Antonio Contino (whose uncle Antonio da Ponte had designed the Rialto Bridge) and was built in 1600.
</item 6>

<item 7>
Francis Scott Key Bridge (Baltimore)
The Francis Scott Key Bridge, also known as the Outer Harbor Bridge or simply the Key Bridge, is a steel arch-shaped continuous through truss bridge spanning
the Patapsco River in Baltimore, Maryland, USA. The main span of is the third longest span of any continuous truss in the world. It is also the longest bridge
in the Baltimore area.
</item 7>

<item 8>
Overture in the French style, BWV 831
The key sequence continues into "Clavier-Übung II" (1735) with two larger works: the Italian Concerto, a seventh down (E to F), and the French Overture, an
augmented fourth up (F to B). Thus this sequence of customary tonalities for 18th-century keyboard compositions is complete, extending from the first letter of
his name (Bach's "home" key, B, in German is B) to the last letter of his name (B in German is H).
</item 8>

<item 9>
Freixo Bridge
The Freixo Bridge () which was inaugurated in 1995 is a Portuguese bridge over the Douro river, connecting Vila Nova de Gaia and Porto. The purpose of its
construction was to create an alternative to Arrábida and D. Luis I bridges. The designers of he bridge are António Reis and Daniel de Sousa. The bridge with
total length of 705 m has 8 spans.
</item 9>

<item 10>
Konrad Adenauer Bridge
The Konrad Adenauer Bridge (in German: Konrad-Adenauer-Brücke) is one of two road bridges crossing the Rhine between the German cities of Mannheim and
Ludwigshafen am Rhein. The other bridge is the Kurt Schumacher Bridge.
</item 10>

<item 11>
Shakespeare Bridge
The Shakespeare Bridge in the Franklin Hills section of Los Angeles, California, was built in 1926. It is made of concrete and decorated in a Gothic style. It
was named after famous playwright William Shakespeare and later designated a Los Angeles Historic-Cultural Monument #126 in 1974.
</item 11>

<item 12>
Gloria (Vivaldi)
Antonio Vivaldi wrote at least three settings of the hymn Gloria in excelsis Deo, whose words date probably from the 4th Century and which is an integral part
of the Ordinary of the Mass. Two survive: RV 588 and RV 589. A third, RV 590, is mentioned only in the Kreuzherren catalogue and presumed lost. The RV 589
Gloria is a familiar and popular piece among sacred works by Vivaldi. It was probably written at about the same time as the RV 588, possibly in 1715.
</item 12>

<item 13>
Rialto Bridge
The Rialto Bridge (Italian: Ponte di Rialto; Venetian: Ponte de Rialto) is the oldest of the four bridges spanning the Grand Canal in Venice, Italy. Connecting
the sestieri (districts) of San Marco and San Polo, it has been rebuilt several times since its first construction as a pontoon bridge in the 12th century, and
is now a significant tourist attraction in the city.
</item 13>

<item 14>
I-35W Mississippi River bridge
The I-35W Mississippi River bridge (officially known as Bridge 9340) was an eight-lane, steel truss arch bridge that carried Interstate 35W across the Saint
Anthony Falls of the Mississippi River in Minneapolis, Minnesota, United States. The bridge opened in 1967 and was Minnesota's third busiest, carrying 140,000
vehicles daily. It had a catastrophic failure during the evening rush hour on August 1, 2007, killing 13 people and injuring 145. The NTSB cited a design flaw
as the likely cause of the collapse, noting that a too-thin gusset plate ripped along a line of rivets, and additional weight on the bridge at the time
contributed to the catastrophic failure.
</item 14>

<item 15>
Delaware Memorial Bridge
The Delaware Memorial Bridge is a twin suspension bridge crossing the Delaware River. The toll bridges carry Interstate 295 and U.S. Route 40 between Delaware
and New Jersey. The bridge was designed by the firm known today as HNTB with consulting help from engineer Othmar Ammann, whose other designs include the Walt
Whitman Bridge (which is similar in appearance, except for the fact that it is a single span) and Verrazzano-Narrows Bridge. It is also one of only two
crossings of the Delaware River with both U.S. Highway and Interstate Highway designations, the other being the Benjamin Franklin Bridge.
</item 15>

<item 16>
Merchants Bridge
The Merchants Bridge, officially the Merchants Memorial Mississippi Rail Bridge, is a rail bridge crossing the Mississippi River between St. Louis, Missouri,
and Venice, Illinois. The bridge is owned by the Terminal Railroad Association of St. Louis. It opened in May 1889 and crossed the river north of the Eads
Bridge.
</item 16>

<item 17>
Royal Albert Bridge
The Royal Albert Bridge was designed by Isambard Kingdom Brunel. Surveying started in 1848 and construction commenced in 1854. The first main span was
positioned in 1857 and the completed bridge was opened by Prince Albert on 2 May 1859. Brunel died later that year and his name was then placed above the
portals at either end of the bridge as a memorial. Work was carried out during the twentieth century to replace the approach spans and strengthen the main
spans. It has attracted sightseers since its construction and has appeared in many paintings, photographs, guidebooks, postage stamps and on the UK £2 coin.
Anniversary celebrations took place in 1959 and 2009.
</item 17>

<item 18>
Marquette–Joliet Bridge
The Marquette–Joliet Bridge is a bridge crossing the Mississippi River, connecting Marquette, Iowa and Prairie du Chien, Wisconsin. Local residents refer to the
bridge as the Prairie Bridge or the Marquette Bridge; both terms are used equally.
</item 18>

<item 19>
Hochdonn High Bridge
The Hochdonn High Bridge ("Hochbrücke Hochdonn" in German) is a railway bridge in the Marsh Railway crossing the Kiel Canal near Hochdonn, Germany. It is a
riveted steel bridge, "exposed to extreme railway traffic".
</item 19>

<item 20>
Aurora Bridge
The Aurora Bridge (officially called the George Washington Memorial Bridge) is a cantilever and truss bridge that carries State Route 99 (Aurora Avenue North)
over the west end of Seattle's Lake Union and connects Queen Anne and Fremont. The bridge is located just east of the Fremont Cut, which itself is spanned by
the Fremont Bridge.
</item 20>
=== END ITEM id=fdb1958f23507709 ===

=== ITEM id=9b4cee4376ab4eff ===
Gold sentences and facts:
Sentence 0: Patabendi Don Jinadasa Nandasiri Wijeweera (; 14 July 1943 – 13 November 1989) known as Rohana Wijeweera, was a Sri Lankan Marxist politician, revolutionary and the founding leader of the Janatha Vimukthi Peramuna. Wijeweera led the party in two unsuccessful insurrections in Sri Lanka, in 1971 and 1987 to 1989.
  Fact 0.0: Patabendi Don Jinadasa Nandasiri Wijeweera was born on 14 July 1943.
  Fact 0.1: Patabendi Don Jinadasa Nandasiri Wijeweera died on 13 November 1989.
  Fact 0.2: Patabendi Don Jinadasa Nandasiri Wijeweera was known as Rohana Wijeweera.
  Fact 0.3: Rohana Wijeweera was a Sri Lankan Marxist politician.
  Fact 0.4: Rohana Wijeweera was a revolutionary.
  Fact 0.5: Rohana Wijeweera was the founding leader of the Janatha Vimukthi Peramuna.
  Fact 0.6: Rohana Wijeweera led the Janatha Vimukthi Peramuna in two unsuccessful insurrections in Sri Lanka.
  Fact 0.7: The first insurrection led by Rohana Wijeweera took place in 1971.
  Fact 0.8: The second insurrection led by Rohana Wijeweera took place from 1987 to 1989.
Sentence 1: Dimuthu Bandara Abayakoon (born September 6, 1971) is a Sri Lankan politician, belonging to the Janatha Vimukthi Peramuna. In the 2004 election he was elected as a representative of Kandy District in the Parliament of Sri Lanka, standing as a United People's Freedom Alliance candidate. He resides in Kandy.
  Fact 1.0: Dimuthu Bandara Abayakoon was born on September 6, 1971.
  Fact 1.1: Dimuthu Bandara Abayakoon is a Sri Lankan politician.
  Fact 1.2: Dimuthu Bandara Abayakoon belongs to the Janatha Vimukthi Peramuna.
  Fact 1.3: Dimuthu Bandara Abayakoon was elected in the 2004 election as a representative of Kandy District in the Parliament of Sri Lanka.
  Fact 1.4: Dimuthu Bandara Abayakoon stood in the 2004 election as a United People's Freedom Alliance candidate.
  Fact 1.5: Dimuthu Bandara Abayakoon resides in Kandy.

Retrieved items:
<item 1>
Azerbaijan People's Government
The Firqah-i Dimukrat, or Azerbaijani Democratic Party (ADP), publicly announced its formation in Tabriz on September 3, 1945 by a group of veteran communists
headed by Ja'far Pishevari. After the announcement, the communist, Soviet-supported Tudeh party dissolved its Azerbaijan chapter and ordered its members to join
ADP. ADP expanded throughout Iranian Azerbaijan, and initiated a local coup d'état with help from Soviet army, who prevented the Iranian army from intervening.
During the first week of September 1945, the Azerbaijani Democratic Party, led by Ja'far Pishevari, a long-time leader of the revolutionary movement in Gilan,
declared itself to be in control of Iranian Azerbaijan, promised liberal democratic reforms, and disbanded the local branch of Tudeh. Later in September 1945,
at its first congress, the Azerbaijani Democratic Party authorized the formation of a peasant's militia.
</item 1>

<item 2>
Rohana Wijeweera
Patabendi Don Jinadasa Nandasiri Wijeweera (; 14 July 1943 – 13 November 1989) known as Rohana Wijeweera, was a Sri Lankan Marxist politician, revolutionary and
the founding leader of the Janatha Vimukthi Peramuna. Wijeweera led the party in two unsuccessful insurrections in Sri Lanka, in 1971 and 1987 to 1989.
</item 2>

<item 3>
Sri Lanka Matha
There are differing accounts as to the origin of the Sri Lanka Matha. The most widely held view is that Sri Lankan composer Ananda Samarakoon wrote the music
and lyrics to the song inspired / influenced by Bengali poet Rabindranath Tagore. A minority suggest that Tagore wrote the anthem in full. Some have suggested
that Tagore wrote the music whilst Samarakoon wrote the lyrics. Tagore being directly involved in the creation of the song has been denied by some historians
like Indian Lipi Ghosh and Sri Lankan Sandagomi Coperahewa. Samarakoon had been a pupil of Tagore at Visva - Bharati University, Santiniketan. After returning
to Ceylon Samarakoon taught music at Mahinda College, Galle. The song, which was then known as Namo Namo Mata, was first sung by students at Mahinda College.
After it was sung by the choir from Musaeus College, Colombo at a public event it became hugely popular in Ceylon and was widely played on radio.
</item 3>

<item 4>
Dalit Buddhist movement
The Dalit Buddhist movement (also known as Neo-Buddhist movement) is a socio - political movement by Dalits in India started by B.R. Ambedkar. It radically
re-interpreted Buddhism and created a new school of Buddhism called Navayana. The movement has sought to be a socially and politically engaged form of Buddhism.
</item 4>

<item 5>
Dimuthu Bandara Abayakoon
Dimuthu Bandara Abayakoon (born September 6, 1971) is a Sri Lankan politician, belonging to the Janatha Vimukthi Peramuna. In the 2004 election he was elected
as a representative of Kandy District in the Parliament of Sri Lanka, standing as a United People's Freedom Alliance candidate. He resides in Kandy.
</item 5>

<item 6>
Jyoti Basu
Basu was elected to the Bengal Legislative Assembly in 1946, contesting the Railway constituency. He served as the Leader of Opposition for a long time when Dr.
Bidhan Chandra Roy was the Chief Minister of West Bengal. Jyoti Basu led a number of agitations against the State Government and earned enviable popularity as a
politician particularly among the students and youth. Beside organising the movements of the Railway Labourers, he led a movement by the teachers demanding a
hike in salary. When the Communist Party of India split in 1964, Basu became one of the first nine members of the Politburo of the newly formed Communist Party
of India (Marxist). In 1967 and 1969, Basu became Deputy Chief Minister of West Bengal in the United Front governments. In 1967, after the defeat of the
Congress Government, Jyoti Basu was sworn-in as the Deputy Chief Minister under the Chief Ministership of Ajoy Mukherjee. In 1970, he narrowly escaped an
assassination attempt at the Patna railway station.
</item 6>

<item 7>
Party for the Netherlands
Party for the Netherlands () (PVN) is a Dutch right-wing Fortuynist political party founded in August 2006 by Hilbrand Nawijn, a member of the Dutch House of
Representatives.
</item 7>

<item 8>
Political party
During the 19th and 20th century, many national political parties organized themselves into international organizations along similar policy lines. Notable
examples are The Universal Party, International Workingmen's Association (also called the First International), the Socialist International (also called the
Second International), the Communist International (also called the Third International), and the Fourth International, as organizations of working class
parties, or the Liberal International (yellow), Hizb ut-Tahrir, Christian Democratic International and the International Democrat Union (blue). Organized in
Italy in 1945, the International Communist Party, since 1974 headquartered in Florence has sections in six countries.[citation needed] Worldwide green parties
have recently established the Global Greens. The Universal Party, The Socialist International, the Liberal International, and the International Democrat Union
are all based in London. Some administrations (e.g. Hong Kong) outlaw formal linkages between local and foreign political organizations, effectively outlawing
international political parties.
</item 8>

<item 9>
Ar-Namys
Ar-Namys (, meaning "Dignity") is a political party in Kyrgyzstan founded on July 9, 1999 by former Prime Minister Felix Kulov. The party quickly became the
nation's leading opposition party but was barred from the 2000 parliamentary elections. However, since the party was barred its members formed a bloc with the
Democratic Movement of Kyrgyzstan. With Kulov serving time for criminal charges, the party's members worked over the next years to both clear his name and
establish a broad opposition coalition.
</item 9>

<item 10>
Bodindecha
Chao Phraya Bodindecha (, , 1777–1849), personal name Sing Sinhaseni (), was one of the most prominent political and military figures of the early Bangkok
Rattanakosin Kingdom. Bodindecha was both a top military general () and Chief Minister in charge of civilian affairs as the "Akkhra Maha Senabodi" () of the
"Samuha Nayok" ) during the reign of King Rama III. He was known for putting down the Laotian Rebellion (1826–1828} (ปราบกบฎ) of Lord Anouvong of Vientiane
(เจ้าอนุวงศ์ เวียงจันทน์) and for campaigns during the Siamese-Vietnamese Wars of 1831–1834 and 1841–1845.
</item 10>

<item 11>
Abraham Davenport
Abraham Davenport (1715 – November 20, 1789) was an American politician who served in the Connecticut Governor's Council during the American Revolution, and as
a colonel in the Connecticut state militia. He is famous for his response to his colleagues during New England's Dark Day, which many feared was a sign that the
Last Judgment was approaching. His response was: "I am against adjournment. The day of judgment is either approaching, or it is not. If it is not, there is no
cause for an adjournment; if it is, I choose to be found doing my duty. I wish therefore that candles may be brought."
</item 11>

<item 12>
Political party
Political parties, still called factions by some, especially those in the governmental apparatus, are lobbied vigorously by organizations, businesses and
special interest groups such as trade unions. Money and gifts-in-kind to a party, or its leading members, may be offered as incentives. Such donations are the
traditional source of funding for all right-of-centre cadre parties. Starting in the late 19th century these parties were opposed by the newly founded
left-of-centre workers' parties. They started a new party type, the mass membership party, and a new source of political fundraising, membership dues.
</item 12>

<item 13>
Political party
At the same time, the political party reached its modern form, with a membership disciplined through the use of a party whip and the implementation of efficient
structures of control. The Home Rule League Party, campaigning for Home Rule for Ireland in the British Parliament was fundamentally changed by the great Irish
political leader Charles Stewart Parnell in the 1880s. In 1882, he changed his party's name to the Irish Parliamentary Party and created a well-organized grass
roots structure, introducing membership to replace "ad hoc" informal groupings. He created a new selection procedure to ensure the professional selection of
party candidates committed to taking their seats, and in 1884 he imposed a firm 'party pledge' which obliged MPs to vote as a bloc in parliament on all
occasions. The creation of a strict party whip and a formal party structure was unique at the time. His party's efficient structure and control contrasted with
the loose rules and flexible informality found in the main British parties; – they soon came to model themselves on the Parnellite model.
</item 13>

<item 14>
Dilipkumar Gandhi
Dilipkumar Mansukhlal Gandhi (born 9 May 1951) is an Indian politician and a member of the Bharatiya Janata Party (BJP) political party. He is a current member
of the 16th Lok Sabha of India.
</item 14>

<item 15>
Basotho National Party
The Basotho National Party is a political party in Lesotho, founded in the 1959 as the Basutoland National Party by Leabua Jonathan. He was Prime Minister from
1965 until the coup of 1986.
</item 15>

<item 16>
Political party
The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this
grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new
coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform
in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade
Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing
urban middle-class, under the long leadership of William Ewart Gladstone.
</item 16>

<item 17>
Liberal Party of Australia
The contemporary Liberal Party generally advocates economic liberalism (see New Right). Historically, the party has supported a higher degree of economic
protectionism and interventionism than it has in recent decades. However, from its foundation the party has identified itself as anti-socialist. Strong
opposition to socialism and communism in Australia and abroad was one of its founding principles. The party's founder and longest-serving leader Robert Menzies
envisaged that Australia's middle class would form its main constituency.
</item 17>

<item 18>
Liberal Party of Australia
The UAP had been formed as a new conservative alliance in 1931, with Labor defector Joseph Lyons as its leader. The stance of Lyons and other Labor rebels
against the more radical proposals of the Labor movement to deal the Great Depression had attracted the support of prominent Australian conservatives. With
Australia still suffering the effects of the Great Depression, the newly formed party won a landslide victory at the 1931 Election, and the Lyons Government
went on to win three consecutive elections. It largely avoided Keynesian pump-priming and pursued a more conservative fiscal policy of debt reduction and
balanced budgets as a means of stewarding Australia out of the Depression. Lyons' death in 1939 saw Robert Menzies assume the Prime Ministership on the eve of
war. Menzies served as Prime Minister from 1939 to 1941 but resigned as leader of the minority World War II government amidst an unworkable parliamentary
majority. The UAP, led by Billy Hughes, disintegrated after suffering a heavy defeat in the 1943 election.
</item 18>

<item 19>
Sri Lanka Matha
There are differing accounts as to the origin of the Sri Lanka Matha. The most widely held view is that Sri Lankan composer Ananda Samarakoon wrote the music
and lyrics to the song inspired / influenced by Bengali poet Rabindranath Tagore. A minority suggest that Tagore wrote the anthem in full. Some have suggested
that Tagore wrote the music whilst Samarakoon wrote the lyrics. Samarakoon had been a pupil of Tagore at Visva - Bharati University, Santiniketan. After
returning to Ceylon Samarakoon taught music at Mahinda College, Galle. The song, which was then known as Namo Namo Mata, was first sung by students at Mahinda
College. After it was sung by the choir from Musaeus College, Colombo at a public event it became hugely popular in Ceylon and was widely played on radio.
</item 19>

<item 20>
Shiromaniam Madhavan
Shiromaniam Madhavan (1944 - 29 June 1994), son of a founding member of the National Federation Party (NFP), was a Fiji Indian politician who served in the
Labasa Town Council and the House of Representatives. He contested numerous elections for different political parties.
</item 20>
=== END ITEM id=9b4cee4376ab4eff ===

=== ITEM id=d249986034a5d4bc ===
Gold sentences and facts:
Sentence 0: The dynasty regrouped and defeated the Portuguese in 1613 and Siam in 1614. It restored a smaller, more manageable kingdom, encompassing Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim. The Restored Toungoo kings created a legal and political framework whose basic features would continue well into the 19th century. The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley, and greatly reduced the hereditary rights of Shan chiefs. Its trade and secular administrative reforms built a prosperous economy for more than 80 years. From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar and a nagging rebellion in Lan Na. In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom. Hanthawaddy forces sacked Ava in 1752, ending the 266-year-old Toungoo Dynasty.
  Fact 0.0: The dynasty regrouped and defeated the Portuguese in 1613.
  Fact 0.1: The dynasty defeated Siam in 1614.
  Fact 0.2: The dynasty restored a smaller, more manageable kingdom.
  Fact 0.3: The restored kingdom encompassed Lower Myanmar, Upper Myanmar, Shan states, Lan Na and upper Tenasserim.
  Fact 0.4: The Restored Toungoo kings created a legal and political framework.
  Fact 0.5: The basic features of that legal and political framework would continue well into the 19th century.
  Fact 0.6: The crown completely replaced the hereditary chieftainships with appointed governorships in the entire Irrawaddy valley.
  Fact 0.7: The crown greatly reduced the hereditary rights of Shan chiefs.
  Fact 0.8: The Restored Toungoo kingdom's trade and secular administrative reforms built a prosperous economy for more than 80 years.
  Fact 0.9: From the 1720s onward, the kingdom was beset with repeated Meithei raids into Upper Myanmar.
  Fact 0.10: From the 1720s onward, the kingdom faced a nagging rebellion in Lan Na.
  Fact 0.11: In 1740, the Mon of Lower Myanmar founded the Restored Hanthawaddy Kingdom.
  Fact 0.12: Hanthawaddy forces sacked Ava in 1752.
  Fact 0.13: The sack of Ava in 1752 ended the 266-year-old Toungoo Dynasty.
Sentence 1: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming an attitude of economic independence in regard to the Portuguese.
  Fact 1.0: The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly.
  Fact 1.1: The Portuguese discovered the Cape of Good Hope in 1488.
  Fact 1.2: The Portuguese discovery of the Cape of Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century.
  Fact 1.3: The Somali Muslim Ajuran Empire was allied with the Ottomans.
  Fact 1.4: The Ajuran Empire defied the Portuguese economic monopoly in the Indian Ocean.
  Fact 1.5: The Ajuran Empire employed a new coinage which followed the Ottoman pattern.
  Fact 1.6: The Ajuran coinage proclaimed an attitude of economic independence in regard to the Portuguese.
Sentence 2: Myanmar (also known as Burma) is the northwestern-most country of mainland Southeast Asia, bordering China, India, Bangladesh, Thailand and Laos. It lies along the Indian and Eurasian Plates, to the southeast of the Himalayas. To its west is the Bay of Bengal and to its south is the Andaman Sea. It is strategically located near major Indian Ocean shipping lanes.
  Fact 2.0: Myanmar is also known as Burma.
  Fact 2.1: Myanmar is the northwestern-most country of mainland Southeast Asia.
  Fact 2.2: Myanmar borders China, India, Bangladesh, Thailand and Laos.
  Fact 2.3: Myanmar lies along the Indian and Eurasian Plates.
  Fact 2.4: Myanmar lies to the southeast of the Himalayas.
  Fact 2.5: Myanmar has the Bay of Bengal to its west.
  Fact 2.6: Myanmar has the Andaman Sea to its south.
  Fact 2.7: Myanmar is strategically located near major Indian Ocean shipping lanes.
Sentence 3: Tham Non is a cave to the north of Vang Vieng, Laos. It is located in close proximity to the Nam Song River.
  Fact 3.0: Tham Non is a cave to the north of Vang Vieng, Laos.
  Fact 3.1: Tham Non is located in close proximity to the Nam Song River.

Retrieved items:
<item 1>
Somalis
The birth of Islam on the opposite side of Somalia's Red Sea coast meant that Somali merchants, sailors and expatriates living in the Arabian Peninsula
gradually came under the influence of the new religion through their converted Arab Muslim trading partners. With the migration of fleeing Muslim families from
the Islamic world to Somalia in the early centuries of Islam and the peaceful conversion of the Somali population by Somali Muslim scholars in the following
centuries, the ancient city-states eventually transformed into Islamic Mogadishu, Berbera, Zeila, Barawa and Merca, which were part of the Berberi civilization.
The city of Mogadishu came to be known as the City of Islam, and controlled the East African gold trade for several centuries.
</item 1>

<item 2>
Battle of Ponta Delgada
The naval Battle of Ponta Delgada, "Battle of São Miguel" or specifically the "Battle of Vila Franca do Campo" took place on 26 July 1582, off the coast of the
island of São Miguel in the Portuguese archipelago of the Azores, during the War of the Portuguese Succession. A combined corsair expedition, mainly French (an
Anglo-French fleet with Portuguese forces included), sailed against a Spanish naval force made up of Portuguese and Castilian ships, to preserve control of the
Azores under pretender António, Prior of Crato and to defend the islands from incorporation into the Iberian Union—the largest French force sent overseas before
the age of Louis XIV.
</item 2>

<item 3>
Portugal
After defeating the Visigoths in only a few months, the Umayyad Caliphate started expanding rapidly in the peninsula. Beginning in 711, the land that is now
Portugal became part of the vast Umayyad Caliphate's empire of Damascus, which stretched from the Indus river in the Indian sub-continent (now Pakistan) up to
the South of France, until its collapse in 750. That year the west of the empire gained its independence under Abd-ar-Rahman I with the establishment of the
Emirate of Córdoba. After almost two centuries, the Emirate became the Caliphate of Córdoba in 929, until its dissolution a century later in 1031 into no less
than 23 small kingdoms, called Taifa kingdoms.
</item 3>

<item 4>
Yaruba dynasty
The Yaruba dynasty () (also spelled Ya'Aruba or Ya'arubi) were rulers of Oman between 1624 and 1742, holding the title of Imam. They expelled the Portuguese
from coastal strongholds in Muscat and united the country. They improved agriculture, expanded trade and built up Oman into a major maritime power. Their forces
expelled the Portuguese from East Africa north of Mozambique and established long-lasting settlements on Zanzibar, Mombasa and other parts of the coast. The
dynasty lost power during a succession struggle that started in 1712 and fell after a prolonged period of civil war.
</item 4>

<item 5>
Somalis
Somali people in the Horn of Africa are divided among different countries (Somalia, Djibouti, Ethiopia, and northeastern Kenya) that were artificially and some
might say arbitrarily partitioned by the former imperial powers. Pan-Somalism is an ideology that advocates the unification of all ethnic Somalis once part of
Somali empires such as the Ajuran Empire, the Adal Sultanate, the Gobroon Dynasty and the Dervish State under one flag and one nation. The Siad Barre regime
actively promoted Pan-Somalism, which eventually led to the Ogaden War between Somalia on one side, and Ethiopia, Cuba and the Soviet Union on the other.
</item 5>

<item 6>
Ottoman Empire
The discovery of new maritime trade routes by Western European states allowed them to avoid the Ottoman trade monopoly. The Portuguese discovery of the Cape of
Good Hope in 1488 initiated a series of Ottoman-Portuguese naval wars in the Indian Ocean throughout the 16th century. The Somali Muslim Ajuran Empire, allied
with the Ottomans, defied the Portuguese economic monopoly in the Indian Ocean by employing a new coinage which followed the Ottoman pattern, thus proclaiming
an attitude of economic independence in regard to the Portuguese.
</item 6>

<item 7>
Spice trade
The first country to attempt to circumnavigate Africa was Portugal, which had, since the early 15th century, begun to explore northern Africa under Henry the
Navigator. Emboldened by these early successes and eyeing a lucrative monopoly on a possible sea route to the Indies the Portuguese first crossed the Cape of
Good Hope in 1488 on an expedition led by Bartolomeu Dias. Just nine years later in 1497 on the orders of Manuel I of Portugal, four vessels under the command
of navigator Vasco da Gama rounded the Cape of Good Hope, continuing to the eastern coast of Africa to Malindi to sail across the Indian Ocean to Calicut, on
the Malabar Coast. in south India -- the capital of the local Zamorin rulers. The wealth of the Indies was now open for the Europeans to explore; the Portuguese
Empire was the earliest European seaborne empire to grow from the spice trade.
</item 7>

<item 8>
Pedro Álvares Cabral
His fleet of 13 ships sailed far into the western Atlantic Ocean, perhaps intentionally, where he made landfall on what he initially assumed to be a large
island. As the new land was within the Portuguese sphere according to the Treaty of Tordesillas, Cabral claimed it for the Portuguese Crown. He explored the
coast, realizing that the large land mass was probably a continent, and dispatched a ship to notify King Manuel I of the new territory. The continent was South
America, and the land he had claimed for Portugal later came to be known as Brazil. The fleet reprovisioned and then turned eastward to resume the journey to
India.
</item 8>

<item 9>
Mali
In the late 14th century, the Songhai gradually gained independence from the Mali Empire and expanded, ultimately subsuming the entire eastern portion of the
Mali Empire. The Songhai Empire's eventual collapse was largely the result of a Moroccan invasion in 1591, under the command of Judar Pasha. The fall of the
Songhai Empire marked the end of the region's role as a trading crossroads. Following the establishment of sea routes by the European powers, the trans-Saharan
trade routes lost significance.
</item 9>

<item 10>
Portugal
The land within the borders of current Portugal has been continuously settled and fought over since prehistoric times. The Celts and the Romans were followed by
the Visigothic and the Suebi Germanic peoples, who were themselves later invaded by the Moors. These Muslim peoples were eventually expelled during the
Christian Reconquista of the peninsula. By 1139, Portugal had established itself as a kingdom independent from León. In the 15th and 16th centuries, as the
result of pioneering the Age of Discovery, Portugal expanded Western influence and established the first global empire, becoming one of the world's major
economic, political and military powers.
</item 10>
=== END ITEM id=d249986034a5d4bc ===
