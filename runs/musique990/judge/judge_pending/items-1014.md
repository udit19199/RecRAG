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

=== ITEM id=7267bce680f3b56a ===
Gold sentences and facts:
Sentence 0: Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth (d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the kings of England.
  Fact 0.0: Chivalry and the ethos of courtly love developed in royal and noble courts.
  Fact 0.1: This culture was expressed in the vernacular languages rather than Latin.
  Fact 0.2: This culture comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels.
  Fact 0.3: Often the stories were written down in the chansons de geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand.
  Fact 0.4: Secular and religious histories were also produced.
  Fact 0.5: Geoffrey of Monmouth (d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur.
  Fact 0.6: Otto von Freising (d. 1158) wrote Gesta Friderici Imperatoris, detailing the deeds of Emperor Frederick Barbarossa.
  Fact 0.7: William of Malmesbury (d. c. 1143) wrote Gesta Regum on the kings of England.
  Fact 0.8: Gesta Friderici Imperatoris and Gesta Regum were more clearly history than the other works.
Sentence 1: Like the rock on which Edinburgh Castle is built, it was formed by an extinct volcano system of Carboniferous age (lava samples have been dated at 341 to 335 million years old), which was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years), exposing rocky crags to the west and leaving a tail of material swept to the east. This is how the Salisbury Crags formed and became basalt cliffs between Arthur's Seat and the city centre. From some angles, Arthur's Seat resembles a lion couchant. Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.
  Fact 1.0: Arthur's Seat was formed by an extinct volcano system of Carboniferous age, like the rock on which Edinburgh Castle is built.
  Fact 1.1: Lava samples from the volcano system have been dated at 341 to 335 million years old.
  Fact 1.2: The volcano system was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years).
  Fact 1.3: The glacier exposed rocky crags to the west and left a tail of material swept to the east.
  Fact 1.4: The Salisbury Crags formed this way and became basalt cliffs between Arthur's Seat and the city centre.
  Fact 1.5: From some angles, Arthur's Seat resembles a lion couchant.
  Fact 1.6: Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.

Retrieved items:
<item 1>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 1>

<item 2>
Eldol
Eldol () is a legendary king of Britain in Geoffrey of Monmouth's c. 1136 work "Historia Regum Britanniae" ("The History of the Kings of Britain").
</item 2>

<item 3>
Santorini
Post-Minoan eruptive activity is concentrated on the Kameni islands, in the centre of the lagoon. They have been formed since the Minoan eruption, and the first
of them broke the surface of the sea in 197 BC Nine subaerial eruptions are recorded in the historical record since that time, with the most recent ending in
1950.
</item 3>

<item 4>
Queen Victoria
Her reign of 63 years and seven months was longer than that of any of her predecessors and is known as the Victorian era. It was a period of industrial,
cultural, political, scientific, and military change within the United Kingdom, and was marked by a great expansion of the British Empire. She was the last
British monarch of the House of Hanover. Her son and successor, Edward VII, initiated the House of Saxe-Coburg and Gotha, the line of his father.
</item 4>

<item 5>
Cherin
Cherin was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Porrex II and he was
succeeded by his three sons in turn, Fulgenius, Edadus, and Andragius.
</item 5>

<item 6>
Julius Caesar's invasions of Britain
In the course of his Gallic Wars, Julius Caesar invaded Britain twice: in 55 and 54 BC. The first invasion, in late summer, was unsuccessful, gaining the Romans
little else besides a beachhead on the coast of Kent. The second invasion achieved more: the Romans installed a king, Mandubracius, who was friendly to Rome,
and they forced the submission of Mandubracius's rival, Cassivellaunus. No territory was conquered and held for Rome; instead, all Roman - occupied territory
was restored to the allied Trinovantes, along with the promised tribute of the other tribes in what is now eastern England.
</item 6>

<item 7>
1980 eruption of Mount St. Helens
1980 eruption of Mt. St. Helens Photograph of the eruption column, May 18, 1980. Volcano Mount St. Helens Date May 18, 1980; 38 years ago (1980 - 05 - 18) Time
8: 32 am PDT Type Plinian, Peléan Location Skamania County, Washington, U.S. 46 ° 12 ′ 1 ''N 122 ° 11 ′ 12'' W ﻿ / ﻿ 46.20028 ° N 122.18667 ° W ﻿ / 46.20028; -
122.18667 VEI 5 Impact Approximately 57 deaths, about $1.1 billion in property damage; caused a partial collapse of the volcano's flank, deposited ash in 11
U.S. states and five Canadian provinces Map of eruption deposits
</item 7>

<item 8>
Queen Victoria
Victoria visited mainland Europe regularly for holidays. In 1889, during a stay in Biarritz, she became the first reigning monarch from Britain to set foot in
Spain when she crossed the border for a brief visit. By April 1900, the Boer War was so unpopular in mainland Europe that her annual trip to France seemed
inadvisable. Instead, the Queen went to Ireland for the first time since 1861, in part to acknowledge the contribution of Irish regiments to the South African
war. In July, her second son Alfred ("Affie") died; "Oh, God! My poor darling Affie gone too", she wrote in her journal. "It is a horrible year, nothing but
sadness & horrors of one kind & another."
</item 8>

<item 9>
Volcano
Scientists usually consider a volcano to be erupting or likely to erupt if it is currently erupting, or showing signs of unrest such as unusual earthquake
activity or significant new gas emissions. Most scientists consider a volcano active if it has erupted in the last 10,000 years (Holocene times) -- the
Smithsonian Global Volcanism Program uses this definition of active. Most volcanoes are situated on the Pacific Ring of Fire. An estimated 500 million people
live near active volcanoes.
</item 9>

<item 10>
Historic eruptions of Mount Fuji
Sixteen eruptions of New Fuji have been recorded since 781. Many of the eruptions occurred in the Heian era, with twelve eruptions between 800 and 1083.
Sometimes inactive periods between eruptions lasted for hundreds of years, as in the period between 1083 and 1511, when no eruptions were recorded for over 400
years. At present, there have been no eruptions since the Hoei eruption in 1707 -- 1708, around 300 years ago.
</item 10>

<item 11>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first Governor - General during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Emperor of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 11>

<item 12>
Olympus Mons
Olympus Mons (; Latin for Mount Olympus) is a very large shield volcano on the planet Mars. The volcano has a height of nearly 22 km (13.6 mi or 72,000 ft) as
measured by the Mars Orbiter Laser Altimeter (MOLA). Olympus Mons is about two and a half times Mount Everest's height above sea level. It is the largest
volcano, the tallest planetary mountain, and the second tallest mountain currently discovered in the Solar System, comparable to Rheasilvia on Vesta. In terms
of surface area, Olympus Mons is the second-largest volcano in the solar system, second only to Earth's Tamu Massif. Olympus Mons is the youngest of the large
volcanoes on Mars, having formed during Mars's Hesperian Period. It had been known to astronomers since the late 19th century as the albedo feature Nix Olympica
(Latin for "Olympic Snow"). Its mountainous nature was suspected well before space probes confirmed its identity as a mountain.
</item 12>

<item 13>
Great Britain
After the Anglo - Saxon period, Britain was used as a historical term only. Geoffrey of Monmouth in his pseudohistorical Historia Regum Britanniae (c. 1136)
refers to the island as Britannia major (``Greater Britain ''), to distinguish it from Britannia minor (`` Lesser Britain''), the continental region which
approximates to modern Brittany, which had been settled in the fifth and sixth centuries by migrants from Britain. The term Great Britain was first used
officially in 1474, in the instrument drawing up the proposal for a marriage between Cecily the daughter of Edward IV of England, and James the son of James III
of Scotland, which described it as ``this Nobill Isle, callit Gret Britanee ''. It was used again in 1604, when King James VI and I styled himself`` King of
Great Brittaine, France and Ireland''.
</item 13>

<item 14>
King James Version
In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals
were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
</item 14>

<item 15>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 15>

<item 16>
El Valle (volcano)
El Valle is a stratovolcano in central Panama and is the easternmost volcano along the Central American Volcanic Arc which has been formed by the subduction of
the Nazca Plate below Central America. Some time prior to 200,000 years ago, the volcano underwent a huge eruption event that caused the top of the volcano to
collapse into the empty magma chamber below forming a large caldera. Several lava domes have developed inside the caldera since the collapse—forming Cerro
Pajita, Cerro Gaital and Cerro Caracoral peaks. Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama. But
radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
</item 16>

<item 17>
David A. Johnston
David Alexander Johnston (December 18, 1949 – May 18, 1980) was an American United States Geological Survey (USGS) volcanologist who was killed by the 1980
eruption of Mount St. Helens in Washington. A principal scientist on the USGS monitoring team, Johnston was killed in the eruption while manning an observation
post away on the morning of May 18, 1980. He was the first to report the eruption, transmitting "Vancouver! Vancouver! This is it!" before he was swept away by
a lateral blast. Despite a thorough search, Johnston's body was never found, but state highway workers discovered remnants of his USGS trailer in 1993.
</item 17>

<item 18>
Porrex II
Porrex II was a legendary king of the Britons as recounted in Geoffrey of Monmouth's "Historia Regum Britanniae". His father was King Millus and he was
succeeded by his son, Cherin.
</item 18>

<item 19>
Glorious Revolution
The Revolution permanently ended any chance of Catholicism becoming re-established in England. For British Catholics its effects were disastrous both socially
and politically: Catholics were denied the right to vote and sit in the Westminster Parliament for over a century; they were also denied commissions in the
army, and the monarch was forbidden to be Catholic or to marry a Catholic, this latter prohibition remaining in force until 2015. The Revolution led to limited
tolerance for Nonconformist Protestants, although it would be some time before they had full political rights. It has been argued, mainly by Whig historians,
that James's overthrow began modern English parliamentary democracy: the Bill of Rights 1689 has become one of the most important documents in the political
history of Britain and never since has the monarch held absolute power.
</item 19>

<item 20>
Crimthann mac Fidaig
Crimthann Mór, son of Fidach , also written Crimthand Mór, was a semi-mythological king of Munster and High King of Ireland of the 4th century. He gained
territory in Britain and Gaul, but died poisoned by his sister Mongfind. It is possible that he was also recognised as king of Scotland or Alba. As his Gaelic
name means fox, Crimthand Mór mac Fidaig becomes Great Fox, son of Woodsman (Fidach) in English. This Crimthann is to be distinguished from two previous High
Kings of Ireland of the same name, two Kings of Leinster, and another King of Munster, among others. Importantly, he is included in the Baile Chuinn
Chétchathaig (summary), and is thus the last High King of Ireland from Munster until Brian Bóruma, over six hundred years later.
</item 20>

<item 21>
Catellus
Catellus () was a legendary king of the Britons, as recounted in Geoffrey of Monmouth's work "Historia Regum Britanniae". According to Geoffrey, he was the son
of King Gerennus and was succeeded by his son, Millus. In some versions of the "Brut y Brenhinedd", a series of Welsh versions of Geoffrey's "Historia",
Catellus is succeeded by his son Coel, who is then succeeded by his own son Porrex II.
</item 21>

<item 22>
King Arthur
The historical basis for the King Arthur legend has long been debated by scholars. One school of thought, citing entries in the Historia Brittonum (History of
the Britons) and Annales Cambriae (Welsh Annals), sees Arthur as a genuine historical figure, a Romano - British leader who fought against the invading Anglo -
Saxons some time in the late 5th to early 6th century. The Historia Brittonum, a 9th - century Latin historical compilation attributed in some late manuscripts
to a Welsh cleric called Nennius, contains the first datable mention of King Arthur, listing twelve battles that Arthur fought. These culminate in the Battle of
Badon, where he is said to have single - handedly killed 960 men. Recent studies, however, question the reliability of the Historia Brittonum.
</item 22>

<item 23>
List of British monarchy records
The shortest - reigning monarch was Lady Jane Grey who ruled for 9 days from 6 July until 15 July 1553 (although she was only proclaimed queen by the Lords of
the Council on 10 July). Note: Jane's reign is disputed.
</item 23>

<item 24>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 24>

<item 25>
The Last Sleep of Arthur in Avalon
The Last Sleep of Arthur in Avalon is a painting by Edward Burne-Jones, started in 1881. The massive painting measures 279 cm × 650 cm, and is widely considered
to be Burne-Jones's "magnum opus".
</item 25>

<item 26>
John, King of England
John remained Lord of Ireland throughout his reign. He drew on the country for resources to fight his war with Philip on the continent. Conflict continued in
Ireland between the Anglo-Norman settlers and the indigenous Irish chieftains, with John manipulating both groups to expand his wealth and power in the country.
During Richard's rule, John had successfully increased the size of his lands in Ireland, and he continued this policy as king. In 1210 the king crossed into
Ireland with a large army to crush a rebellion by the Anglo-Norman lords; he reasserted his control of the country and used a new charter to order compliance
with English laws and customs in Ireland. John stopped short of trying to actively enforce this charter on the native Irish kingdoms, but historian David
Carpenter suspects that he might have done so, had the baronial conflict in England not intervened. Simmering tensions remained with the native Irish leaders
even after John left for England.
</item 26>

<item 27>
Mount Hood
The last three eruptions at Mount Hood occurred within the past 1,800 years from vents high on the southwest flank and produced deposits that were distributed
primarily to the south and west along the Sandy and Zigzag rivers. The last eruptive period took place around 220 to 170 years ago, when dacitic lava domes,
pyroclastic flows and mudflows were produced without major explosive eruptions. The prominent Crater Rock just below the summit is hypothesized to be the
remains of one of these now - eroded domes. This period includes the last major eruption of 1781 to 1782 with a slightly more recent episode ending shortly
before the arrival of the explorers Lewis and Clark in 1805. The latest minor eruptive event occurred in August 1907.
</item 27>

<item 28>
Union Jack
The origins of the earlier flag of Great Britain date back to 1606. James VI of Scotland had inherited the English and Irish thrones in 1603 as James I, thereby
uniting the crowns of England, Scotland, and Ireland in a personal union, although the three kingdoms remained separate states. On 12 April 1606, a new flag to
represent this regal union between England and Scotland was specified in a royal decree, according to which the flag of England (a red cross on a white
background, known as St George's Cross), and the flag of Scotland (a white saltire on a blue background, known as the Saltire or St Andrew's Cross), would be
joined together, forming the flag of England and Scotland for maritime purposes. King James also began to refer to a ``Kingdom of Great Britaine '', although
the union remained a personal one.
</item 28>

<item 29>
Middle Ages
Chivalry and the ethos of courtly love developed in royal and noble courts. This culture was expressed in the vernacular languages rather than Latin, and
comprised poems, stories, legends, and popular songs spread by troubadours, or wandering minstrels. Often the stories were written down in the chansons de
geste, or "songs of great deeds", such as The Song of Roland or The Song of Hildebrand. Secular and religious histories were also produced. Geoffrey of Monmouth
(d. c. 1155) composed his Historia Regum Britanniae, a collection of stories and legends about Arthur. Other works were more clearly history, such as Otto von
Freising's (d. 1158) Gesta Friderici Imperatoris detailing the deeds of Emperor Frederick Barbarossa, or William of Malmesbury's (d. c. 1143) Gesta Regum on the
kings of England.
</item 29>

<item 30>
Westminster Abbey
Since 1066, when Harold Godwinson and William the Conqueror were crowned, the coronations of English and British monarchs have been held there. There have been
at least 16 royal weddings at the abbey since 1100. Two were of reigning monarchs (Henry I and Richard II), although, before 1919, there had been none for some
500 years.
</item 30>

<item 31>
Wars of the Three Kingdoms
The Wars of the Three Kingdoms, sometimes known as the British Civil Wars, formed an intertwined series of conflicts that took place in the kingdoms of England,
Ireland, and Scotland between 1639 and 1651. The English Civil War proper has become the best-known of these conflicts; it included the abolition of the
monarchy and the execution of the kingdoms' monarch, Charles I, by the English Parliament in 1649.
</item 31>

<item 32>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 32>

<item 33>
Excalibur
In Arthurian romance, a number of explanations are given for Arthur's possession of Excalibur. In Robert de Boron's Merlin, the first tale to mention the
``sword in the stone ''motif, Arthur obtained the British throne by pulling a sword from an anvil sitting atop a stone that appeared in a churchyard on
Christmas Eve. In this account, the act could not be performed except by`` the true king,'' meaning the divinely appointed king or true heir of Uther Pendragon.
This sword is thought by many to be the famous Excalibur, and its identity is made explicit in the later Prose Merlin, part of the Lancelot - Grail cycle. This
version also appears in the 1938 Arthurian novel The Sword in the Stone by British author T.H. White, and the Disney adaptation. They both quote the line from
Thomas Malory in the 15th century; ``Whoso Pulleth Out This Sword of this Stone and Anvil, is Rightwise King Born of all England ''. The challenge of drawing a
sword from a stone also appears in the Arthurian legends of Galahad, whose achievement of the task indicates that he is destined to find the Holy Grail,
</item 33>

<item 34>
Old English
Old English is a West Germanic language, developing out of Ingvaeonic (also known as North Sea Germanic) dialects from the 5th century. It came to be spoken
over most of the territory of the Anglo-Saxon kingdoms which became the Kingdom of England. This included most of present-day England, as well as part of what
is now southeastern Scotland, which for several centuries belonged to the Anglo-Saxon kingdom of Northumbria. Other parts of the island – Wales and most of
Scotland – continued to use Celtic languages, except in the areas of Scandinavian settlements where Old Norse was spoken. Celtic speech also remained
established in certain parts of England: Medieval Cornish was spoken all over Cornwall and in adjacent parts of Devon, while Cumbric survived perhaps to the
12th century in parts of Cumbria, and Welsh may have been spoken on the English side of the Anglo-Welsh border. Norse was also widely spoken in the parts of
England which fell under Danish law.
</item 34>

<item 35>
Governor-General of India
Viceroy and Governor - General of India Standard of the Governor - General Louis Mountbatten, the last Viceroy of India & the first governor - general during
the dominion period Style His Excellency Residence Viceroy's House Appointer East India Company (to 1858) Monarch of India (from 1858) Formation 20 October 1774
First holder Warren Hastings Final holder Chakravarthi Rajagopalachari Abolished 26 January 1950
</item 35>

<item 36>
George V
George V (George Frederick Ernest Albert; 3 June 1865 -- 20 January 1936) was King of the United Kingdom and the British Dominions, and Emperor of India, from 6
May 1910 until his death in 1936.
</item 36>

<item 37>
Georgian era
The Georgian era is a period in British history from 1714 to , named after the Hanoverian kings George I, George II, George III and George IV. The sub-period
that is the Regency era is defined by the regency of George IV as Prince of Wales during the illness of his father George III. The definition of the Georgian
era is often extended to include the relatively short reign of William IV, which ended with his death in 1837.
</item 37>

<item 38>
Westminster Abbey
Since the coronations in 1066 of both King Harold and William the Conqueror, coronations of English and British monarchs were held in the abbey. In 1216, Henry
III was unable to be crowned in London when he first came to the throne, because the French prince Louis had taken control of the city, and so the king was
crowned in Gloucester Cathedral. This coronation was deemed by the Pope to be improper, and a further coronation was held in the abbey on 17 May 1220. The
Archbishop of Canterbury is the traditional cleric in the coronation ceremony.[citation needed]
</item 38>

<item 39>
Glorious Revolution
The Glorious Revolution, also called the Revolution of 1688, was the overthrow of King James II of England (James VII of Scotland) by a union of English
Parliamentarians with the Dutch stadtholder William III, Prince of Orange. William's successful invasion of England with a Dutch fleet and army led to his
ascension to the throne as William III of England jointly with his wife, Mary II, James's daughter, after the Declaration of Right, leading to the Bill of
Rights 1689.
</item 39>

<item 40>
Roman conquest of Britain
The Roman conquest of Britain was a gradual process, beginning effectively in AD 43 under Emperor Claudius, whose general Aulus Plautius served as first
governor of Roman Britain (Latin: Britannia). Great Britain had already frequently been the target of invasions, planned and actual, by forces of the Roman
Republic and Roman Empire. In common with other regions on the edge of the empire, Britain had enjoyed diplomatic and trading links with the Romans in the
century since Julius Caesar's expeditions in 55 and 54 BC, and Roman economic and cultural influence was a significant part of the British late pre-Roman Iron
Age, especially in the south.
</item 40>

<item 41>
List of British monarchy records
The longest - lived British monarch and ruler is Queen Elizabeth II, the current monarch, who is aged 7004334780000000000 ♠ 91 years, 240 days.
</item 41>

<item 42>
Yellowstone Caldera
The caldera formed during the last of three supereruptions over the past 2.1 million years: the Huckleberry Ridge eruption 2.1 million years ago (which created
the Island Park Caldera and the Huckleberry Ridge Tuff); the Mesa Falls eruption 1.3 million years ago (which created the Henry's Fork Caldera and the Mesa
Falls Tuff); and the Lava Creek eruption approximately 630,000 years ago (which created the Yellowstone Caldera and the Lava Creek Tuff).
</item 42>

<item 43>
Peredurus
Peredurus () is a legendary king of the Britons in Geoffrey of Monmouth's pseudohistorical chronicle "Historia Regum Britanniae". According to Geoffrey, he was
the youngest son of King Morvidus and brother of Gorbonianus, Archgallo, Elidurus, and Ingenius.
</item 43>

<item 44>
Pharaoh Dome
Pharaoh Dome is a lava dome in northwestern British Columbia, Canada, located near Mount Edziza in Mount Edziza Provincial Park. It last erupted during the
Pleistocene epoch.
</item 44>

<item 45>
Victorian era
Victorian era 1837 -- 1901 Queen Victoria by Bassano (1887) Preceded by Regency era Followed by Edwardian era Monarch Victoria Leader (s) Lord Melbourne Sir
Robert Peel Lord John Russell Lord Derby Lord Aberdeen Lord Palmerston Benjamin Disraeli William Ewart Gladstone Lord Salisbury Lord Rosebery
</item 45>

<item 46>
British Empire
The foundations of the British Empire were laid when England and Scotland were separate kingdoms. In 1496 King Henry VII of England, following the successes of
Spain and Portugal in overseas exploration, commissioned John Cabot to lead a voyage to discover a route to Asia via the North Atlantic. Cabot sailed in 1497,
five years after the European discovery of America, and although he successfully made landfall on the coast of Newfoundland (mistakenly believing, like
Christopher Columbus, that he had reached Asia), there was no attempt to found a colony. Cabot led another voyage to the Americas the following year but nothing
was heard of his ships again.
</item 46>

<item 47>
History of Rome
After 650 BC, the Etruscans became dominant in Italy and expanded into north - central Italy. Roman tradition claimed that Rome had been under the control of
seven kings from 753 to 509 BC beginning with the mythical Romulus who was said to have founded the city of Rome along with his brother Remus. The last three
kings were said to be Etruscan (at least partially) -- namely Tarquinius Priscus, Servius Tullius and Tarquinius Superbus. (Priscus is said by the ancient
literary sources to be the son of a Greek refugee and an Etruscan mother.) Their names refer to the Etruscan town of Tarquinia.
</item 47>

<item 48>
Arthur's Seat
Like the rock on which Edinburgh Castle is built, it was formed by an extinct volcano system of Carboniferous age (lava samples have been dated at 341 to 335
million years old), which was eroded by a glacier moving from west to east during the Quaternary (approximately the last two million years), exposing rocky
crags to the west and leaving a tail of material swept to the east. This is how the Salisbury Crags formed and became basalt cliffs between Arthur's Seat and
the city centre. From some angles, Arthur's Seat resembles a lion couchant. Two of the several extinct vents make up the 'Lion's Head' and the 'Lion's Haunch'.
</item 48>

<item 49>
List of monarchs in Britain by length of reign
Queen Elizabeth II became the longest - reigning British monarch on 9 September 2015 when she surpassed the reign of her great - great - grandmother Victoria.
On 6 February 2017 she became the first British monarch to celebrate a sapphire jubilee, commemorating 65 years on the throne.
</item 49>

<item 50>
Henry Havelock
Major General Sir Henry Havelock KCB (5 April 1795 – 24 November 1857) was a British general who is particularly associated with India and his recapture of
Cawnpore during the Indian Rebellion of 1857 (First War of Independence, Sepoy Mutiny).
</item 50>
=== END ITEM id=7267bce680f3b56a ===

=== ITEM id=08c6bc58f0f572d6 ===
Gold sentences and facts:
Sentence 0: After Hours is a 1985 American black comedy film directed by Martin Scorsese, written by Joseph Minion, and starring Griffin Dunne with an ensemble cast. The film follows Paul Hackett, portrayed by Dunne, as he experiences a series of misadventures while making his way home from New York City's SoHo district during the night.
  Fact 0.0: After Hours is a 1985 American black comedy film.
  Fact 0.1: After Hours was directed by Martin Scorsese.
  Fact 0.2: After Hours was written by Joseph Minion.
  Fact 0.3: After Hours stars Griffin Dunne with an ensemble cast.
  Fact 0.4: The film follows Paul Hackett, portrayed by Griffin Dunne.
  Fact 0.5: Paul Hackett experiences a series of misadventures while making his way home from New York City's SoHo district during the night.
Sentence 1: In 1995, Griffin Dunne was nominated for an Academy Award for Best Live Action Short Film for "Duke of Groove", which he directed and co-wrote. He shared the nomination with producer Thom Colwell. Along with his producing partner, actress/producer Amy Robinson, he has produced several films including "Baby It's You", "After Hours", "Running on Empty" and "Game 6" through their company, Double Play Productions.
  Fact 1.0: In 1995, Griffin Dunne was nominated for an Academy Award for Best Live Action Short Film for 'Duke of Groove'.
  Fact 1.1: Griffin Dunne directed 'Duke of Groove'.
  Fact 1.2: Griffin Dunne co-wrote 'Duke of Groove'.
  Fact 1.3: Griffin Dunne shared the nomination for 'Duke of Groove' with producer Thom Colwell.
  Fact 1.4: Griffin Dunne has a producing partner, actress and producer Amy Robinson.
  Fact 1.5: Griffin Dunne, with Amy Robinson, has produced several films through their company Double Play Productions.
  Fact 1.6: Griffin Dunne and Amy Robinson produced 'Baby It's You' through Double Play Productions.
  Fact 1.7: Griffin Dunne and Amy Robinson produced 'After Hours' through Double Play Productions.
  Fact 1.8: Griffin Dunne and Amy Robinson produced 'Running on Empty' through Double Play Productions.
  Fact 1.9: Griffin Dunne and Amy Robinson produced 'Game 6' through Double Play Productions.

Retrieved items:
<item 1>
Heather Morgan
Heather Morgan is an American actress and comedian. She was a cast member and writer on "The Dana Carvey Show", writing and performing such notable skits as
Jenny and First Ladies as Dogs, the latter being called "one of the two or three funniest things on the show" by writer and producer Robert Smigel. Morgan
wrote, produced and starred in the movie "Bark!" which was nominated for a Grand Jury Prize at the 2002 Sundance Film Festival. She is an alum of The
Groundlings.
</item 1>

<item 2>
Dian Bachar
Dian Bachar (; born October 26, 1970 in Denver, Colorado) is an American actor most notable for his roles in various films by or starring his friends Trey
Parker and Matt Stone, such as "Cannibal! The Musical" (George Noon), "Orgazmo" (Ben Chapleski) and his most famous role as Kenny "Squeak" Scolari in 1998's
"BASEketball", as well as making the occasional appearance on "South Park". He appeared as an alien engineer in "Galaxy Quest". Although the bulk of his scenes
were cut, he can be seen on the DVD's "Special Features".
</item 2>

<item 3>
Big Stan
Big Stan is a 2007 American prison comedy directed and produced by Rob Schneider, who also starred in the film. The film co-stars Jennifer Morrison, Scott
Wilson and David Carradine. The film also features Henry Gibson in his final role. Although released in some markets during the fall of 2008, it was released
straight to DVD in the U.S. on March 24, 2009. It debuted at number 17 on the DVD rental charts of March 23–30, 2009. On the radio show "Loveline", Schneider
stated that this film will be an "anti-man-raping" film — referring to prison rape.
</item 3>

<item 4>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardener, in the Netflix
Original Series Atypical.
</item 4>

<item 5>
The Young Offenders (TV series)
Alex Murphy as Conor MacSweeney Chris Walley as Jock O'Keeffe Hilary Rose as Mairead MacSweeney Dominic MacHale as Sergeant Healy P.J. Gallagher as Principal
Barry Walsh Jennifer Barry as Siobhan Walsh Demi Isaac Oviawe as Linda Walsh Shane Casey as Billy Murphy Chris Kent as Conor's Dad Orla Fitzgerald as Orla Walsh
Cora Fenton as Jock's Mum Michael Sands as Jock's Dad
</item 5>

<item 6>
Griffin Dunne
In 1995, Griffin Dunne was nominated for an Academy Award for Best Live Action Short Film for "Duke of Groove", which he directed and co-wrote. He shared the
nomination with producer Thom Colwell. Along with his producing partner, actress/producer Amy Robinson, he has produced several films including "Baby It's You",
"After Hours", "Running on Empty" and "Game 6" through their company, Double Play Productions.
</item 6>

<item 7>
List of awards and nominations received by Game of Thrones
Actor Character Category Seasons 5 6 7 Peter Dinklage Tyrion Lannister Supporting Actor Won Nominated Nominated Nominated Won Nominated Won Lena Headey Cersei
Lannister Supporting Actress Nominated Nominated Nominated Nominated Diana Rigg Olenna Tyrell Guest Actress Nominated Nominated Nominated Nominated Emilia
Clarke Daenerys Targaryen Supporting Actress Nominated Nominated Nominated Kit Harington Jon Snow Supporting Actor Nominated Maisie Williams Arya Stark
Supporting Actress Nominated Max von Sydow Three - eyed Raven Guest Actor Nominated Nikolaj Coster - Waldau Jaime Lannister Supporting Actor Nominated
</item 7>

<item 8>
Million Dollar Baby
Clint Eastwood as Frankie Dunn, a gruff but well - meaning elderly boxing trainer. Hilary Swank as Mary Margaret ``Maggie ''Fitzgerald, a determined, aspiring
boxer trained up by Frankie Dunn. Morgan Freeman as Eddie`` Scrap - Iron'' Dupris, Dunn's gym assistant; an elderly former boxer, he was blinded in one eye in
his 109th, and last, fight. Jay Baruchel as Dangerous Dillard Fighting Flippo Bam - Bam Barch or ``Danger '', a simple - minded would - be boxer. Mike Colter
as`` Big'' Willie Little, a boxer whom Dunn has trained for years. Lucia Rijker as Billie ``The Blue Bear ''Osterman, a vicious, ex-prostitute boxer. Brían F.
O'Byrne as Father Horvak, the priest of the church which Dunn attends, who can not stand Dunn. Anthony Mackie as Shawrelle Berry, an overzealous boxer and
frequent tenant of Dunn's gym. Margo Martindale as Earline Fitzgerald, Maggie's selfish mother.
</item 8>

<item 9>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 9>

<item 10>
Christopher Masterson
Christopher Kennedy Masterson (born January 22, 1980) is an American actor and disc jockey known best for his role as Francis on Malcolm in the Middle. He is
the younger brother of That '70s Show cast member Danny Masterson, older brother of The Walking Dead cast member Alanna Masterson, and older brother of Last Man
Standing cast member Jordan Masterson.
</item 10>

<item 11>
Albert Brooks
Albert Lawrence Brooks (born Albert Lawrence Einstein; July 22, 1947) is an American actor, filmmaker, author, and comedian. He received an Academy Award
nomination for Best Supporting Actor for 1987's Broadcast News and was widely praised for his performance in the 2011 film Drive. His voice acting credits
include Marlin in Finding Nemo (2003) and Finding Dory (2016), and recurring guest voices for The Simpsons, including Russ Cargill in The Simpsons Movie (2007).
He has directed, written, and starred in several comedy films, such as Modern Romance (1981), Lost in America (1985), and Defending Your Life (1991). He is also
the author of 2030: The Real Story of What Happens to America (2011).
</item 11>

<item 12>
Robert Adamson (actor)
Robert Gillespie Adamson IV (born July 11, 1985) is an American actor. He has portrayed the roles of Phil Sanders on the television series Hollywood Heights and
Charles Antoni on Lincoln Heights. He currently stars as Noah Newman on The Young and the Restless.
</item 12>

<item 13>
Seed of Chucky
Brad Dourif as the voice of Chucky Jennifer Tilly as herself / the voice of Tiffany Billy Boyd as the voice of Glen Beans El - Balawi as Human Glen Kristina
Hewitt as Human Glenda Redman as himself Hannah Spearritt as Joan John Waters as Pete Peters Jason Flemyng as himself / Santa Steve Lawton as Stan Tony Gardner
as himself Rebecca Santos as Fulvia Keith - Lee Castle as Bill ``Psychs ''Sykes Paul Grossman as Little Boy Simon James Morgan as Richard Stephanie Chambers as
Claudia's mom Betty Simons - Denville as Claudia
</item 13>

<item 14>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 14>

<item 15>
Jacqueline MacInnes Wood
Jacqueline MacInnes Wood (born 17 April 1987) is a Canadian actress, disc jockey, singer and television host. She is best known for portraying Olivia Castle in
Final Destination 5 and Steffy Forrester in The Bold and the Beautiful, the latter earning her two Daytime Emmy Award nominations in 2012 and 2013.
</item 15>

<item 16>
List of black Primetime Emmy Award winners and nominees
1997 CCH Pounder ER Nominated Della Reese Touched by an Angel Nominated Gloria Reuben ER Nominated 1998 Della Reese Touched by an Angel Nominated Gloria Reuben
ER Nominated 2005 CCH Pounder The Shield Nominated 2006 Chandra Wilson Grey's Anatomy Nominated 2007 Nominated 2008 Nominated 2009 Nominated 2015 Uzo Aduba
Orange Is the New Black Won Fifth black actress to win in this category. With this win, she becomes first actress to win for same role in both Comedy and Drama
categories. 2017 Nominated Thandie Newton Westworld Nominated Samira Wiley The Handmaid's Tale Nominated
</item 16>

<item 17>
Zach McGowan
Zachary Brendan McGowan (born May 5, 1980) is an American film and television actor and voice - over artist. He is known for his roles in television series
Shameless as Jody, Agents of S.H.I.E.L.D. as Anton Ivanov / The Superior, Black Sails as Charles Vane, and The 100 as Roan. Other highlights include parts in
the films Terminator Salvation, The Hunt for Eagle One, and the sequel The Hunt for Eagle One: Crash Point. He guest - starred in the television series Numbers,
CSI: Miami, and Cold Case, with voice - over work for the Scream Awards, Animal Planet and the video games Tom Clancy's Ghost Recon: Future Soldier, Resident
Evil: Operation Raccoon City, and Iron Man.
</item 17>

<item 18>
Linda Cardellini
Linda Edna Cardellini (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and Geeks, Samantha Taggart on ER, Velma
Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series Mad Men, Meg Rayburn on the Netflix
original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for voicing roles in animated projects
such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity Falls, and Megan in Sanjay and
Craig.
</item 18>

<item 19>
List of Family Guy cast members
The recurring guest voices include Adam Carolla as Death, Patrick Stewart as Susie Swanson, Scott Grimes as Kevin Swanson and Sanaa Lathan as Donna Tubbs Brown.
Previous recurring guests included Phyllis Diller in three episodes as Peter's Mother, Thelma, and Charles Durning as Peter's father, Francis. Both characters
have since died, but Durning returned once to play Francis as a ghost. Early in the show's run, Fred Willard and Jane Lynch had a recurring role as a family of
nudists. James Woods as James Woods.
</item 19>

<item 20>
Linda Cardellini
Linda Edna Cardellini / kɑːrdɛlɪni / kar - DEL - i - NEE (born June 25, 1975) is an American actress. She is known for her roles as Lindsay Weir on Freaks and
Geeks, Samantha Taggart on ER, Velma Dinkley in the live - action Scooby - Doo feature films, Sylvia Rosen, a neighbor of Don Draper's on the AMC drama series
Mad Men, Meg Rayburn on the Netflix original series Bloodline, Cassie in Brokeback Mountain, and Laura Barton in Avengers: Age of Ultron. She is also known for
voicing roles in animated projects such as CJ in Regular Show, Marcy ``Hot Dog Water ''Fleach in Scooby - Doo! Mystery Incorporated, Wendy Corduroy in Gravity
Falls, and Megan in Sanjay and Craig.
</item 20>

<item 21>
Daniel Stern (actor)
Daniel Jacob Stern (born August 28, 1957) is an American film and television actor, director and screenwriter. He is known for his roles as Marv Merchants in
Home Alone, Home Alone 2: Lost in New York, and the voice of Adult Kevin Arnold on the television series The Wonder Years. He also starred in the horror comedy
film Otis.
</item 21>

<item 22>
Streets of Fire
E.G. Daily who played Baby Doll says it was ``a very frustrating thing for me ''to not sing in the film`` Because Diane Lane was singing, and I remember
thinking, ``Ah!'' It was so frustrating for me. It was painful. Because I wanted to be on that stage singing with those guys... But back then I always played
those quirky characters. I did n't get those fancy leads. I got those best friend of the leads, quirky, funny characters. Hookers with a heart of gold. Weirdos.
''
</item 22>

<item 23>
List of actors nominated for two Academy Awards in the same year
Won Best Supporting Actress The Firm Nominated Emma Thompson Best Actress The Remains of the Day Nominated Best Supporting Actress In the Name of the Father
Nominated 2002 (75th) Julianne Moore Best Actress Far from Heaven Nominated Best Supporting Actress The Hours Nominated (77th) Jamie Foxx Best Actor Ray Academy
Award! Won Best Supporting Actor Collateral Nominated 2007 (80th) Cate Blanchett Best Actress Elizabeth: The Golden Age Nominated Best Supporting Actress I'm
Not There Nominated
</item 23>

<item 24>
After Hours (film)
After Hours is a 1985 American black comedy film directed by Martin Scorsese, written by Joseph Minion, and starring Griffin Dunne with an ensemble cast. The
film follows Paul Hackett, portrayed by Dunne, as he experiences a series of misadventures while making his way home from New York City's SoHo district during
the night.
</item 24>

<item 25>
Deepwater Horizon (film)
On August 19, 2014, casting began, with actor Mark Wahlberg added in the lead role of the film. Wahlberg plays Mike Williams, a real - life electronics
technician on the Deepwater Horizon oil rig. On March 18, 2015, Gina Rodriguez was set to play a woman named Andrea Fleytas, who was on the bridge on board the
Deepwater Horizon at the time of the blowout, and frantically tried to contact the Coast Guard. On April 10, 2015, Deadline reported that Dylan O'Brien was in
talks to play Caleb Holloway. Kurt Russell joined the film on the same day O'Brien was in talks. Soon after, John Malkovich was confirmed cast, as a BP
representative who fatally underestimates the dangers of working on the rig. Kate Hudson was announced as a cast member in May, 2015, and playing the wife of
Wahlberg's character; her role will be her first on - screen pairing with Russell, her stepfather, although they shared no dialogue in the film.
</item 25>

<item 26>
Niagara (The Office)
``Niagara ''The Office episode Episode no. Season 6 Episode 4 / 5 Directed by Paul Feig Written by Greg Daniels Mindy Kaling Production code 604 / 605 Original
air date October 8, 2009 Running time 44 minutes Guest appearance (s) Linda Purl as Helene Beesly Anna Camp as Penny Beesly Kelen Coleman as Isabel Poreba Tug
Coker as Pete Halpert Michelle Gunn as the hotel receptionist Rick Overton as William Beesly Robert Pine as Gerald Halpert Blake Robbins as Tom Halpert Bobby
Ray Shafer as Bob Vance Perry Smith as Betsy Halpert Peggy Stewart as Sylvia Episode chronology ← Previous`` The Promotion'' Next → ``Mafia ''The Office (U.S.
season 6) List of The Office (U.S. TV series) episodes
</item 26>

<item 27>
Pamela Adlon
Pamela Fionna Adlon (née Segall; born July 9, 1966) is an American actress, voice actress, screenwriter, producer, and director. Adlon voiced Bobby Hill on King
of the Hill, for which she won an Emmy Award, and the title character from the Pajama Sam video games. She is also known for playing Dolores in Grease 2 and
Ashley Spinelli on the animated series Recess, and for her appearances on Californication and Louie, on which she is also a consulting producer. Adlon currently
stars in and writes the FX comedy television series Better Things, which has won a Peabody Award, which she co-created with Louis C.K.
</item 27>

<item 28>
Neil Patrick Harris
Neil Patrick Harris (born June 15, 1973) is an American actor, comedian, magician, and singer, known primarily for his comedy roles on television and his
dramatic and musical stage roles. On television, he is known for playing the title character on Doogie Howser, M.D. (1989 -- 1993), Barney Stinson on How I Met
Your Mother (2005 -- 2014, for which he was nominated for four Emmy Awards), and Count Olaf on A Series of Unfortunate Events (2017 onward).
</item 28>

<item 29>
Primetime Emmy Award for Outstanding Supporting Actor in a Drama Series
Primetime Emmy Award for Outstanding Supporting Actor in a Drama Series Awarded for Outstanding Supporting Actor in a Drama Series Country United States
Presented by Academy of Television Arts & Sciences First awarded 1954 Currently held by John Lithgow, The Crown (2017) Website emmys.com
</item 29>

<item 30>
Legally Blonde: The Musical – The Search for Elle Woods
The winner of the show, Bailey Hanks, in addition to being cast in the role, was given the opportunity to record her own single of the musical's first - act
closer, ``So Much Better ''. The show concluded on July 21, 2008. Autumn Hurlbert was the runner up. She served as Hanks' understudy and performed in the
ensemble of the show (replacing Becky Gulsvig who left to join the tour). Bundy's last performance in the musical was on July 20, 2008. Hanks began performances
on July 23, 2008 and remained with the show until it closed on October 19, 2008.
</item 30>

<item 31>
Amy Farrington
Amy Farrington (born September 20, 1966) is an American actress and model that is best known for her role as Stacey Devers on "The Michael Richards Show". She
was born in Boston, Massachusetts but raised in Garland, a suburb of Dallas, Texas. After attending a musical theatre conservatory program, she worked in local
and regional theatres before moving to Chicago. In Chicago, she performed at several theaters including The Bailwick Repertory, The Court Theatre and the
Steppenwolf Theatre. Twenty plays later, she moved to Los Angeles. Her first job was as a series regular in a pilot for NBC, followed by the series, "The
Michael Richards Show" (2000), for the same network. She then went on to star in pilots for several networks and guest-starred and recurred on numerous sitcoms
including "Will & Grace" (1998), "Just Shoot Me!" (1997), "Malcolm in the Middle" (2000), "Two and a Half Men" (2003), "The King of Queens" (1998) and "The New
Adventures of Old Christine" (2006). Young Sheldon (2018).
</item 31>

<item 32>
Pollock (film)
Marcia Gay Harden won the Academy Award for Best Supporting Actress for portraying Lee Krasner, Pollock's wife. Ed Harris received an Academy Award nomination
for Best Actor for his portrayal of Pollock. The film was a long-term personal project for Harris based on his previous reading of Pollock's biography.Ed
Harris’s father had noticed that he resembled Pollock.
</item 32>

<item 33>
Patrick Bergin
Patrick Connolly Bergin (born 4 February 1951) is an Irish actor perhaps best known for his leading role opposite Julia Roberts in Sleeping with the Enemy
(1991) and for playing the villainous Aidan Maguire in the BBC soap EastEnders (2017 -- present).
</item 33>

<item 34>
List of actors nominated for two Academy Awards in the same year
Year (Ceremony) Actor / Actress Category Film title used in nomination Result 1938 (11th) Fay Bainter Best Actress White Banners Nominated Best Supporting
Actress Jezebel Academy Award! Won 1942 (15th) Teresa Wright Best Actress The Pride of the Yankees Nominated Best Supporting Actress Mrs. Miniver Academy Award!
Won 1944 (17th) Barry Fitzgerald Best Actor Going My Way Nominated Best Supporting Actor Academy Award! Won 1982 (55th) Jessica Lange Best Actress Frances
Nominated Best Supporting Actress Tootsie Academy Award! Won 1988 (61st) Sigourney Weaver Best Actress Gorillas in the Mist Nominated Best Supporting Actress
Working Girl Nominated 1992 (65th) Al Pacino Best Actor Scent of a Woman Academy Award! Won Best Supporting Actor Glengarry Glen Ross Nominated 1993 (66th)
Holly Hunter Best Actress The Piano Academy Award!
</item 34>

<item 35>
Miracle on 34th Street
Jack Albertson as Post Office Mail Sorter Harry Antrim as R.H. Macy Lela Bliss as Mrs. Shellhammer Jeff Corey as Reporter Mary Field as Dutch Girl's Adopted
Mother William Forrest as Dr. Rogers at Bellevue Alvin Greenman as Alfred Theresa Harris as Cleo, the Walkers' maid / housekeeper Percy Helton as Drunken Santa
Claus Herbert Heyes as Mr. Gimbel Robert Karnes as 2nd Bellevue Intern Snub Pollard as Mail - Bearing Court Officer Thelma Ritter as Peter's Mother James Seay
as Dr. Pierce, physician at the Brooks Memorial Home for the Aged
</item 35>

<item 36>
List of black Primetime Emmy Award winners and nominees
Primetime Emmy Award for Outstanding Supporting Actress in a Drama Series Year Name Show Status Milestone 1970 Gail Fisher Mannix Won First black actress to be
nominated in this category. First black actress to win in this category. 1971 Nominated 1972 Nominated 1973 Nominated Madge Sinclair Trapper John, M.D.
Nominated 1984 Nominated Alfre Woodard Hill Street Blues Won Second black actress to win in this category. 1985 Madge Sinclair Trapper John, M.D. Nominated 1991
Gabriel's Fire Won Third black actress to win in this category. 1992 Mary Alice I'll Fly Away Nominated 1993 Won Fourth black actress to win in this category.
</item 36>

<item 37>
Albert Brooks
Brooks also acted in other writers' and directors' films during the 1980s and 1990s. He had a cameo in the opening scene of "", playing a driver whose passenger
(Dan Aykroyd) has a shocking secret. In James L. Brooks's hit "Broadcast News" (1987), Albert Brooks was nominated for an Academy Award for Best Supporting
Actor for playing an insecure, supremely ethical network TV reporter, who offers the rhetorical question, "Wouldn't this be a great world if insecurity and
desperation made us more attractive?" He also won positive notices for his role in 1998's "Out of Sight", playing an untrustworthy banker and ex-convict.
</item 37>

<item 38>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 38>

<item 39>
Where the Heart Is (2000 film)
After... 17 - year - old and seven months pregnant Novalee Nation (Natalie Portman) is abandoned by boyfriend Willy Jack Pickens (Dylan Bruno) at the local
Walmart in Sequoyah when she uses the restroom and buys new shoes, she meets Thelma ``Sister ''Husband (Stockard Channing) who presents her with a buckeye tree,
and Moses Whitecotton (Keith David), a local photographer who advises her to give her baby a strong name. A sickly and homeless Novalee is forced to live in the
Walmart, undetected. Novalee is also acquainted with surly librarian Forney Hull (James Frain) who looks after his alcoholic sister Mary Elizabeth (Margaret
Hoard). During a thunderstorm Novalee, alone at Walmart, goes into labor. Forney, who is now in awe of Novalee, smashes through the Walmart window to help
deliver her child whom she names Americus. Novalee instantly becomes a media darling, and in hospital is befriended by Nurse Lexie Coop (Ashley Judd).
</item 39>

<item 40>
On Broadway (film)
On Broadway is an independent film, shot in Boston in May 2006, starring Joey McIntyre, Jill Flint, Eliza Dushku, Mike O'Malley, Robert Wahlberg, Amy Poehler
and Will Arnett.
</item 40>

<item 41>
Saturday Night Live (season 5)
To keep the show going, Lorne Michaels upgraded many of the show's writers to featured cast member status: Peter Aykroyd (Dan's brother), Jim Downey, Brian
Doyle-Murray (Bill's brother), Don Novello, Tom Schiller and Alan Zweibel. Band leader Paul Shaffer also joined the cast, becoming the first person from the
"SNL" band to become a cast member. Harry Shearer joined the show as a featured cast member and was promoted to repertory status during the season.
</item 41>

<item 42>
Exit 57
Exit 57 is a 30-minute sketch comedy series that aired on the American television channel Comedy Central from 1995 to 1996; its cast was composed of comedians
Amy Sedaris, Paul Dinello, Stephen Colbert, Jodi Lennon, and Mitch Rouse, all of whom had previously studied improv at The Second City in Chicago. In 1999
Sedaris, Dinello, Colbert and Rouse would also create the Comedy Central show "Strangers with Candy".
</item 42>

<item 43>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 43>

<item 44>
James Remar
William James Remar (born December 31, 1953), is an American actor and voice actor. He played Richard, the on - off tycoon boyfriend of Kim Cattrall's character
in Sex and the City, Ajax in The Warriors (1979), homicidal maniac Albert Ganz in the thriller 48 Hrs. (1982), gangster Dutch Schultz in The Cotton Club (1984),
Lord Raiden in Mortal Kombat: Annihilation (1997), Giuseppe Salvatore in The CW TV series The Vampire Diaries, Jack Duff in Miracle on 34th Street (1994), and
Harry Morgan in the Showtime TV series Dexter. Since 2009, he has done voiceover work in ads for Lexus luxury cars. James Remar also studied acting at The
Neighborhood Playhouse School of the Theatre in New York City.
</item 44>

<item 45>
The Sound of Music
The entire children's cast was nominated for Best Featured Actress category as a single nominee, even though two of the children were boys.
</item 45>

<item 46>
Jacob Berger
After studying at the Tisch School of the Arts at New York University and a first short film titled "A Name for Her Desire", Jacob Berger filmed his first
full-length motion picture, "Angels", in Barcelona, with Steve Weber, Belinda Becker, Féodor Atkine and Angela Molina. The film was presented for official
competition at the Berlin International Film Festival in 1990.
</item 46>

<item 47>
Million Dollar Baby
Margo Martindale as Earline Fitzgerald, Maggie's selfish mother. Riki Lindhome as Mardell Fitzgerald, Maggie's welfare - cheating sister. Michael Peña as Omar,
a boxer and Shawrelle's best friend. Benito Martinez as Billie's manager Grant L. Roberts as Billie's cut man, (trainer) trained Hilary Swank off screen for her
Academy Award - winning role Bruce MacVittie as Mickey Mack, a rival of Dunn. David Powledge as Counterman at Diner Joe D'Angerio as Cut Man Aaron Stretch as
Himself Don Familton as Ring Announcer
</item 47>

<item 48>
Jenna Boyd
Jenna Boyd was born in Bedford, Texas and moved with her parents and younger brother Cayden (also an actor) to Los Angeles to pursue her acting career. After a
few small roles on television and film, Boyd's big break came when she was cast in The Missing, alongside Cate Blanchett and Evan Rachel Wood. Boyd's
performance was praised in critical reviews of this film, although the film itself was not particularly well received. Previously she had been in Dickie
Roberts: Former Child Star playing the daughter of a family hired by the title character (David Spade) to help him recapture his childhood. In 2005 Boyd played
the Leukemia - suffering Bailey Graffman in The Sisterhood of the Traveling Pants. Her recent roles include the Lifetime miniseries The Gathering in which she
played the daughter of a doctor (Peter Gallagher) searching for his wife and in the Ghost Whisperer episode ``Children of Ghosts ''she played a troubled
teenager living in a foster home. In 2017, she played Paige Hardaway, the`` practice girlfriend'' of the autistic main character, Sam Gardner, in the Netflix
Original Series Atypical.
</item 48>

<item 49>
Big Brother 19 (American season)
Following Mark's eviction, the HouseGuests were splattered in the Everyone's A Wiener Head of Household competition. In this competition, HouseGuests must brace
themselves with handholds and footholds inside their hot dog bun. The last HouseGuest standing will be the new Head of Household. Jason was the winner. For
being the first two people to drop in the Head of Household competition, Kevin and Matt became Have - Nots for the week. On Day 66, the Tree of Temptation
turned red. However, nobody accepted the temptation. On Day 66, Jason nominated Matt and Raven, with Matt as the target. On Day 67, Jason, Matt, Raven, Josh,
Paul, and Kevin went on the lookout in the Hide and Go Veto Power of Veto competition. In this competition, HouseGuests had three minutes to individually hide
their locked veto card in the House. Then, one at a time, HouseGuests entered the House and had one minute to attempt to find a veto card.
</item 49>

<item 50>
Every Secret Thing (film)
Every Secret Thing is a 2014 American crime film directed by Amy J. Berg and written by Nicole Holofcener, based on a 2004 novel of the same name written by
Laura Lippman. The film stars Diane Lane, Elizabeth Banks, Dakota Fanning, Danielle Macdonald, and Nate Parker, and is notable for being Academy Award-winning
actress Frances McDormand's debut as producer. The film was released theatrically on May 15, 2015 and on home video on August 4, 2015.
</item 50>
=== END ITEM id=08c6bc58f0f572d6 ===
