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

=== ITEM id=ea151d1834e84047 ===
Gold sentences and facts:
Sentence 0: Armando "Chato" Robles (born January 9, 1978 in Guadalajara, Jalisco, Mexico) is a Mexican boxer in the Welterweight division and is the current Mexican National Light Welterweight Champion.
  Fact 0.0: Armando 'Chato' Robles was born on January 9, 1978 in Guadalajara, Jalisco, Mexico.
  Fact 0.1: Armando 'Chato' Robles is a Mexican boxer in the Welterweight division.
  Fact 0.2: Armando 'Chato' Robles is the current Mexican National Light Welterweight Champion.
Sentence 1: John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site. However, alternative locations have also been proposed.
  Fact 1.0: John Cabot (Italian: Giovanni Caboto) was born around 1450 and died around 1500.
  Fact 1.1: John Cabot was a Venetian navigator and explorer.
  Fact 1.2: John Cabot's 1497 discovery of the coast of North America was made under the commission of Henry VII of England.
  Fact 1.3: John Cabot's 1497 discovery was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century.
  Fact 1.4: The Canadian and British governments both marked the 500th anniversary of Cabot's expedition.
  Fact 1.5: The Canadian and British governments both elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site.
  Fact 1.6: Alternative locations for Cabot's first landing site have also been proposed.
Sentence 2: Paula Santiago (born 1969 in Guadalajara) is a Mexican mixed media artist whose works have been displayed at the Monterrey Museum of Modern Art and several galleries in Europe and North America. Most of her work stands out by being made with her own blood and hair.
  Fact 2.0: Paula Santiago was born in 1969 in Guadalajara.
  Fact 2.1: Paula Santiago is a Mexican mixed media artist.
  Fact 2.2: Paula Santiago's works have been displayed at the Monterrey Museum of Modern Art.
  Fact 2.3: Paula Santiago's works have been displayed at several galleries in Europe and North America.
  Fact 2.4: Most of Paula Santiago's work stands out by being made with her own blood and hair.
Sentence 3: Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
  Fact 3.0: Sebastian Cabot is also called Gaboto or Cabot.
  Fact 3.1: Sebastian Cabot lived from 1474 to December 1557.
  Fact 3.2: Sebastian Cabot was an Italian explorer.
  Fact 3.3: Sebastian Cabot was likely born in the Venetian Republic.
  Fact 3.4: Sebastian Cabot was the son of Italian explorer John Cabot (Giovanni Caboto).
  Fact 3.5: Sebastian Cabot's mother was Mattea, the Venetian wife of John Cabot.

Retrieved items:
<item 1>
Mission San Carlos Borromeo de Carmelo
Mission San Carlos Borromeo de Carmelo The façade of the capilla (chapel) at Mission San Carlos Borromeo de Carmelo. Location in the Monterey Peninsula Location
3080 Rio Rd. Carmel - by - the - Sea, California, 93923 Coordinates 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861
Coordinates: 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861 Name as founded La Misión San Carlos Borromeo del Río
Carmelo English translation The Mission of Saint Charles Borromeo of the Carmel River Patron Saint Charles Borromeo Nickname (s) ``Father of the Alta California
Missions ''Founding date June 3,
</item 1>

<item 2>
British Empire
England's first permanent settlement in the Americas was founded in 1607 in Jamestown, led by Captain John Smith and managed by the Virginia Company. Bermuda
was settled and claimed by England as a result of the 1609 shipwreck there of the Virginia Company's flagship, and in 1615 was turned over to the newly formed
Somers Isles Company. The Virginia Company's charter was revoked in 1624 and direct control of Virginia was assumed by the crown, thereby founding the Colony of
Virginia. The London and Bristol Company was created in 1610 with the aim of creating a permanent settlement on Newfoundland, but was largely unsuccessful. In
1620, Plymouth was founded as a haven for puritan religious separatists, later known as the Pilgrims. Fleeing from religious persecution would become the motive
of many English would-be colonists to risk the arduous trans-Atlantic voyage: Maryland was founded as a haven for Roman Catholics (1634), Rhode Island (1636) as
a colony tolerant of all religions and Connecticut (1639) for Congregationalists. The Province of Carolina was founded in 1663.
</item 2>

<item 3>
Pedrito el Drito
One of the most enduring characters in the history of Italian comics, Pedrito el Drito was created by Terenghi in 1952, making his first appearances as a naive
cowboy in the appendix to comic books "Forza John!" and "Rocky Rider". Promoted sheriff, in 1953 his stories started being regularly published on the comic
magazines "Il Monello" and "Intrepido". In the 1990s the comic series was published in "Corriere dei Piccoli" and "Lupo Alberto". In spite of its western
setting, the series was built as a humorous family saga based on the typical characters of an aggressive wife and a henpecked husband.
</item 3>

<item 4>
Aragorn
Aragorn II, son of Arathorn is a fictional character from J. R. R. Tolkien's legendarium. He is one of the main protagonists of "The Lord of the Rings". Aragorn
was a Ranger of the North, first introduced with the name Strider at Bree, as the Hobbits continued to call him throughout "The Lord of the Rings". He was
eventually revealed to be the heir of Isildur and rightful claimant to the thrones of Arnor and Gondor. He was also a confidant of Gandalf and an integral part
of the quest to destroy the One Ring and defeat the Dark Lord Sauron.
</item 4>

<item 5>
Spice trade
The first country to attempt to circumnavigate Africa was Portugal, which had, since the early 15th century, begun to explore northern Africa under Henry the
Navigator. Emboldened by these early successes and eyeing a lucrative monopoly on a possible sea route to the Indies the Portuguese first crossed the Cape of
Good Hope in 1488 on an expedition led by Bartolomeu Dias. Just nine years later in 1497 on the orders of Manuel I of Portugal, four vessels under the command
of navigator Vasco da Gama rounded the Cape of Good Hope, continuing to the eastern coast of Africa to Malindi to sail across the Indian Ocean to Calicut, on
the Malabar Coast. in south India -- the capital of the local Zamorin rulers. The wealth of the Indies was now open for the Europeans to explore; the Portuguese
Empire was the earliest European seaborne empire to grow from the spice trade.
</item 5>

<item 6>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 6>

<item 7>
Caesar Augustus Rodney
Caesar Augustus Rodney (January 4, 1772 – June 10, 1824) was an American lawyer and politician from Wilmington, in New Castle County, Delaware. He was a member
of the Democratic-Republican Party, who served in the Delaware General Assembly, as well as a U.S. Representative from Delaware, U.S. Senator from Delaware,
U.S. Attorney General, and U.S. Minister to Argentina.
</item 7>

<item 8>
Afonso, Duke of Porto
Infante D. Afonso of Braganza, Duke of Porto (; 31 July 1865 in Palace of Ajuda, Lisbon – 21 February 1920 in Naples, Italy) was a Portuguese Infante of the
House of Braganza, the son of King Dom Luis I of Portugal and his wife, Dona Maria Pia of Savoy. From 1908 to the abolition of the Portuguese Monarchy in 1910
he was the Prince Royal of Portugal as heir presumptive to his nephew, King Dom Manuel II.
</item 8>

<item 9>
Francesco
Francesco, the Italian (and original) version of the personal name "Francis", is the most common given name among males in Italy, and is the given name of:
</item 9>

<item 10>
Santa Maria in Porto Altarpiece
The Santa Maria in Porto Altarpiece is a painting by the Italian Renaissance painter Ercole de' Roberti, executed in 1479-1481 and housed in the Pinacoteca di
Brera, Milan, northern Italy.
</item 10>

<item 11>
Francisco Bojado
Francisco Bojado (born May 11, 1983 in Guadalajara, Jalisco, Mexico) is a Mexican professional boxer in the Light Welterweight division and represented Mexico
at the 2000 Olympic Games. He's a former IBA Continental, WBC Youth World, and WBC Continental Americas Light Welterweight Champion. Francisco is also the
brother of amateur boxer, Angel Bojado.
</item 11>

<item 12>
Crown of Aragon
Crown of Aragon Corona d'Aragón (Aragonese) Corona d'Aragó (Catalan) Corona Aragonum (Latin) Corona de Aragón (Spanish) Aragoiko koroa (Basque) Composite
monarchy, confederation of kingdoms, or individual polities ruled by one king 1162 -- 1716 Standard Coat of arms Territories subject to the Crown of Aragon in
1441 Capital see Capital below Languages Official languages: Aragonese, Catalan, Latin Minority languages: Occitan, Sardinian, Corsican, Neapolitan, Sicilian,
Castilian, Basque, Greek, Maltese, Andalusian Arabic, Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism,
</item 12>

<item 13>
Thomas Roe
In 1614, Roe was elected Member of Parliament for Tamworth. From 1615 to 1618, he was ambassador to the court at Agra, India, of the Great Mughal Ruler,
Jahangir. The principal object of the mission was to obtain protection for the East India Company `s factory at Surat. At the Mughal court, Roe allegedly became
a favorite of Jahangir and may have been his drinking partner. This greatly enhanced Roe's status with the Mughals. His journal was a valuable source of
information for the reign of Jahangir.
</item 13>

<item 14>
Pier Angelo Manzolli
Pier Angelo Manzolli was a name used for the author of the book "Zodiacus vitae", who is believed to be the Neapolitan poet Marcello Stellato, in Latin
Marcellus Palingenius Stellatus (born ca. 1500 - died in Cesena before 1551).
</item 14>

<item 15>
Sebastian Cabot (explorer)
Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of
Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
</item 15>

<item 16>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 16>

<item 17>
Prospero Gallinari
Prospero Gallinari (1 January 1951 – 14 January 2013), also known as "Gallo" (i.e. "rooster"), was an Italian terrorist, a member of the Red Brigades (BR) in
the 1970s and 1980s.
</item 17>

<item 18>
Roberto Andorno
Roberto Andorno is Associate Professor at the Faculty of Law, University of Zurich (Switzerland). He is also Research Fellow at the University's Institute of
Biomedical Ethics and Medical History. Originally from Argentina, he holds doctoral degrees in law from the Universities of Buenos Aires (1991) and Paris XII
(1994), both on topics related to the ethical and legal aspects of assisted reproductive technologies. Between 1999 and 2005 he conducted various research
projects relating to global bioethics, human dignity, and human rights at the Laval University (Quebec, Canada), and at the Universities of Göttingen and
Tübingen, in Germany.
</item 18>

<item 19>
Arto Monaco
Arto Monaco was born November 15, 1913 in Elizabethtown, New York. He died November 21, 2003 in Upper Jay, New York. He was an artist, theme park designer, toy
designer, and cartoonist. Arto is buried in Mountain View Cemetery located in Upper Jay. His mother was Ida Martin. He is the son of Louis B. Monaco, an Italian
immigrant; Italian restaurant owner and entrepreneur. In 1941, he married Glad Burrell of Au Sable Forks, New York.
</item 19>

<item 20>
British Empire
The Province of Carolina was founded in 1663. With the surrender of Fort Amsterdam in 1664, England gained control of the Dutch colony of New Netherland,
renaming it New York. This was formalised in negotiations following the Second Anglo-Dutch War, in exchange for Suriname. In 1681, the colony of Pennsylvania
was founded by William Penn. The American colonies were less financially successful than those of the Caribbean, but had large areas of good agricultural land
and attracted far larger numbers of English emigrants who preferred their temperate climates.
</item 20>

<item 21>
Mission San Juan Capistrano (Texas)
Mission San Juan Capistrano (originally christened in 1716 as "La Misión San José de los Nazonis" and located in East Texas) was founded in 1731 by Spanish
Catholics of the Franciscan Order, on the eastern banks of the San Antonio River in present-day San Antonio, Texas. The new settlement (part of a chain of
Spanish missions) was named for a 15th-century theologian and warrior priest who resided in the Abruzzo region of Italy. The mission San Juan was named after
Saint John of Capestrano.
</item 21>

<item 22>
Andries Stockenström
Sir Andries Stockenström, 1st Baronet, (6 July 1792 in Cape Town – 16 March 1864 in London) was lieutenant governor of British Kaffraria from 13 September 1836
to 9 August 1838.
</item 22>

<item 23>
Andries de Graeff
Free Imperial Knight Andries de Graeff (19 February 1611 – 30 November 1678) was a very powerful member of the Amsterdam branch of the De Graeff - family during
the Dutch Golden Age. He became a mayor of Amsterdam and a powerful Amsterdam regent after the death of his older brother Cornelis de Graeff. Like him and their
father Jacob Dircksz de Graeff he opposed the house of Orange. In the mid-17th century he controlled the finances and politics.
</item 23>

<item 24>
Pedro Ferrero
Pedro Ferrero (born 21 March 1939) is a sailor from Argentina. Ferrero represented his country at the 1972 Summer Olympics in Kiel. Ferrero took 22nd place in
the Soling with Ricardo Boneo as helmsman and Héctor Campos as fellow crew member. Ferrero second appearance was during the 1976 Summer Olympics in Kingston.
Ferrero took 20th place in the Soling as helmsman with Andrés Robinson and Jorge Rão as fellow crew members. In the 1984 Summer Olympics in Long Beach,
California, Ferrero took 13th place in the Soling as helmsman with Alberto Llorens and Carlos Sanguinetti as fellow crew members. Ferrero his final Olympic
appearance came at the 1988 Summer Olympics in Pusan, Ferrero took 9th place in the Soling with Santiago Lange as helmsman and Raúl Lena as fellow crew member.
</item 24>

<item 25>
Cornelis de Houtman
Cornelis de Houtman (2 April 1565 – 1 September 1599), brother of Frederick de Houtman, was a Dutch explorer who discovered a new sea route from Europe to
Indonesia and who thus begun the Dutch spice trade. At the time, the Portuguese Empire held a monopoly on the spice trade, and the voyage was a symbolic victory
for the Dutch, even though the voyage itself was a disaster. Houtman was also a spy, having worked against the Portuguese by bringing back to the Netherlands
privileged nautical information obtained during his stay in Portugal.
</item 25>

<item 26>
Pennell Coast
Pennell Coast is that portion of the coast of Antarctica between Cape Williams and Cape Adare. To the west of Cape Williams lies Oates Coast, and to the east
and south of Cape Adare lies Borchgrevink Coast. Named by New Zealand Antarctic Place-Names Committee (NZ-APC) in 1961 after Lieutenant Harry Pennell, Royal
Navy, commander of the Terra Nova, the expedition ship of the British Antarctic Expedition, 1910-13. Pennell engaged in oceanographic work in the Ross Sea
during this period. In February 1911 he sailed along this coast in exploration and an endeavor to land the Northern Party led by Lieutenant Victor Campbell.
</item 26>

<item 27>
Portugal
Portugal spearheaded European exploration of the world and the Age of Discovery. Prince Henry the Navigator, son of King João I, became the main sponsor and
patron of this endeavour. During this period, Portugal explored the Atlantic Ocean, discovering several Atlantic archipelagos like the Azores, Madeira, and Cape
Verde, explored the African coast, colonized selected areas of Africa, discovered an eastern route to India via the Cape of Good Hope, discovered Brazil,
explored the Indian Ocean, established trading routes throughout most of southern Asia, and sent the first direct European maritime trade and diplomatic
missions to China and Japan.
</item 27>

<item 28>
Giovanni Battista Lampugnani
Giovanni Battista Lampugnani (c. 1708 – 2 June 1786) was an Italian composer, born in Milan. He studied in Naples where he made his debut as a composer of opera
in 1732. In 1743 he went to London to take over the Opera from Baldassare Galuppi at the King's Theatre, but he soon returned to Milan. Lampugnani later became
the "maestro al cembalo" (meaning "master of the harpsichord") in 1779 at the Teatro alla Scala.
</item 28>

<item 29>
Pedro Álvares Cabral
His fleet of 13 ships sailed far into the western Atlantic Ocean, perhaps intentionally, where he made landfall on what he initially assumed to be a large
island. As the new land was within the Portuguese sphere according to the Treaty of Tordesillas, Cabral claimed it for the Portuguese Crown. He explored the
coast, realizing that the large land mass was probably a continent, and dispatched a ship to notify King Manuel I of the new territory. The continent was South
America, and the land he had claimed for Portugal later came to be known as Brazil. The fleet reprovisioned and then turned eastward to resume the journey to
India.
</item 29>

<item 30>
Alejandro Llorente y Lannas
Alejandro Llorente y Lannas (Cádiz, Spain, 1814 – Madrid, Spain, 30 December 1901) was a Spanish politician, writer, journalist and historian who served as
Minister of State in 1864, in a cabinet headed by Ramón María Narváez, 1st Duke of Valencia. He was a Knight of the Golden Fleece and Knight Grand Cross of the
Order of Charles III.
</item 30>

<item 31>
Virginia Dare
Virginia Dare (born August 18, 1587, date of death unknown) was the first English child born in a New World English overseas possession, and was named after the
territory of Virginia, her birthplace. Her parents were Ananias Dare and Eleanor White (also spelled Ellinor or Elyonor).
</item 31>

<item 32>
Tabula Rogeriana
The Nuzhat al-mushtāq fi'khtirāq al-āfāq (, lit. "the book of pleasant journeys into faraway lands"), most often known as the Tabula Rogeriana (lit. "The Book
of Roger" in Latin), is a description of the world and world map created by the Arab geographer Muhammad al-Idrisi in 1154. Al-Idrisi worked on the commentaries
and illustrations of the map for fifteen years at the court of the Norman King Roger II of Sicily, who commissioned the work around 1138.
</item 32>

<item 33>
Normans
Norman cultural and military influence spread from these new European centres to the Crusader states of the Near East, where their prince Bohemond I founded the
Principality of Antioch in the Levant, to Scotland and Wales in Great Britain, to Ireland, and to the coasts of north Africa and the Canary Islands.
</item 33>

<item 34>
Maria Landi
Maria Landi (15?? – 19 January 1599), was a consort of Monaco by marriage to Ercole Grimaldi, Lord of Monaco.
</item 34>

<item 35>
José Enrique Varela
José Enrique Varela Iglesias, 1st Marquis of San Fernando de Varela (April 17, 1891 – March 24, 1951) was a Spanish military officer noted for his role as a
Nationalist commander in the Spanish Civil War.
</item 35>

<item 36>
Anthony of Padua
Saint Anthony of Padua (Portuguese: Santo António de Lisboa), born Fernando Martins de Bulhões (15 August 1195 -- 13 June 1231), also known as Anthony of
Lisbon, was a Portuguese Catholic priest and friar of the Franciscan Order. He was born and raised by a wealthy family in Lisbon, Portugal, and died in Padua,
Italy. Noted by his contemporaries for his powerful preaching, expert knowledge of scripture, and undying love and devotion to the poor and the sick, he was one
of the most quickly canonized saints in church history. He was proclaimed a Doctor of the Church on 16 January 1946. He is also the patron saint of lost things.
</item 36>

<item 37>
Francisco de Orellana
Francisco de Orellana (; 1511 – November 1546) was a Spanish explorer and conquistador. He completed the first known navigation of the entire length of the
Amazon River, which initially was named "Rio de Orellana." He also founded the city of Guayaquil in what is now Ecuador.
</item 37>

<item 38>
Roberto Clemente
Roberto Clemente Clemente in the U.S. Marine Corps Reserve, 1958 Right fielder Born: (1934 - 08 - 18) August 18, 1934 Barrio San Antón, Carolina, Puerto Rico
Died: December 31, 1972 (1972 - 12 - 31) (aged 38) San Juan, Puerto Rico Batted: Right Threw: Right MLB debut April 17, 1955, for the Pittsburgh Pirates Last
MLB appearance October 3, 1972, for the Pittsburgh Pirates MLB statistics Batting average.
</item 38>

<item 39>
Armando Robles
Armando "Chato" Robles (born January 9, 1978 in Guadalajara, Jalisco, Mexico) is a Mexican boxer in the Welterweight division and is the current Mexican
National Light Welterweight Champion.
</item 39>

<item 40>
Petrus Ramus
Petrus Ramus (; Anglicized to Peter Ramus ; 1515 – 26 August 1572) was an influential French humanist, logician, and educational reformer. A Protestant convert,
he was one of the most prominent victims of the St. Bartholomew's Day massacre.
</item 40>

<item 41>
New York City
At the end of the Second Anglo-Dutch War, the English gained New Amsterdam (New York) in North America in exchange for Dutch control of Run, an Indonesian
island. Several intertribal wars among the Native Americans and some epidemics brought on by contact with the Europeans caused sizable population losses for the
Lenape between the years 1660 and 1670. By 1700, the Lenape population had diminished to 200.
</item 41>

<item 42>
Roberto Irineu Marinho
Roberto Irineu Marinho was born in Rio de Janeiro, RJ, the eldest son of three of the late Roberto Marinho.
</item 42>

<item 43>
Armando Zeferino Soares
Armando Zeferino Soares, (1920 in São Nicolau, Cape Verde - April 3, 2007) was a Capeverdean composer, author of the famous song "Sodade".
</item 43>

<item 44>
San Diego
In May 1769, Gaspar de Portolà established the Fort Presidio of San Diego on a hill near the San Diego River. It was the first settlement by Europeans in what
is now the state of California. In July of the same year, Mission San Diego de Alcalá was founded by Franciscan friars under Junípero Serra. By 1797, the
mission boasted the largest native population in Alta California, with over 1,400 neophytes living in and around the mission proper. Mission San Diego was the
southern anchor in California of the historic mission trail El Camino Real. Both the Presidio and the Mission are National Historic Landmarks.
</item 44>

<item 45>
David Melgueiro
David Melgueiro (Porto, ? – Porto, 1673?) is supposed to have been a Portuguese navigator and explorer. He allegedly sailed across the Northeast Passage in 1660
by travelling from Japan to Portugal through the Arctic Ocean at a time when Portuguese vessels were banned from Japan.
</item 45>

<item 46>
Lockroy
Born in Turin as the son of Baron General Henri Simon, who forbade his son's use of his surname in an artistic career, Joseph-Philippe Simon began as an actor
under the pseudonym Lockroy at the Odéon-Théâtre de l'Europe and the Comédie-Française in Paris before devoting himself entirely to writing. For a few months in
1848 he served as provisional administrator of the Comédie-Française.
</item 46>

<item 47>
European colonisation of Southeast Asia
The spice trade was made possible by the maritime trade route. In 1498, the Portuguese navigator, Vasco da Gama, sailed round the Cape of Good Hope and opened
up a sea route from Europe to India. Bringing home samples of exotic oriental products, da Gama greatly increased European interest in the new trade route and
the new trade route quickly facilitated the expansion of trade. Eventually, the Dutch wrestled control of it from the Portuguese in the 17th century, and in the
18th century, the British gained control of it from the Dutch. Nevertheless, the spice route greatly increased trading activities, deepened the economic
relations between Europe and Southeast Asia and as a result, more European merchants found their way to Southeast Asia.
</item 47>

<item 48>
Vito Corleone
Vito Andolini Corleone is a fictional character in Mario Puzo's novel "The Godfather" and in the first two of Francis Ford Coppola's film trilogy. He is
portrayed by Marlon Brando in "The Godfather" and then, as a young man, by Robert De Niro in "The Godfather Part II". He is an orphaned Sicilian immigrant who
builds a Mafia empire. Upon his death, Michael, his youngest son, succeeds him as the don of the Corleone crime family.
</item 48>

<item 49>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 49>

<item 50>
Vicente Yáñez Pinzón
Vicente Yáñez Pinzón (; Palos de la Frontera, Spain, c. 1462 – after 1514) was a Spanish navigator, explorer, and "conquistador", the younger of the Pinzón
brothers. Along with his older brother, Martín Alonso Pinzón ("c." 1441 – "c." 1493), who captained the "Pinta", he sailed with Christopher Columbus on the
first voyage to the New World, in 1492, as captain of the "Niña".
</item 50>

<item 51>
Palermo
The city was founded in 734 BC by the Phoenicians as Ziz ('flower'). Palermo then became a possession of Carthage, before becoming part of the Roman Republic,
the Roman Empire and eventually part of the Byzantine Empire, for over a thousand years. The Greeks named the city Panormus meaning 'complete port'. From 831 to
1072 the city was under Arab rule during the Emirate of Sicily when the city first became a capital. The Arabs shifted the Greek name into Balarm, the root for
Palermo's present-day name. Following the Norman reconquest, Palermo became the capital of a new kingdom (from 1130 to 1816), the Kingdom of Sicily and the
capital of the Holy Roman Empire under Frederick II Holy Roman Emperor and Conrad IV of Germany, King of the Romans. Eventually Sicily would be united with the
Kingdom of Naples to form the Kingdom of the Two Sicilies until the Italian unification of 1860.
</item 51>

<item 52>
Reconquista
Ferdinand and Isabella completed the Reconquista with a war against the Emirate of Granada that started in 1482 and ended with Granada's surrender on January 2,
1492. The Moors in Castile previously numbered ``half a million within the realm. ''By 1492 some 100,000 had died or been enslaved, 200,000 had emigrated, and
200,000 remained in Castile. Many of the Muslim elite, including Granada's former Emir Muhammad XII, who had been given the area of the Alpujarras mountains as
a principality, found life under Christian rule intolerable and emigrated to Tlemcen in North Africa.
</item 52>

<item 53>
List of state leaders in 1616
Doge of Venice (1615 -- 1618)
</item 53>

<item 54>
Anglo-Spanish War (1585–1604)
The Anglo - Spanish War (1585 -- 1604) was an intermittent conflict between the kingdoms of Spain and England that was never formally declared. The war was
punctuated by widely separated battles, and began with England's military expedition in 1585 to the Netherlands under the command of the Earl of Leicester in
support of the resistance of the States General to Spanish Habsburg rule.
</item 54>

<item 55>
Anno Domini
On the continent of Europe, Anno Domini was introduced as the era of choice of the Carolingian Renaissance by the English cleric and scholar Alcuin in the late
eighth century. Its endorsement by Emperor Charlemagne and his successors popularizing the use of the epoch and spreading it throughout the Carolingian Empire
ultimately lies at the core of the system's prevalence. According to the Catholic Encyclopedia, popes continued to date documents according to regnal years for
some time, but usage of AD gradually became more common in Roman Catholic countries from the 11th to the 14th centuries. In 1422, Portugal became the last
Western European country to switch to the system begun by Dionysius. Eastern Orthodox countries only began to adopt AD instead of the Byzantine calendar in 1700
when Russia did so, with others adopting it in the 19th and 20th centuries.
</item 55>

<item 56>
Antarctica
Aristotle wrote in his book Meteorology about an Antarctic region in c. 350 B.C. Marinus of Tyre reportedly used the name in his unpreserved world map from the
2nd century A.D. The Roman authors Hyginus and Apuleius (1–2 centuries A.D.) used for the South Pole the romanized Greek name polus antarcticus, from which
derived the Old French pole antartike (modern pôle antarctique) attested in 1270, and from there the Middle English pol antartik in a 1391 technical treatise by
Geoffrey Chaucer (modern Antarctic Pole).
</item 56>

<item 57>
Greeks
Notable Greek seafarers include people such as Pytheas of Marseilles, Scylax of Caryanda who sailed to Iberia and beyond, Nearchus, the 6th century merchant and
later monk Cosmas Indicopleustes (Cosmas who sailed to India) and the explorer of the Northwestern passage Juan de Fuca. In later times, the Romioi plied the
sea-lanes of the Mediterranean and controlled trade until an embargo imposed by the Roman Emperor on trade with the Caliphate opened the door for the later
Italian pre-eminence in trade.
</item 57>

<item 58>
Giovanni Gioseffo dal Sole
Giovanni Gioseffo dal Sole (10 December 1654 – 22 July 1719) was an Italian painter and engraver from Bologna, active in the late-Baroque period. Upon the death
of Carlo Cignani, Gioseffo dal Sole became among the most prominent painters in Bologna, described as the "Guido Moderno".
</item 58>

<item 59>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 59>

<item 60>
Armando Segato
Armando Segato (; 3 May 1930 – 19 February 1973) was an Italian footballer and manager who played as a midfielder.
</item 60>

<item 61>
Edward G. Robinson
After one of his brothers was attacked by an anti-semitic mob, the family decided to immigrate to the United States. Robinson arrived in New York City on
February 21, 1904. "At Ellis Island I was born again", he wrote. "Life for me began when I was 10 years old." He grew up on the Lower East Side, had his Bar
Mitzvah at First Roumanian-American Congregation, and attended Townsend Harris High School and then the City College of New York, planning to become a criminal
attorney. An interest in acting and performing in front of people led to him winning an American Academy of Dramatic Arts scholarship, after which he changed
his name to "Edward G. Robinson" (the G. standing for his original surname).
</item 61>

<item 62>
Austin Warren
Edward Austin Warren Jr. was born in Waltham, Massachusetts on July 4, 1899 as the elder of two sons by Edward Austin Warren, city alderman of Waltham and
expert butcher, and Nellie Myra Anderson Warren. He attended public grammar school in Ashburnham, Massachusetts and briefly attended Waltham High School, where
he received instruction in Latin and studied Esperanto independently. At the age of thirteen, Warren and his family relocated to a lonely farm in Stow,
Massachusetts. He attended Hale High School and received additional training in Latin; he would later consider this instruction responsible for his classical
major at college.
</item 62>

<item 63>
Battle of Aspromonte
The Battle of Aspromonte, also known as The Day of Aspromonte (in Italian: "La Giornata dell'Aspromonte"), was a battle that took place on 29 August 1862, and
was an inconclusive episode of the Italian unification process. The battle is named after the mountain Aspromonte in southern Italy, which is near the place
where the battle occurred. In the battle, the Royal Italian Army defeated Giuseppe Garibaldi's army of volunteers, who were marching from Sicily towards Rome,
with the intent of annexing it into the Kingdom of Italy. In the battle, which took place a few kilometers from Gambarie, Garibaldi was wounded and taken as
prisoner.
</item 63>

<item 64>
Zheng He
Zheng He (Chinese: 鄭和; 1371 -- 1433 or 1435) was a Chinese mariner, explorer, diplomat, fleet admiral, and enslaved court eunuch during China's early Ming
dynasty. He was originally born as Ma He in a Muslim family, later adopted the conferred surname Zheng from Emperor Yongle. Zheng commanded expeditionary
voyages to Southeast Asia, South Asia, Western Asia, and East Africa from 1405 to 1433. His larger ships stretched 120 meters or more in length. These carried
hundreds of sailors on four tiers of decks.
</item 64>

<item 65>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 65>

<item 66>
Willem Janszoon
On 18 November 1605, the Duyfken sailed from Bantam to the coast of western New Guinea. After that, Janszoon crossed the eastern end of the Arafura Sea into the
Gulf of Carpentaria, without being aware of the existence of Torres Strait. The Duyfken was actually in Torres Strait in February 1606, a few months before
Spanish explorer Luís Vaz de Torres sailed through it. On 26 February 1606, Janzoon made landfall at the Pennefather River on the western shore of Cape York in
Queensland, near what is now the town of Weipa. This is the first recorded European landfall on the Australian continent. Janszoon proceeded to chart some 320
km (200 mi) of the coastline, which he thought was a southerly extension of New Guinea.
</item 66>

<item 67>
John Cabot
John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the
commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To
mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as
representing Cabot's first landing site. However, alternative locations have also been proposed.
</item 67>

<item 68>
Pedro Álvares Cabral
Pedro Álvares Cabral (European Portuguese: (ˈpeðɾu ˈaɫvɐr (ɨ) ʃ kɐˈβɾaɫ) or Brazilian Portuguese: (ˈpedɾu ˈawvaɾis kaˈbɾaw); c. 1467 or 1468 -- c. 1520) was a
Portuguese nobleman, military commander, navigator and explorer regarded as the European discoverer of Brazil. In 1500 Cabral conducted the first substantial
exploration of the northeast coast of South America and claimed it for Portugal. While details of Cabral's early life remain unclear, it is known that he came
from a minor noble family and received a good education. He was appointed to head an expedition to India in 1500, following Vasco da Gama's newly - opened route
around Africa. The undertaking had the aim of returning with valuable spices and of establishing trade relations in India -- bypassing the monopoly on the spice
trade then in the hands of Arab, Turkish and Italian merchants.
</item 68>

<item 69>
Giovanni Battista Caviglia
Giovanni Battista Caviglia (1770 in Genoa – September 7, 1845 in Paris) was an explorer, navigator and Italian Egyptologist. He was one of the pioneers of
Egyptian archeology of his time. He was influential in the excavation of the Sphinx of Giza near Cairo.
</item 69>

<item 70>
Gaston de Gerlache
Gaston de Gerlache was the son of Adrien de Gerlache and followed in the tracks of his father by leading the second Belgian expedition to Antarctica in
1957–1958, 60 years after his father led the 1897–1899 Belgian Antarctic Expedition with the ship Belgica.
</item 70>

<item 71>
Jason and the Argonauts (1963 film)
Men from all over Greece compete for the honor. Because their ship is named the Argo after her builder, Argus (Laurence Naismith), the crew are dubbed the
Argonauts. Among them are Hercules (Nigel Green), Hylas (John Cairney), and Acastus (Gary Raymond), the son of Pelias, sent by his father to sabotage the
voyage.
</item 71>

<item 72>
Treaty of Barcelona (1493)
The Treaty of Barcelona was signed on 19 January 1493 between France and the Crown of Aragon. Based on the terms of the agreement, France returned Roussillon
and Cerdagne to the Crown of Aragon. In return, the Crown of Aragon vowed to maintain neutrality during any French invasions of Italy.
</item 72>

<item 73>
Annibale Bergonzoli
Annibale Bergonzoli (1 November 1884 – 31 July 1973), nicknamed ""barba elettrica"", "Electric Whiskers", was an Italian Lieutenant General who served during
World War I, the Spanish Civil War and World War II. In 1940 he commanded the defences of Bardia, Libya. In February 1941, after the disastrous Battle of Beda
Fomm, Bergonzoli surrendered to Australian forces. He was held as a prisoner in India and the USA before being repatriated to Italy. Bergonzoli settled in his
birthplace, Cannobio, and died there in 1973.
</item 73>

<item 74>
Edward Alacampe
Edward Alacampe (1581 – 6 February 1646), an English Jesuit, became a member of the English College, Rome in 1605. Three years later he entered the Society of
Jesus; in 1614, he was at the new college in Liege. Afterwards, he held the office of procurator at Rome, and died in the house of probation at Ghent.
</item 74>

<item 75>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 75>

<item 76>
Texar's Revenge, or, North Against South
Texar's Revenge, or, North Against South () is the full title of the English translation of the novel written by the French science-fiction author Jules Verne,
and centers on the story of James Burbank, an antislavery northerner living near Jacksonville, Florida, and Texar, a pro-slavery southerner who holds a vendetta
against Burbank. Originally published in France in 1887, the book received a tepid reaction upon its release in the United States, partly because of Verne's
inexpertise regarding some details of the American Civil War, and has since fallen into obscurity compared to many of Verne's other works.
</item 76>

<item 77>
Richard Armitage (actor)
Richard Crispin Armitage (born 22 August 1971) is an English film, television, theatre and voice actor. He received notice in the UK with his first leading role
as John Thornton in the British television programme North & South (2004). But it was his role as dwarf prince and leader Thorin Oakenshield in Peter Jackson's
film trilogy adaptation of The Hobbit that first brought him international recognition. Other notable roles include John Proctor in Yaël Farber's stage
production of Arthur Miller's The Crucible, Francis Dolarhyde in the American TV series Hannibal, Lucas North in the British TV drama Spooks, John Porter in the
British TV drama Strike Back, and Guy of Gisborne in the British TV drama Robin Hood. He more recently voiced Trevor Belmont in the Netflix adaptation of
Castlevania.
</item 77>

<item 78>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 78>

<item 79>
Arturo Tappin
Arturo Tappin is a smooth jazz and jazz/reggae saxophonist from Barbados. He has performed with Roberta Flack, Monty Alexander, and on an album by Luther
Vandross.
</item 79>

<item 80>
Robert M. Young (director)
Robert Milton Young, usually known as Robert M. Young (born November 22, 1924 in New York City, New York), is an American multi-award-winning screenwriter,
director, cinematographer and producer. In 1985 he was a member of the jury at the 14th Moscow International Film Festival. He has frequently cast Edward James
Olmos in his movies, directing him in "Alambrista!" (1977), "The Ballad of Gregorio Cortez" (1982), "Saving Grace" (1986), "Triumph of the Spirit" (1989),
"Talent for the Game" (1991), "Roosters" (1993), "Slave of Dreams" (1995) and "Caught" (1996). He produced Olmos's directorial debut, "American Me" (1992).
</item 80>

<item 81>
British Empire
The foundations of the British Empire were laid when England and Scotland were separate kingdoms. In 1496 King Henry VII of England, following the successes of
Spain and Portugal in overseas exploration, commissioned John Cabot to lead a voyage to discover a route to Asia via the North Atlantic. Cabot sailed in 1497,
five years after the European discovery of America, and although he successfully made landfall on the coast of Newfoundland (mistakenly believing, like
Christopher Columbus, that he had reached Asia), there was no attempt to found a colony. Cabot led another voyage to the Americas the following year but nothing
was heard of his ships again.
</item 81>

<item 82>
Olive
Olives are not native to the Americas. Spanish colonists brought the olive to the New World, where its cultivation prospered in present - day Peru and Chile.
The first seedlings from Spain were planted in Lima by Antonio de Rivera in 1560. Olive tree cultivation quickly spread along the valleys of South America's dry
Pacific coast where the climate was similar to the Mediterranean. Spanish missionaries established the tree in the 18th century in California. It was first
cultivated at Mission San Diego de Alcalá in 1769 or later around 1795. Orchards were started at other missions, but in 1838, an inspection found only two olive
orchards in California. Cultivation for oil gradually became a highly successful commercial venture from the 1860s onward. In Japan, the first successful
planting of olive trees happened in 1908 on Shodo Island, which became the cradle of olive cultivation. An estimated 865 million olive trees are in the world
today (as of 2005), and the vast majority of these are found in Mediterranean countries, with traditionally marginal areas accounting for no more than 25% of
olive - planted area and 10% of oil production.
</item 82>

<item 83>
Silvestre De León
Silvestre De León was born in 1802 in Texas, the third child of empresario Martín De León and his wife Patricia de la Garza De León. Older brother Fernando De
León had been born in Mexico in 1798. Sister Candelaria, who married José Miguel Aldrete, was born in Texas in 1800. They would eventually be joined by two more
brothers: Felix (1806) and Agapito (1808). Five more sisters would also be born into the family: Guadalupe (1804) who married Desedrio Garcia; Maria (1810) who
married Rafael Manchola; Refugia (1812) who married José María Jesús Carbajal; Augustina (1814) who married Plácido Benavides; and Francisca (1818) who married
Vincente Dosal.
</item 83>

<item 84>
Portrait of a Young Englishman
Portrait of a Young Englishman ("Portrait of a Young Man with Grey Eyes") is a 1540–45 portrait by Titian, now held in the Palazzo Pitti. Its subject is
unidentified, but may be Henry Howard, Ottavio Farnese or Ippolito Rominaldi.
</item 84>

<item 85>
Battle of Ponta Delgada
The naval Battle of Ponta Delgada, "Battle of São Miguel" or specifically the "Battle of Vila Franca do Campo" took place on 26 July 1582, off the coast of the
island of São Miguel in the Portuguese archipelago of the Azores, during the War of the Portuguese Succession. A combined corsair expedition, mainly French (an
Anglo-French fleet with Portuguese forces included), sailed against a Spanish naval force made up of Portuguese and Castilian ships, to preserve control of the
Azores under pretender António, Prior of Crato and to defend the islands from incorporation into the Iberian Union—the largest French force sent overseas before
the age of Louis XIV.
</item 85>

<item 86>
Frederick de Houtman
Frederick de Houtman (1571 – 21 October 1627), or Frederik de Houtman, was a Dutch explorer who sailed along the Western coast of Australia en route to Batavia,
known today as Jakarta in Indonesia. He made observations of the southern stars and possibly contributed to the creation of 12 new southern constellations.
</item 86>

<item 87>
Pedro Álvares Cabral
Although the previous expedition of Vasco da Gama to India, on its sea route, had recorded signs of land west of the southern Atlantic Ocean (in 1497), Cabral
is regarded as the first captain who ever touched four continents, leading the first expedition that united Europe, Africa, America, and Asia.
</item 87>

<item 88>
Zorro and Son
Zorro and Son is an American television Western based on the character Zorro that aired on CBS. Created by Walt Disney Television, the series stars Henry Darrow
as Zorro (Don Diego) and Paul Regina as his son Zorro Jr. (Don Carlos).
</item 88>

<item 89>
Northwest Passage
For centuries, European explorers sought a navigable passage as a possible trade route to Asia. An ice - bound northern route was discovered in 1850 by the
Irish explorer Robert McClure; it was through a more southerly opening in an area explored by the Scotsman John Rae in 1854 that Norwegian Roald Amundsen made
the first complete passage in 1903 -- 1906. Until 2009, the Arctic pack ice prevented regular marine shipping throughout most of the year. Arctic sea ice
decline has rendered the waterways more navigable for ice navigation.
</item 89>

<item 90>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 90>

<item 91>
Northwest Passage
The first recorded attempt to discover the Northwest Passage was the east - west voyage of John Cabot in 1497, sent by Henry VII in search of a direct route to
the Orient. In 1524, Charles V sent Estêvão Gomes to find a northern Atlantic passage to the Spice Islands. An English expedition was launched in 1576 by Martin
Frobisher, who took three trips west to what is now the Canadian Arctic in order to find the passage. Frobisher Bay, which he first charted, is named after him.
</item 91>

<item 92>
Francisco de Eliza
Francisco de Eliza y Reventa (1759 – February 19, 1825) was a Spanish naval officer, navigator, and explorer. He is remembered mainly for his work in the
Pacific Northwest. He was the commandant of the Spanish post in Nootka Sound on Vancouver Island, and led or dispatched several exploration voyages in the
region, including the Strait of Juan de Fuca and the Strait of Georgia.
</item 92>

<item 93>
Grimaldo Canella
Grimaldo Canella (d. c. 1184) was the youngest son of Otto Canella and Consul of Genoa in 1162, 1170, and 1184. He later served as an ambassador to the Holy
Roman Empire of Frederick Barbarossa.
</item 93>

<item 94>
Alboin
Alboin was probably born in the 530s in Pannonia, the son of Audoin and his wife, Rodelinda. She may have been the niece of King Theodoric and betrothed to
Audoin through the mediation of Emperor Justinian. Like his father, Alboin was raised a pagan, although Audoin had at one point attempted to gain Byzantine
support against his neighbours by professing himself a Christian. Alboin took as his first wife the Christian Chlothsind, daughter of the Frankish King
Chlothar. This marriage, which took place soon after the death of the Frankish ruler Theudebald in 555, is thought to reflect Audoin's decision to distance
himself from the Byzantines, traditional allies of the Lombards, who had been lukewarm when it came to supporting Audoin against the Gepids. The new Frankish
alliance was important because of the Franks' known hostility to the Byzantine empire, providing the Lombards with more than one option.
</item 94>

<item 95>
Vincenzo Lavarra
Vincenzo Lavarra (born January 27, 1954) is an Italian politician and a Member of the European Parliament. He is a member of the Democrats of the Left (DS),
which is a part of the Socialist Group in the European Parliament. Lavarra is a member of the Committee on Industry, Research and Energy and the delegation for
relations with the countries of Southeast Asia and the Association of Southeast Asian Nations. He is a substitute on the Committee on Agriculture and Rural
Development and the delegation for relations with the People's Republic of China.
</item 95>

<item 96>
History of Australia
The first known landing in Australia by Europeans was by Dutch navigator Willem Janszoon in 1606. Twenty - nine other Dutch navigators explored the western and
southern coasts in the 17th century, and dubbed the continent New Holland. Macassan trepangers visited Australia's northern coasts after 1720, possibly earlier.
Other European explorers followed until, in 1770, Lieutenant James Cook charted the east coast of Australia for Great Britain and returned with accounts
favouring colonisation at Botany Bay (now in Sydney), New South Wales.
</item 96>

<item 97>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 97>

<item 98>
Larry Alcala
He was born on August 18, 1926 to Ernesto Alcala and Elpidia Zarate in Daraga, Albay. Through a scholarship from Manila Times granted by the publisher Ramón
Roces, he obtained a degree of Bachelor of Fine Arts in Painting at the University of the Philippines (UP) in 1950. He became a professor at the same university
from 1951 to 1981. He also received the Australian Cultural Award accompanied by a travel study grant in 1975.
</item 98>

<item 99>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 99>
=== END ITEM id=ea151d1834e84047 ===

=== ITEM id=53186c07d7d3765d ===
Gold sentences and facts:
Sentence 0: In 1968, Tito offered Czechoslovak leader Alexander Dubček to fly to Prague on three hours notice if Dubček needed help in facing down the Soviets. In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
  Fact 0.0: In 1968, Tito offered to fly to Prague on three hours notice to Czechoslovak leader Alexander Dubček.
  Fact 0.1: Tito's offer to Dubček applied if Dubček needed help in facing down the Soviets.
  Fact 0.2: In April 1969, Tito removed generals Ivan Gošnjak and Rade Hamović.
  Fact 0.3: Tito removed generals Ivan Gošnjak and Rade Hamović in the aftermath of the invasion of Czechoslovakia.
  Fact 0.4: Tito removed the generals due to the unpreparedness of the Yugoslav army to respond to a similar invasion of Yugoslavia.
Sentence 1: Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments. For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala under Kjell Eugenio Laugerud García.
  Fact 1.0: Because of its neutrality, Yugoslavia would often be rare among Communist countries in having diplomatic relations with right-wing, anti-Communist governments.
  Fact 1.1: Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay.
  Fact 1.2: Chile under Pinochet was one notable exception to Yugoslavia's neutral stance toward anti-communist countries.
  Fact 1.3: Yugoslavia was one of many countries which severed diplomatic relations with Chile after Salvador Allende was overthrown.
  Fact 1.4: Yugoslavia provided military aid and arms supplies to staunchly anti-Communist regimes.
  Fact 1.5: Guatemala under Kjell Eugenio Laugerud García was one such staunchly anti-Communist regime that received Yugoslav military aid and arms.
Sentence 2: Currently, the army is divided into the Regular Army, the Army Reserve, and the Army National Guard. The army is also divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor. Before 1903 members of the National Guard were considered state soldiers unless federalized (i.e., activated) by the President. Since the Militia Act of 1903 all National Guard soldiers have held dual status: as National Guardsmen under the authority of the governor of their state or territory and, when activated, as a reserve of the U.S. Army under the authority of the President.
  Fact 2.0: The army is currently divided into the Regular Army, the Army Reserve, and the Army National Guard.
  Fact 2.1: The army is divided into major branches such as Air Defense Artillery, Infantry, Aviation, Signal Corps, Corps of Engineers, and Armor.
  Fact 2.2: Before 1903, members of the National Guard were considered state soldiers unless federalized (activated) by the President.
  Fact 2.3: Since the Militia Act of 1903, all National Guard soldiers have held dual status.
  Fact 2.4: Under dual status, National Guardsmen are under the authority of the governor of their state or territory.
  Fact 2.5: Under dual status, when activated, National Guardsmen are a reserve of the U.S. Army under the authority of the President.
Sentence 3: The ZH-29 was a semi-automatic rifle developed in Czechoslovakia during the late 1920s, and used by the Chinese National Revolutionary Army. The ZH-29 is one of the first successful self-loading rifles in service.
  Fact 3.0: The ZH-29 was a semi-automatic rifle developed in Czechoslovakia during the late 1920s.
  Fact 3.1: The ZH-29 was used by the Chinese National Revolutionary Army.
  Fact 3.2: The ZH-29 is one of the first successful self-loading rifles in service.

Retrieved items:
<item 1>
27th (Home Counties) Anti-Aircraft Brigade
27th (Home Counties) Anti-Aircraft Brigade (27 AA Bde) was an Air Defence formation of the British Army in World War II that served in The Blitz and later
converted to infantry.
</item 1>

<item 2>
Anti-aircraft warfare
From the early 1930s eight countries developed radar, these developments were sufficiently advanced by the late 1930s for development work on sound locating
acoustic devices to be generally halted, although equipment was retained. Furthermore, in Britain the volunteer Observer Corps formed in 1925 provided a network
of observation posts to report hostile aircraft flying over Britain. Initially radar was used for airspace surveillance to detect approaching hostile aircraft.
However, the German Würzburg radar was capable of providing data suitable for controlling AA guns and the British AA No 1 Mk 1 GL radar was designed to be used
on AA gun positions.
</item 2>

<item 3>
Anti-aircraft warfare
Initially sensors were optical and acoustic devices developed during the First World War and continued into the 1930s, but were quickly superseded by radar,
which in turn was supplemented by optronics in the 1980s. Command and control remained primitive until the late 1930s, when Britain created an integrated system
for ADGB that linked the ground-based air defence of the army's AA Command, although field-deployed air defence relied on less sophisticated arrangements. NATO
later called these arrangements an "air defence ground environment", defined as "the network of ground radar sites and command and control centres within a
specific theatre of operations which are used for the tactical control of air defence operations".
</item 3>

<item 4>
Josip Broz Tito
Because of its neutrality, Yugoslavia would often be rare among Communist countries to have diplomatic relations with right-wing, anti-Communist governments.
For example, Yugoslavia was the only communist country allowed to have an embassy in Alfredo Stroessner's Paraguay. One notable exception to Yugoslavia's
neutral stance toward anti-communist countries was Chile under Pinochet; Yugoslavia was one of many countries which severed diplomatic relations with Chile
after Salvador Allende was overthrown. Yugoslavia also provided military aid and arms supplies to staunchly anti-Communist regimes such as that of Guatemala
under Kjell Eugenio Laugerud García.
</item 4>

<item 5>
ZH-29
The ZH-29 was a semi-automatic rifle developed in Czechoslovakia during the late 1920s, and used by the Chinese National Revolutionary Army. The ZH-29 is one of
the first successful self-loading rifles in service.
</item 5>

<item 6>
Anti-aircraft warfare
The allies' most advanced technologies were showcased by the anti-aircraft defence against the German V-1 cruise missiles (V stands for Vergeltungswaffe,
"retaliation weapon"). The 419th and 601st Antiaircraft Gun Battalions of the US Army were first allocated to the Folkestone-Dover coast to defend London, and
then moved to Belgium to become part of the "Antwerp X" project. With the liberation of Antwerp, the port city immediately became the highest priority target,
and received the largest number of V-1 and V-2 missiles of any city. The smallest tactical unit of the operation was a gun battery consisting of four 90 mm guns
firing shells equipped with a radio proximity fuse. Incoming targets were acquired and automatically tracked by SCR-584 radar, developed at the MIT Rad Lab.
Output from the gun-laying radar was fed to the M-9 director, an electronic analog computer developed at Bell Laboratories to calculate the lead and elevation
corrections for the guns. With the help of these three technologies, close to 90% of the V-1 missiles, on track to the defence zone around the port, were
destroyed.
</item 6>

<item 7>
Korean War
The Chinese intervention in late October 1950 bolstered the Korean People's Air Force (KPAF) of North Korea with the MiG-15, one of the world's most advanced
jet fighters. The fast, heavily armed MiG outflew first-generation UN jets such as the F-80 (United States Air Force) and Gloster Meteors (Royal Australian Air
Force), posing a real threat to B-29 Superfortress bombers even under fighter escort. Fearful of confronting the United States directly, the Soviet Union denied
involvement of their personnel in anything other than an advisory role, but air combat quickly resulted in Soviet pilots dropping their code signals and
speaking over the wireless in Russian. This known direct Soviet participation was a casus belli that the UN Command deliberately overlooked, lest the war for
the Korean peninsula expand to include the Soviet Union, and potentially escalate into atomic warfare.
</item 7>

<item 8>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 8>

<item 9>
Modern history
The Soviet Union created the Eastern Bloc of countries that it occupied, annexing some as Soviet Socialist Republics and maintaining others as satellite states
that would later form the Warsaw Pact. The United States and various western European countries began a policy of "containment" of communism and forged myriad
alliances to this end, including NATO. Several of these western countries also coordinated efforts regarding the rebuilding of western Europe, including western
Germany, which the Soviets opposed. In other regions of the world, such as Latin America and Southeast Asia, the Soviet Union fostered communist revolutionary
movements, which the United States and many of its allies opposed and, in some cases, attempted to "roll back". Many countries were prompted to align themselves
with the nations that would later form either NATO or the Warsaw Pact, though other movements would also emerge.
</item 9>

<item 10>
Warsaw Pact
The multi-national Communist armed forces' sole joint action was the Warsaw Pact invasion of Czechoslovakia in August 1968. All member countries, with the
exception of the Socialist Republic of Romania and the People's Republic of Albania participated in the invasion.
</item 10>
=== END ITEM id=53186c07d7d3765d ===
