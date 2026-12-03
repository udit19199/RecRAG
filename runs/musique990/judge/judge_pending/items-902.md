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

=== ITEM id=c2dc4dd8932fb36b ===
Gold sentences and facts:
Sentence 0: Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
  Fact 0.0: Sebastian Cabot (1474 – December 1557) was an Italian explorer.
  Fact 0.1: Sebastian Cabot was likely born in the Venetian Republic.
  Fact 0.2: Sebastian Cabot was the son of Italian explorer John Cabot (Giovanni Caboto).
  Fact 0.3: Sebastian Cabot's mother was Mattea, the Venetian wife of John Cabot.
Sentence 1: Paula Santiago (born 1969 in Guadalajara) is a Mexican mixed media artist whose works have been displayed at the Monterrey Museum of Modern Art and several galleries in Europe and North America. Most of her work stands out by being made with her own blood and hair.
  Fact 1.0: Paula Santiago was born in 1969 in Guadalajara.
  Fact 1.1: Paula Santiago is a Mexican mixed media artist.
  Fact 1.2: Paula Santiago's works have been displayed at the Monterrey Museum of Modern Art.
  Fact 1.3: Paula Santiago's works have been displayed at several galleries in Europe and North America.
  Fact 1.4: Most of Paula Santiago's work is made with her own blood and hair.
Sentence 2: Manuel Balbi (born March 13, 1978, Guadalajara, Jalisco, Mexico), is a Mexican actor, known for Seres: Genesis (2010), Casi treinta (2014) and Agua y aceite (2002).
  Fact 2.0: Manuel Balbi was born on March 13, 1978, in Guadalajara, Jalisco, Mexico.
  Fact 2.1: Manuel Balbi is a Mexican actor.
  Fact 2.2: Manuel Balbi is known for Seres: Genesis (2010).
  Fact 2.3: Manuel Balbi is known for Casi treinta (2014).
  Fact 2.4: Manuel Balbi is known for Agua y aceite (2002).
Sentence 3: John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site. However, alternative locations have also been proposed.
  Fact 3.0: John Cabot (Italian: Giovanni Caboto) lived from c. 1450 to c. 1500.
  Fact 3.1: John Cabot was a Venetian navigator and explorer.
  Fact 3.2: John Cabot's 1497 discovery of the coast of North America was made under the commission of Henry VII of England.
  Fact 3.3: John Cabot's 1497 discovery was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century.
  Fact 3.4: The Canadian and British governments elected Cape Bonavista, Newfoundland, as representing Cabot's first landing site, to mark the 500th anniversary of Cabot's expedition.
  Fact 3.5: Alternative locations for Cabot's first landing site have also been proposed.

Retrieved items:
<item 1>
Francesco
Francesco, the Italian (and original) version of the personal name "Francis", is the most common given name among males in Italy, and is the given name of:
</item 1>

<item 2>
Anthony of Padua
Saint Anthony of Padua (Portuguese: Santo António de Lisboa), born Fernando Martins de Bulhões (15 August 1195 -- 13 June 1231), also known as Anthony of
Lisbon, was a Portuguese Catholic priest and friar of the Franciscan Order. He was born and raised by a wealthy family in Lisbon, Portugal, and died in Padua,
Italy. Noted by his contemporaries for his powerful preaching, expert knowledge of scripture, and undying love and devotion to the poor and the sick, he was one
of the most quickly canonized saints in church history. He was proclaimed a Doctor of the Church on 16 January 1946. He is also the patron saint of lost things.
</item 2>

<item 3>
Sanpolino (Brescia Metro)
Sanpolino is a station of the Brescia Metro, in the city of Brescia in northern Italy. The station is located in the centre of Sanpolino, a densely populated
modern and innovative suburb of Brescia.
</item 3>

<item 4>
Gaston de Gerlache
Gaston de Gerlache was the son of Adrien de Gerlache and followed in the tracks of his father by leading the second Belgian expedition to Antarctica in
1957–1958, 60 years after his father led the 1897–1899 Belgian Antarctic Expedition with the ship Belgica.
</item 4>

<item 5>
Balfrin
The Balfrin is a mountain of the Swiss Pennine Alps, located north of the Dom in the canton of Valais. It belongs to the Mischabel massif, which lies between
the Mattertal and the Saastal.
</item 5>

<item 6>
Palermo
The city was founded in 734 BC by the Phoenicians as Ziz ('flower'). Palermo then became a possession of Carthage, before becoming part of the Roman Republic,
the Roman Empire and eventually part of the Byzantine Empire, for over a thousand years. The Greeks named the city Panormus meaning 'complete port'. From 831 to
1072 the city was under Arab rule during the Emirate of Sicily when the city first became a capital. The Arabs shifted the Greek name into Balarm, the root for
Palermo's present-day name. Following the Norman reconquest, Palermo became the capital of a new kingdom (from 1130 to 1816), the Kingdom of Sicily and the
capital of the Holy Roman Empire under Frederick II Holy Roman Emperor and Conrad IV of Germany, King of the Romans. Eventually Sicily would be united with the
Kingdom of Naples to form the Kingdom of the Two Sicilies until the Italian unification of 1860.
</item 6>

<item 7>
Cornelis de Houtman
Cornelis de Houtman (2 April 1565 – 1 September 1599), brother of Frederick de Houtman, was a Dutch explorer who discovered a new sea route from Europe to
Indonesia and who thus begun the Dutch spice trade. At the time, the Portuguese Empire held a monopoly on the spice trade, and the voyage was a symbolic victory
for the Dutch, even though the voyage itself was a disaster. Houtman was also a spy, having worked against the Portuguese by bringing back to the Netherlands
privileged nautical information obtained during his stay in Portugal.
</item 7>

<item 8>
Anthony Maria Zaccaria
Saint Anthony Maria Zaccaria (Italian: Antonio Maria Zaccaria) (1502 – 5 July 1539) was an early leader of the Counter Reformation, the founder of religious
orders (Barnabites) and a promoter of the devotion to the Passion of Christ, the Eucharist and the renewal of the religious life among the lay people. His feast
day is celebrated on 5 July.
</item 8>

<item 9>
Balanak Bonihar O Pallavi
Balanak Bonihar O Pallavi ("The peasants on the banks of river Balan and Pallavi") is a short story collection, written by Dr Binod Bihari Verma, on the village
life of Mithila on the banks of the Kosi River and its tributaries.
</item 9>

<item 10>
Alessandro Zezzos
He studied under Giacomo Favretto, Alessandro Milesi, and Luigi Nono at the Academy of Fine Arts in his native Venice. In 1873, he exhibited in Venice: "Né
sposo né figlio" and "Scena famigliare". In 1877 at Paris, "Les saltimbanques" and "Les pingeons de Saint Marc". He was active as a painter in Venice. Among his
watercolors are "Le rondini", exhibited at 1880 at Turin; "Una calle", exhibited at the 1891 Mostra Triennale of the Brera Academy. In 1881 at Milan, displayed
the paintings: "Mercante di ventagli"; "At the Predica", "Half-figure of a Girl"; and "Popolana". In 1883 in Rome, exhibited: "The Lovers". He painted "Love
Letter", "Una fuga nel 1700"; and "The Dockside of San Marco".
</item 10>

<item 11>
Claudia Cardinale
Claudia Cardinale was born Claude Joséphine Rose Cardinale in La Goulette, a neighborhood of Tunis, French protectorate of Tunisia, on 15 April 1938. Her
mother, Yolande Greco, was born in Tunisia to Sicilian emigrants from Trapani. Her maternal grandparents had a small shipbuilding firm in Trapani, but later
settled in La Goulette, where a large Italian community existed. Her father, Francesco Cardinale, was a railway worker, born in Gela, Sicily. Her native
languages were French, Tunisian Arabic, and the Sicilian language of her parents. She did not learn to speak Italian until she had already begun to be cast for
Italian films.
</item 11>

<item 12>
Giovanni Battista Lampugnani
Giovanni Battista Lampugnani (c. 1708 – 2 June 1786) was an Italian composer, born in Milan. He studied in Naples where he made his debut as a composer of opera
in 1732. In 1743 he went to London to take over the Opera from Baldassare Galuppi at the King's Theatre, but he soon returned to Milan. Lampugnani later became
the "maestro al cembalo" (meaning "master of the harpsichord") in 1779 at the Teatro alla Scala.
</item 12>

<item 13>
Lorenzo Costa the Younger
Lorenzo Costa the Younger (1537–1583) was an Italian painter of the Renaissance period, active in his native city of Mantua.
</item 13>

<item 14>
Battle of Aspromonte
The Battle of Aspromonte, also known as The Day of Aspromonte (in Italian: "La Giornata dell'Aspromonte"), was a battle that took place on 29 August 1862, and
was an inconclusive episode of the Italian unification process. The battle is named after the mountain Aspromonte in southern Italy, which is near the place
where the battle occurred. In the battle, the Royal Italian Army defeated Giuseppe Garibaldi's army of volunteers, who were marching from Sicily towards Rome,
with the intent of annexing it into the Kingdom of Italy. In the battle, which took place a few kilometers from Gambarie, Garibaldi was wounded and taken as
prisoner.
</item 14>

<item 15>
Exploration of North America
Italian navigator and explorer Giovanni Caboto (known in English as John Cabot) is credited with the discovery of continental North America on June 24, 1497,
under the commission of Henry VII of England. Though the exact location of his discovery remains disputed, the Canadian and United Kingdom governments' official
position is that he landed on the island of Newfoundland. The English presence through Giovanni Caboto was signaled in Juan de la Cosa's map of 1500.
</item 15>

<item 16>
In the Footsteps of Marco Polo
In the Footsteps of Marco Polo is a 2008 PBS documentary film detailing Denis Belliveau and Francis O'Donnell's 1993 retracing of Marco Polo's journey from
Venice to Anatolia, Persia, India and China. The movie documents the first quest "to visit and document every region Marco Polo claimed to have traveled" using
only land and sea methods of transportation. Mike Hale of "The New York Times" writes that the documentary includes how Belliveau and O'Donnell "encountered
Mongol horsemen and hostile Chinese security officers and survived a firefight between Afghan factions. In the spirit of Polo's journey -- and to prove a point
regarding the authenticity of his account -- they disdained airplanes, traveling by foot, on horses and camels and by jeep, boat and train." A text by the same
name as the video, "In the Footsteps of Marco Polo", written by Belliveau and O'Donnell, and published by Rowman & Littlefield, serves as a companion to the
documentary film. "In the Footsteps of Marco Polo" has been used by Belliveau to create a unique interdisciplinary educational curriculum that he presents at
schools and libraries across the United States and internationally.
</item 16>

<item 17>
Afonso, Duke of Porto
Infante D. Afonso of Braganza, Duke of Porto (; 31 July 1865 in Palace of Ajuda, Lisbon – 21 February 1920 in Naples, Italy) was a Portuguese Infante of the
House of Braganza, the son of King Dom Luis I of Portugal and his wife, Dona Maria Pia of Savoy. From 1908 to the abolition of the Portuguese Monarchy in 1910
he was the Prince Royal of Portugal as heir presumptive to his nephew, King Dom Manuel II.
</item 17>

<item 18>
Joseph De Piro
Giuseppe De Piro or Joseph De Piro, (2 November 1877 – 17 September 1933) was a Roman Catholic priest and missionary. He founded The Missionary Society of St
Paul (MSSP) in June 1910 with a charism that Maltese priests would become missionaries. Presently holding the status of Servant of God, he is a candidate for
beatification.
</item 18>

<item 19>
Venice
Venice Italian: Venezia Comune Comune di Venezia A collage of Venice: at the top left is the Piazza San Marco, followed by a view of the city, then the Grand
Canal, and (smaller) the interior of La Fenice and, finally, the Island of San Giorgio Maggiore. Flag Venice Location of Venice in Veneto Venice Venice (Italy)
Venice Venice (Europe) Show map of Veneto Show map of Italy Show map of Europe Show all Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N
12.33583 ° E ﻿ / 45.43750; 12.33583 Coordinates: 45 ° 26 ′ 15 ''N 12 ° 20 ′ 9'' E ﻿ / ﻿ 45.43750 ° N 12.33583 ° E ﻿ / 45.43750; 12.33583 Country Italy Region
Veneto Metropolitan city Venice (VE) Frazioni Chirignago, Favaro Veneto, Mestre, Marghera, Murano, Burano, Giudecca,
</item 19>

<item 20>
Pruno (Cilento)
Pruno is a forest in the Campania region of southern Italy. It is the largest woodlands of central Cilento region. The hamlets ("frazioni") with this name are
situated in the municipalities of Laurino, Valle dell'Angelo and Piaggine, and are considered a singular village.
</item 20>

<item 21>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 21>

<item 22>
Pedro Álvares Cabral
His fleet of 13 ships sailed far into the western Atlantic Ocean, perhaps intentionally, where he made landfall on what he initially assumed to be a large
island. As the new land was within the Portuguese sphere according to the Treaty of Tordesillas, Cabral claimed it for the Portuguese Crown. He explored the
coast, realizing that the large land mass was probably a continent, and dispatched a ship to notify King Manuel I of the new territory. The continent was South
America, and the land he had claimed for Portugal later came to be known as Brazil. The fleet reprovisioned and then turned eastward to resume the journey to
India.
</item 22>

<item 23>
Rosa Maltoni
Rosa Maltoni (married Mussolini; 22 April 1858 - 19 February 1905) was the mother of Italian Fascist founder and leader Benito Mussolini. Maltoni was a Catholic
schoolteacher who married Alessandro Mussolini. After Benito, Rosa had three more children, Arnaldo, Laura, and Edvige. She died of meningitis in 1905.
</item 23>

<item 24>
William W. Blair
Blair was born in Holley, New York. In 1839, his family moved to LaSalle County, Illinois. In 1851, Blair encountered missionaries from the Latter Day Saint
movement. On October 8, 1851, Blair was baptized by William Smith, the younger brother of Joseph Smith, the founder of the Latter Day Saint movement.
</item 24>

<item 25>
Portrait of Lavinia Vecellio
Portrait of Lavinia Vecellio is a c.1545 portrait by Tiziano Vecellio (Titian) of his daughter Lavinia. This oil on wood painting is held in the Museo di
Capodimonte, Naples.
</item 25>

<item 26>
Annibale Bergonzoli
Annibale Bergonzoli (1 November 1884 – 31 July 1973), nicknamed ""barba elettrica"", "Electric Whiskers", was an Italian Lieutenant General who served during
World War I, the Spanish Civil War and World War II. In 1940 he commanded the defences of Bardia, Libya. In February 1941, after the disastrous Battle of Beda
Fomm, Bergonzoli surrendered to Australian forces. He was held as a prisoner in India and the USA before being repatriated to Italy. Bergonzoli settled in his
birthplace, Cannobio, and died there in 1973.
</item 26>

<item 27>
Manuel Balbi
Manuel Balbi (born March 13, 1978, Guadalajara, Jalisco, Mexico), is a Mexican actor, known for Seres: Genesis (2010), Casi treinta (2014) and Agua y aceite
(2002).
</item 27>

<item 28>
Luciano Comella
Luciano Francisco Comella (1751–1812) was a Spanish playwright. Author of more than two hundred plays, he was one of the most prolific dramatists of the late
eighteenth century.
</item 28>

<item 29>
Massimo Taccon
Massimo Taccon (born May 19, 1967) is an Italian painter, sculptor and writer who, during his 'Ismahel period' (1997–2002), signed his artworks with the
pseudonym ISMAHEL. He is the founder, thinker and theoretician of an art movement called Critical Meditavism ("Meditavismo Critico"), whose manifesto was posted
to blogspot.com in September 2010.
</item 29>

<item 30>
Ugo Cappellacci
Ugo Cappellacci, also known as The Auger ("it: Trivella)" (born 27 November 1960 in Cagliari, Italy) is an Italian Sardinian politician and member of the Forza
Italia (FI) political party. Cappellacci, a center-right, politician, was elected President of Sardinia in the 2009 regional election, held in February 2009,
with 51.9% of the vote, ousting the incumbent left-wing coalition led by Renato Soru, who garnered 42.89%. He took office as President on 27 February 2009. He
lost as incumbent to Francesco Pigliaru of the Democratic Party in the 2014 regional election.
</item 30>

<item 31>
Giovanni Battista Caviglia
Giovanni Battista Caviglia (1770 in Genoa – September 7, 1845 in Paris) was an explorer, navigator and Italian Egyptologist. He was one of the pioneers of
Egyptian archeology of his time. He was influential in the excavation of the Sphinx of Giza near Cairo.
</item 31>

<item 32>
Peter Agricola
Peter Agricola (June 29, 1525 – July 5 or 7, 1585) was a German Renaissance humanist, educator, classical scholar and theologian, diplomat and statesman,
disciple of Martin Luther, friend and collaborator of Philipp Melanchthon.
</item 32>

<item 33>
Francisco de Eliza
Francisco de Eliza y Reventa (1759 – February 19, 1825) was a Spanish naval officer, navigator, and explorer. He is remembered mainly for his work in the
Pacific Northwest. He was the commandant of the Spanish post in Nootka Sound on Vancouver Island, and led or dispatched several exploration voyages in the
region, including the Strait of Juan de Fuca and the Strait of Georgia.
</item 33>

<item 34>
Squinzano
Squinzano (Salentino: ) is a town and "comune" in the province of Lecce in the Apulia region of south-east Italy. It is the twelfth-most populous city in the
province of Lecce.
</item 34>

<item 35>
Lenny Montana
Lenny Montana (born Leonardo Passafaro; March 13, 1926 -- May 12, 1992) was an American actor who played the role of feared hitman Luca Brasi in The Godfather.
Prior to becoming an actor, he had a successful career as a professional wrestler as well as an enforcer for the Colombo family.
</item 35>

<item 36>
Giuseppe Pella
Giuseppe Pella (18 April 1902 – 31 May 1981) was an Italian Christian Democratic politician who served as the 31st Prime Minister of Italy from 1953 to 1954. He
was also President of the European Parliament from 1954 to 1956 after the death of Alcide De Gasperi. His economic and monetary policies in the ministry of
finance based Italian reconstruction solidly on the best liberal traditions of Western capitalism.
</item 36>

<item 37>
Silvio Vella
Silvio Vella (born 8 February 1967 in Toronto) was a professional footballer who played for Rabat Ajax and Hibernians as a defender. He is currently the head
coach of Rabat Ajax.
</item 37>

<item 38>
David Melgueiro
David Melgueiro (Porto, ? – Porto, 1673?) is supposed to have been a Portuguese navigator and explorer. He allegedly sailed across the Northeast Passage in 1660
by travelling from Japan to Portugal through the Arctic Ocean at a time when Portuguese vessels were banned from Japan.
</item 38>

<item 39>
Balbi Holy Conversation
Balbi Holy Conversation (, also known as Titian Madonna and Child with Sts Catherine and Dominic and a Donor) is an oil painting by the Italian late Renaissance
painter Titian, dated to around 1513, and now held at the Fondazione Magnani-Rocca in Traversetolo, near Parma, northern Italy.
</item 39>

<item 40>
Anton Julen
Anton Julen (20 February 1898 – August 1982) was a cross country skier from Zermatt, Switzerland who competed in military patrol at the first winter Olympics in
Chamonix in 1924. The Swiss team, which consisted of Alfred Aufdenblatten, Alfons Julen, Anton Julen and Denis Vaucher, finished first in the competition. He
was brother of Alfons Julen, and cousin of the Olympians Oswald Julen (Nordic combined) and Simon Julen (cross country skiing).
</item 40>

<item 41>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 41>

<item 42>
Balbina of Rome
Saint Balbina (), sometimes called Balbina of Rome and Balbina the Virgin is venerated as a virgin martyr and saint of the Roman Catholic Church.
</item 42>

<item 43>
Thomas Cavendish
Sir Thomas Cavendish (19 September 1560 – May 1592) was an English explorer and a privateer known as "The Navigator" because he was the first who deliberately
tried to emulate Sir Francis Drake and raid the Spanish towns and ships in the Pacific and return by circumnavigating the globe. While members of Magellan's,
Loaisa's, Drake's, and Loyola's expeditions had preceded Cavendish in circumnavigating the globe, it had not been their intent at the outset. His first trip and
successful circumnavigation made him rich from captured Spanish gold, silk and treasure from the Pacific and the Philippines. His richest prize was the captured
600 ton sailing ship the Manila Galleon "Santa Ana" (also called "Santa Anna"). He was knighted by Queen Elizabeth I of England after his return. He later set
out for a second raiding and circumnavigation trip but was not as fortunate and died at sea at the age of 31.
</item 43>

<item 44>
Giovanni Pisano
Born in Pisa, Giovanni Pisano was the son of the famous sculptor Nicola Pisano. He received his training in the workshop of his father and in 1265–1268 he
worked with his father on the pulpit in Siena Cathedral. His next major work with his father was the fountain "Fontana Maggiore" in Perugia (completed 1278).
Nicola Pisano is thought to have died either around 1278 or in 1284 when Giovanni took up residence in Siena. These first works were made in Nicola's style and
it is difficult to separate the contributions of the two artists. However the "Madonna with Child" can be attributed with certainty to Giovanni, showing a new
style with a certain familiarity between Mother and Child.
</item 44>

<item 45>
Giovanni Gioseffo dal Sole
Giovanni Gioseffo dal Sole (10 December 1654 – 22 July 1719) was an Italian painter and engraver from Bologna, active in the late-Baroque period. Upon the death
of Carlo Cignani, Gioseffo dal Sole became among the most prominent painters in Bologna, described as the "Guido Moderno".
</item 45>

<item 46>
Portugal
Portugal spearheaded European exploration of the world and the Age of Discovery. Prince Henry the Navigator, son of King João I, became the main sponsor and
patron of this endeavour. During this period, Portugal explored the Atlantic Ocean, discovering several Atlantic archipelagos like the Azores, Madeira, and Cape
Verde, explored the African coast, colonized selected areas of Africa, discovered an eastern route to India via the Cape of Good Hope, discovered Brazil,
explored the Indian Ocean, established trading routes throughout most of southern Asia, and sent the first direct European maritime trade and diplomatic
missions to China and Japan.
</item 46>

<item 47>
Vincenzo Lavarra
Vincenzo Lavarra (born January 27, 1954) is an Italian politician and a Member of the European Parliament. He is a member of the Democrats of the Left (DS),
which is a part of the Socialist Group in the European Parliament. Lavarra is a member of the Committee on Industry, Research and Energy and the delegation for
relations with the countries of Southeast Asia and the Association of Southeast Asian Nations. He is a substitute on the Committee on Agriculture and Rural
Development and the delegation for relations with the People's Republic of China.
</item 47>

<item 48>
Giovanni Sgro
Born in Seminara, Italy, Sgro emigrated to Australia in 1952. He was a painter and decorator. He was founding President of FILEF (Federation of Italian Migrant
</item 48>

<item 49>
Sebastian Cabot (explorer)
Sebastian Cabot (Italian and , ; , "Gaboto" or "Cabot"; 1474 – December 1557) was an Italian explorer, likely born in the Venetian Republic. He was the son of
Italian explorer John Cabot (Giovanni Caboto) and his Venetian wife Mattea.
</item 49>

<item 50>
Spice trade
The first country to attempt to circumnavigate Africa was Portugal, which had, since the early 15th century, begun to explore northern Africa under Henry the
Navigator. Emboldened by these early successes and eyeing a lucrative monopoly on a possible sea route to the Indies the Portuguese first crossed the Cape of
Good Hope in 1488 on an expedition led by Bartolomeu Dias. Just nine years later in 1497 on the orders of Manuel I of Portugal, four vessels under the command
of navigator Vasco da Gama rounded the Cape of Good Hope, continuing to the eastern coast of Africa to Malindi to sail across the Indian Ocean to Calicut, on
the Malabar Coast. in south India -- the capital of the local Zamorin rulers. The wealth of the Indies was now open for the Europeans to explore; the Portuguese
Empire was the earliest European seaborne empire to grow from the spice trade.
</item 50>

<item 51>
Michael Baldwin
Michael Baldwin is a fictional character from the CBS soap opera "The Young and the Restless". The role is portrayed by Christian LeBlanc, originally from
November 26, 1991 to July 7, 1993, and again since April 25, 1997.
</item 51>

<item 52>
Pedro Álvares Cabral
Pedro Álvares Cabral (European Portuguese: (ˈpeðɾu ˈaɫvɐr (ɨ) ʃ kɐˈβɾaɫ) or Brazilian Portuguese: (ˈpedɾu ˈawvaɾis kaˈbɾaw); c. 1467 or 1468 -- c. 1520) was a
Portuguese nobleman, military commander, navigator and explorer regarded as the European discoverer of Brazil. In 1500 Cabral conducted the first substantial
exploration of the northeast coast of South America and claimed it for Portugal. While details of Cabral's early life remain unclear, it is known that he came
from a minor noble family and received a good education. He was appointed to head an expedition to India in 1500, following Vasco da Gama's newly - opened route
around Africa. The undertaking had the aim of returning with valuable spices and of establishing trade relations in India -- bypassing the monopoly on the spice
trade then in the hands of Arab, Turkish and Italian merchants.
</item 52>

<item 53>
Giuseppe Veneziano
Following the designers Dolce and Gabbana spotting a Veneziano painting of Christ on the cross wearing a pair of their brand name underwear briefs in the Venice
Biennale they commissioned the artist to do a portrait of them with the Madonna portrayed as the likeness of the chanteuse and performer Madonna Ciccone and the
courtiers as two putti at her feet.
</item 53>

<item 54>
Giovanni Cifolelli
Giovanni Cifolelli was an Italian mandolin virtuoso and dramatic composer whose date and place of birth are unknown. In 1764 he made his appearance in Paris as
a mandolin virtuoso and was highly esteemed, both as a performer and teacher. He published his "Method for the mandolin" while residing in Paris, which met with
great success throughout France, being the most popular of its period.
</item 54>

<item 55>
Bartolini Salimbeni Annunciation
The Bartolini Salimbeni Annunciation (Italian: "Annunciazione Bartolini Salimbeni") is a painting by the Italian Gothic painter Lorenzo Monaco, completed just
before his death (1420–1424) and housed in the Bartolini Salimbeni Chapel of the church of Santa Trinita, Florence, Italy.
</item 55>

<item 56>
Italian Eritrea
Benito Mussolini's rise to power in Italy in 1922 brought profound changes to the colonial government in Eritrea. After "il Duce" declared the birth of Italian
Empire in May 1936, Italian Eritrea (enlarged with northern Ethiopia's regions) and Italian Somaliland were merged with the just conquered Ethiopia in the new
Italian East Africa ("Africa Orientale Italiana") administrative territory. This Fascist period was characterized by imperial expansion in the name of a "new
Roman Empire".
</item 56>

<item 57>
Pier Angelo Manzolli
Pier Angelo Manzolli was a name used for the author of the book "Zodiacus vitae", who is believed to be the Neapolitan poet Marcello Stellato, in Latin
Marcellus Palingenius Stellatus (born ca. 1500 - died in Cesena before 1551).
</item 57>

<item 58>
Luigi Romanelli
He wrote tens of librettos, most of them for operas to be performed at La Scala in Milan. In the same city he was professor of declamation at the conservatory.
</item 58>

<item 59>
Pedro Álvares Cabral
Although the previous expedition of Vasco da Gama to India, on its sea route, had recorded signs of land west of the southern Atlantic Ocean (in 1497), Cabral
is regarded as the first captain who ever touched four continents, leading the first expedition that united Europe, Africa, America, and Asia.
</item 59>

<item 60>
Willem Janszoon
On 18 November 1605, the Duyfken sailed from Bantam to the coast of western New Guinea. After that, Janszoon crossed the eastern end of the Arafura Sea into the
Gulf of Carpentaria, without being aware of the existence of Torres Strait. The Duyfken was actually in Torres Strait in February 1606, a few months before
Spanish explorer Luís Vaz de Torres sailed through it. On 26 February 1606, Janzoon made landfall at the Pennefather River on the western shore of Cape York in
Queensland, near what is now the town of Weipa. This is the first recorded European landfall on the Australian continent. Janszoon proceeded to chart some 320
km (200 mi) of the coastline, which he thought was a southerly extension of New Guinea.
</item 60>

<item 61>
Taddeo d'Este
Taddeo d'Este died suddenly while attempting to take Mozzanica on 21 June 1448. His state funeral was held in Brescia.
</item 61>

<item 62>
Lorenzo Baraldi
Lorenzo Baraldi studied at the faculty of set design of the "Istituto d'Arte Paolo Toschi" in Parma, Italy, and attended the set decoration classes of the
Accademia di Belle Arti di Brera in Milan. He taught set decoration at the Accademia di Belle Arti in Viterbo from 1993 to 1995, at the "Centro Sperimentale di
Cinematografia" from 1994 to 1995, at the "Accademia di Costume e Moda" in Rome from 1995 to 1998, at the "Associazione Scenografi Costumisti e Arredatori" from
1998 to 1999, at the "Istituto Europeo di Design" (I.E.D.) during the academic year 2005–2006, and in the Campus for arts student of the "Sannio Film Festival"
in the years 2008 and 2009. He made a series of lectures on scenography and scenotechnics at the "Istituto d'Arte Paolo Toschi" in Parma in winter 1996 and in
2000–2001.
</item 62>

<item 63>
Gianluca Bollini
Gianluca Bollini is a Sammarinese footballer who plays for Sporting NovaValmarecchia and the San Marino national football team. He was born March 24, 1980.
</item 63>

<item 64>
Gino Bartali
Gino Bartali (; 18 July 1914 – 5 May 2000), nicknamed Gino the Pious and (in Italy) Ginettaccio, was a champion road cyclist. He was the most renowned Italian
cyclist before the Second World War, having won the Giro d'Italia twice, in 1936 and 1937, and the Tour de France in 1938. After the war he added one more
victory in each event: the Giro d'Italia in 1946 and the Tour de France in 1948. His second and last Tour de France victory in 1948 gave him the largest gap
between victories in the race.
</item 64>

<item 65>
Francisco Bojado
Francisco Bojado (born May 11, 1983 in Guadalajara, Jalisco, Mexico) is a Mexican professional boxer in the Light Welterweight division and represented Mexico
at the 2000 Olympic Games. He's a former IBA Continental, WBC Youth World, and WBC Continental Americas Light Welterweight Champion. Francisco is also the
brother of amateur boxer, Angel Bojado.
</item 65>

<item 66>
Alessandro Zezzos
He sent to Paris in 1877-1878, the paintings: "Pigeons of St Mark", "El-Mazrama" (Mouchoir of the Sultan), "Los Saltimbanques", and "A venetian - A Daughter of
the People".
</item 66>

<item 67>
Antonio Squarcialupi
Antonio Squarcialupi (27 March 1416 – 6 July 1480) was an Italian organist and composer. He was the most famous organist in Italy in the mid-15th century.
</item 67>

<item 68>
Northwest Passage
The first recorded attempt to discover the Northwest Passage was the east - west voyage of John Cabot in 1497, sent by Henry VII in search of a direct route to
the Orient. In 1524, Charles V sent Estêvão Gomes to find a northern Atlantic passage to the Spice Islands. An English expedition was launched in 1576 by Martin
Frobisher, who took three trips west to what is now the Canadian Arctic in order to find the passage. Frobisher Bay, which he first charted, is named after him.
</item 68>

<item 69>
John Cabot
John Cabot (Italian: Giovanni Caboto; c. 1450 -- c. 1500) was a Venetian navigator and explorer whose 1497 discovery of the coast of North America under the
commission of Henry VII of England was the first European exploration of coastal North America since the Norse visits to Vinland in the eleventh century. To
mark the celebration of the 500th anniversary of Cabot's expedition, both the Canadian and British governments elected Cape Bonavista, Newfoundland, as
representing Cabot's first landing site. However, alternative locations have also been proposed.
</item 69>

<item 70>
Prospero Gallinari
Prospero Gallinari (1 January 1951 – 14 January 2013), also known as "Gallo" (i.e. "rooster"), was an Italian terrorist, a member of the Red Brigades (BR) in
the 1970s and 1980s.
</item 70>

<item 71>
Mortara, Lombardy
Mortara is a town and "comune" in the region of Lombardy, Italy. It lies between the Agogna and Terdoppio rivers, in the historical district known as Lomellina,
a rice-growing agricultural center. It received the honorary title of city with a royal decree in 1706.
</item 71>

<item 72>
Giuseppe Demachi
Giuseppe Demachi (9 June 1732 – 1791 or after) was a composer born in Alessandria, Italy. He served as a leading violinist in the city of his birth and later in
the city of Geneva with the Concerto di Ginevra of the Societé de Musique. He also served in the employ of one Count Sannazzaro in the 1760s and 1770s at Casale
Monferrato. Not much is known about his life or death. Other than the records of his birth in 1732, his next known appearance in history is in 1763 when he was
listed as playing in Alessandria's orchestra. After 1777 he again falls into obscurity until his last verifiable appearance during some concerts in London in
1791. The date of his death is not known, but is believed to have been shortly after his performances in London.
</item 72>

<item 73>
Vicente Yáñez Pinzón
Vicente Yáñez Pinzón (; Palos de la Frontera, Spain, c. 1462 – after 1514) was a Spanish navigator, explorer, and "conquistador", the younger of the Pinzón
brothers. Along with his older brother, Martín Alonso Pinzón ("c." 1441 – "c." 1493), who captained the "Pinta", he sailed with Christopher Columbus on the
first voyage to the New World, in 1492, as captain of the "Niña".
</item 73>

<item 74>
Piz d'Arbeola
Piz d'Arbeola (2,600 m) is a mountain of the Lepontine Alps, south of San Bernardino in the canton of Graubünden. It lies between the Val Calanca and the Val
Mesolcina, north of Piz Pian Grand.
</item 74>

<item 75>
Guido Maus
Guido Maus (born 5 November 1964, Malmedy) is a Belgian-born gallery owner, gallerist, curator, and long-time collector of contemporary art currently living and
working in Birmingham, Alabama.
</item 75>

<item 76>
Ambelau
Ambelau or Ambalau is a volcanic island in the Banda Sea within Maluku Islands of Indonesia. The island forms an administrative district () which is part of the
South Buru Regency () of Maluku province (), Indonesia. It has a land area of 201.7 km, and had a population of 6,846 at the 2010 Census. The administrative
center is Wailua, a settlement located at the south of the island. About half of the island's population is composed of indigenous Ambelau people who speak
Ambelau language; the other half are mostly immigrants from the nearby Maluku Islands and Java.
</item 76>

<item 77>
Fabio Mignanelli
Fabio Mignanelli was born in Siena ca. 1486, the son of Pietro Paolo Mignanelli and Onorata Saraceni. He attended the University of Siena, becoming a doctor of
both laws. He then became a professor of law at the University of Siena.
</item 77>

<item 78>
Milan Cabrnoch
Milan Cabrnoch (born 6 August 1962 in Čáslav) is a Czech physician and politician. He was a Member of the European Parliament with the Civic Democratic Party,
part of the European Conservatives and Reformists and sat on the European Parliament's Committee on Employment and Social Affairs.
</item 78>

<item 79>
Leonhard Seppala
Leonhard Seppala was born in the village of Skibotn in Storfjord municipality, Troms county, Norway. He was the oldest-born child of father Isak Isaksson
Seppälä (of Swedish descent) and Anne Henriksdatter (of Finnish Norwegian Kven descent). His father's family name is of Finnish origin. When Seppala was two
years old, his family moved within Troms county to nearby Skjervøy municipality on the island of Skjervøya. While in Skjervøy, his father worked as a blacksmith
and fisherman, building up a relatively large estate. Seppala initially followed in his father's footsteps as both a blacksmith and a fisherman. However, he
emigrated to Alaska during the Nome gold rush of the 1900s. His friend Jafet Lindeberg had returned from Alaska and convinced Seppala to come to work for his
mining company in Nome.
</item 79>

<item 80>
Justin Tuveri
Justin Tuveri (May 13, 1898 – October 5, 2007) was, at age 109, one of the last Italian veterans of the First World War and a French citizen at the time of his
death.
</item 80>

<item 81>
Livinus
The legend goes that Livinus was born from Irish nobility. Upon studies in England, where he visited Saint Augustine of Canterbury, he returned to Ireland. He
later went on a "peregrinatio Domini" and left Ireland for Ghent (Belgium) and Zeeland (Netherlands) where he preached. During one of his sermons, Livinus was
attacked in the village of Esse, near Geraardsbergen by a group of pagans who cut off his tongue and head.
</item 81>

<item 82>
Gaius Julius Priscus
Priscus was born in the Roman province of Syria, possibly in Damascus, son of a Julius Marinus a local Roman citizen, possibly of some importance. The name of
his mother is unknown, but his brother was Marcus Julius Philippus, later the Roman Emperor known as "Philip the Arab".
</item 82>

<item 83>
Apulia
It is bordered by the other Italian regions of Molise to the north, Campania to the west, and Basilicata to the southwest. Across the Adriatic and Ionian Seas,
it faces Albania, Bosnia-Herzegovina, Croatia, Greece, and Montenegro. Its capital city is Bari.
</item 83>

<item 84>
Simon Sabiani
Simon Sabiani (1888 in Casamaccioli, Corsica, France – 1956 in Barcelona, Spain) was a French businessman and politician. He served as a member of the Chamber
of Deputies from 1928 to 1936.
</item 84>

<item 85>
Mandolin
Antonio Vivaldi composed a mandolin concerto (Concerto in C major Op.3 6) and two concertos for two mandolins and orchestra. Wolfgang Amadeus Mozart placed it
in his 1787 work Don Giovanni and Beethoven created four variations of it. Antonio Maria Bononcini composed La conquista delle Spagne di Scipione Africano il
giovane in 1707 and George Frideric Handel composed Alexander Balus in 1748. Others include Giovani Battista Gervasio (Sonata in D major for Mandolin and Basso
Continuo), Giuseppe Giuliano (Sonata in D major for Mandolin and Basso Continuo), Emanuele Barbella (Sonata in D major for Mandolin and Basso Continuo),
Domenico Scarlatti (Sonata n.54 (K.89) in D minor for Mandolin and Basso Continuo), and Addiego Guerra (Sonata in G major for Mandolin and Basso Continuo).
</item 85>

<item 86>
Grimaldo Canella
Grimaldo Canella (d. c. 1184) was the youngest son of Otto Canella and Consul of Genoa in 1162, 1170, and 1184. He later served as an ambassador to the Holy
Roman Empire of Frederick Barbarossa.
</item 86>

<item 87>
Greeks
Notable Greek seafarers include people such as Pytheas of Marseilles, Scylax of Caryanda who sailed to Iberia and beyond, Nearchus, the 6th century merchant and
later monk Cosmas Indicopleustes (Cosmas who sailed to India) and the explorer of the Northwestern passage Juan de Fuca. In later times, the Romioi plied the
sea-lanes of the Mediterranean and controlled trade until an embargo imposed by the Roman Emperor on trade with the Caliphate opened the door for the later
Italian pre-eminence in trade.
</item 87>

<item 88>
Augusto Graziani
Augusto Graziani (4 May 1933 – 5 January 2014) was an Italian economist, Professor in Political Economy at University la Sapienza, most known for his
contribution to monetary economics in founding monetary circuit theory.
</item 88>

<item 89>
Egidio Calloni
Egidio Calloni (born 1 December 1952 in Busto Arsizio, Province of Varese) is an Italian former football striker, best known for his stint at A.C. Milan.
</item 89>

<item 90>
Alboin
Alboin was probably born in the 530s in Pannonia, the son of Audoin and his wife, Rodelinda. She may have been the niece of King Theodoric and betrothed to
Audoin through the mediation of Emperor Justinian. Like his father, Alboin was raised a pagan, although Audoin had at one point attempted to gain Byzantine
support against his neighbours by professing himself a Christian. Alboin took as his first wife the Christian Chlothsind, daughter of the Frankish King
Chlothar. This marriage, which took place soon after the death of the Frankish ruler Theudebald in 555, is thought to reflect Audoin's decision to distance
himself from the Byzantines, traditional allies of the Lombards, who had been lukewarm when it came to supporting Audoin against the Gepids. The new Frankish
alliance was important because of the Franks' known hostility to the Byzantine empire, providing the Lombards with more than one option.
</item 90>

<item 91>
Gabriel Paletta
Born in Argentina to parents of Italian descent, Paletta represented his birth nation at the under-20 level, participating in the 2005 FIFA World Youth
Championship in the Netherlands. He started all seven matches as Argentina won the title. In 2014, Paletta was called up to the Italy national team and made his
debut in a friendly against Spain. He represented Italy at the FIFA World Cup later that year.
</item 91>

<item 92>
Maria Landi
Maria Landi (15?? – 19 January 1599), was a consort of Monaco by marriage to Ercole Grimaldi, Lord of Monaco.
</item 92>

<item 93>
USS Balch (DD-363)
USS "Balch" (DD-363) was a "Porter"-class destroyer in the United States Navy. She is named for Admiral George Beall Balch.
</item 93>

<item 94>
Gregory La Cava
Gregory La Cava (March 10, 1892 – March 1, 1952) was an American film director of Italian descent best known for his films of the 1930s, including "My Man
Godfrey" and "Stage Door", which earned him nominations for Academy Award for Best Director.
</item 94>

<item 95>
Paolo Del Bianco
Born in Florence, Italy, Paolo Del Bianco graduated at the University of Florence in 1972 with a degree in architecture. In the period 1972–1975 he was
assistant professor at the Faculty of Architecture at the University of Florence. He then focused on building construction for the hotel industry. He designed
and built hotels and a conference center in Florence, later overseeing their management.
</item 95>

<item 96>
Francisco de Orellana
Francisco de Orellana (; 1511 – November 1546) was a Spanish explorer and conquistador. He completed the first known navigation of the entire length of the
Amazon River, which initially was named "Rio de Orellana." He also founded the city of Guayaquil in what is now Ecuador.
</item 96>

<item 97>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 97>

<item 98>
Marilou Berry
Marilou Berry is the daughter of filmmaker Josiane Balasko (née Balašković) and sculptor Philippe Berry (né Benguigui), and the niece of actor Richard Berry.
Her mother is of Croatian descent, whereas her father is of Maghrebi Jewish descent. Uninterested in school studies, she left high school and enrolled at the
Conservatoire de Paris.
</item 98>

<item 99>
Edward Alacampe
Edward Alacampe (1581 – 6 February 1646), an English Jesuit, became a member of the English College, Rome in 1605. Three years later he entered the Society of
Jesus; in 1614, he was at the new college in Liege. Afterwards, he held the office of procurator at Rome, and died in the house of probation at Ghent.
</item 99>

<item 100>
Sergio Furlan
Sergio Furlan (born 29 February 1940) is an Italian former sailor who competed in the 1964 Summer Olympics. Aged 24, he represented Italy in the Mixed Three
Person Keelboat where his team placed 6th.
</item 100>
=== END ITEM id=c2dc4dd8932fb36b ===

=== ITEM id=4ce90476be9290f4 ===
Gold sentences and facts:
Sentence 0: The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park. It was formerly published seven days a week and at one point had a circulation of 67,000 (a figure that included five zoned editions which no longer exist). The "Daily News" is distributed in red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces. As of April 7, 2009 the paper ceased to be published as "The Palo Alto Daily News" and was consolidated with other San Francisco Peninsula "Daily News" titles; it published five days a week, Tuesday through Saturday. Weekday editions were delivered to selected homes. While continuing to publish daily online, "The Daily News" cut its print edition back to three days a week in 2013, and one day a week in 2015.
  Fact 0.0: The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park.
  Fact 0.1: The Daily News was formerly published seven days a week.
  Fact 0.2: The Daily News at one point had a circulation of 67,000.
  Fact 0.3: The 67,000 circulation figure included five zoned editions which no longer exist.
  Fact 0.4: The Daily News is distributed in red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces.
  Fact 0.5: As of April 7, 2009, the paper ceased to be published as 'The Palo Alto Daily News'.
  Fact 0.6: As of April 7, 2009, the paper was consolidated with other San Francisco Peninsula 'Daily News' titles.
  Fact 0.7: After April 7, 2009, the paper published five days a week, Tuesday through Saturday.
  Fact 0.8: Weekday editions of the paper were delivered to selected homes.
  Fact 0.9: The Daily News continued to publish daily online.
  Fact 0.10: The Daily News cut its print edition back to three days a week in 2013.
  Fact 0.11: The Daily News cut its print edition back to one day a week in 2015.
Sentence 1: In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
  Fact 1.0: In December 2013, the Herald's parent company Media News Group merged to become Digital First Media.
  Fact 1.1: In the year after December 2013, the Herald underwent a 'reorganization plan'.
  Fact 1.2: The Herald's reorganization plan included a redesign of both the newspaper and website.
  Fact 1.3: The Herald's reorganization plan included the move of newspaper production out-of-area.
  Fact 1.4: The Herald's reorganization plan included a change in editor.

Retrieved items:
<item 1>
Nieuwsblad van het Noorden
The Nieuwsblad van het Noorden (; "Newspaper of the North") is a former regional daily newspaper from the city of Groningen in the Netherlands. It was published
from 1888 to 2002, when it was merged with the "Groninger Dagblad" and the "Drentse Courant" into the "Dagblad van het Noorden", which published its first
edition on 2 April 2002.
</item 1>

<item 2>
Ann Arbor, Michigan
The Ann Arbor News, owned by the Michigan-based Booth Newspapers chain, is the major daily newspaper serving Ann Arbor and the rest of Washtenaw County. The
newspaper ended its 174-year print run in 2009, due to economic difficulties. It was replaced by AnnArbor.com, but returned to a limited print publication under
its former name in 2013. Another Ann Arbor-based publication that has ceased production was the Ann Arbor Paper, a free monthly. Ann Arbor has been said to be
the first significant city to lose its only daily paper. The Ann Arbor Chronicle, an online newspaper, covered local news, including meetings of the library
board, county commission, and DDA until September 3, 2014.
</item 2>

<item 3>
The Monterey County Herald
In December, 2013, the Herald's parent company Media News Group merged to become Digital First Media. In the year to come, the paper underwent a "reorganization
plan" which included a redesign of both the newspaper and website, the move of newspaper production out-of-area, as well as a change in editor.
</item 3>

<item 4>
The Washington Post
The Washington Post is an American daily newspaper founded on December 6, 1877. It is the largest newspaper published in Washington, D.C., the capital city of
the United States, and has a particular emphasis on national politics. Its slogan is ``Democracy Dies in Darkness. ''Daily broadsheet editions are printed for
the District of Columbia, Maryland, and Virginia.
</item 4>

<item 5>
The Daily News (Palo Alto)
The Daily News, originally the Palo Alto Daily News, is a free newspaper owned by MediaNews Group and located in Menlo Park. It was formerly published seven
days a week and at one point had a circulation of 67,000 (a figure that included five zoned editions which no longer exist). The "Daily News" is distributed in
red newspaper racks and in stores, coffee shops, restaurants, schools and major workplaces. As of April 7, 2009 the paper ceased to be published as "The Palo
Alto Daily News" and was consolidated with other San Francisco Peninsula "Daily News" titles; it published five days a week, Tuesday through Saturday. Weekday
editions were delivered to selected homes. While continuing to publish daily online, "The Daily News" cut its print edition back to three days a week in 2013,
and one day a week in 2015.
</item 5>

<item 6>
Haarlems Dagblad
The Haarlems Dagblad is a regional newspaper in Haarlem, Netherlands. It makes claim to being the newspaper with the oldest publishing history in the world,
even if this claim is based on its (forced) merger with another title.
</item 6>

<item 7>
Inland Valley Daily Bulletin
Donrey Media formed the paper in 1990 by merging the "Progress Bulletin" of Pomona with "The Daily Report" of Ontario. Donrey had owned both papers since 1967.
It is now owned by Digital First Media, who took control of the paper from Donrey in 1999.
</item 7>

<item 8>
Richmond, Virginia
The Richmond Times-Dispatch, the local daily newspaper in Richmond with a Sunday circulation of 120,000, is owned by BH Media, a subsidiary of Warren Buffett's
Berkshire Hathaway company. Style Weekly is a standard weekly publication covering popular culture, arts, and entertainment, owned by Landmark Communications.
RVA Magazine is the city's only independent art music and culture publication, was once monthly, but is now issued quarterly. The Richmond Free Press and the
Voice cover the news from an African-American perspective.
</item 8>

<item 9>
Daily Reporter (Greenfield, Indiana)
The Daily Reporter is an American daily newspaper published Mondays through Saturdays in Greenfield, Indiana. It is owned by Home News Enterprises.
</item 9>

<item 10>
The Sun (United Kingdom)
Murdoch has responded to some of the arguments against the newspaper by saying that critics are "snobs" who want to "impose their tastes on everyone else",
while MacKenzie claims the same critics are people who, if they ever had a "popular idea", would have to "go and lie down in a dark room for half an hour". Both
have pointed to the huge commercial success of the Sun in this period and its establishment as Britain's top-selling newspaper, claiming that they are "giving
the public what they want". This conclusion is disputed by critics. John Pilger has said that a late-1970s edition of the Daily Mirror, which replaced the usual
celebrity and domestic political news items with an entire issue devoted to his own front-line reporting of the genocide in Pol Pot's Cambodia, not only outsold
The Sun on the day it was issued but became the only edition of the Daily Mirror to ever sell every single copy issued throughout the country, something never
achieved by The Sun.
</item 10>
=== END ITEM id=4ce90476be9290f4 ===
