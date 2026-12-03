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

=== ITEM id=1c082b66b4861a03 ===
Gold sentences and facts:
Sentence 0: Portrait of a Lady, also known as La Schiavona (the woman from Dalmatia), is a 1510–12 portrait by Titian of an unknown woman.
  Fact 0.0: Portrait of a Lady is also known as La Schiavona.
  Fact 0.1: La Schiavona means the woman from Dalmatia.
  Fact 0.2: Portrait of a Lady is a 1510–12 portrait by Titian.
  Fact 0.3: Portrait of a Lady depicts an unknown woman.
Sentence 1: The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned a second version in 1567 for the basilica at El Escorial.
  Fact 1.0: The Martyrdom of Saint Lawrence is a 1558 painting by Titian.
  Fact 1.1: The Martyrdom of Saint Lawrence is now in the church of I Gesuiti in Venice.
  Fact 1.2: The Martyrdom of Saint Lawrence impressed Philip II of Spain.
  Fact 1.3: Philip II of Spain commissioned a second version of The Martyrdom of Saint Lawrence.
  Fact 1.4: The second version was commissioned in 1567.
  Fact 1.5: The second version was commissioned for the basilica at El Escorial.
Sentence 2: Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a return train ticket to Venice.[citation needed]
  Fact 2.0: Pope Pius XII died on 9 October 1958.
  Fact 2.1: Roncalli watched the live funeral of Pope Pius XII.
  Fact 2.2: Roncalli watched the live funeral on 11 October, his last full day in Venice.
  Fact 2.3: Roncalli's journal was specifically concerned with the funeral.
  Fact 2.4: Roncalli's journal was specifically concerned with the abused state of the late pontiff's corpse.
  Fact 2.5: Roncalli left Venice for the conclave in Rome.
  Fact 2.6: Roncalli was well aware that he was papabile.
  Fact 2.7: Roncalli was elected after eleven ballots.
  Fact 2.8: Roncalli was elected to succeed the late Pius XII.
  Fact 2.9: Roncalli's election came as no surprise to him.
  Fact 2.10: Roncalli arrived at the Vatican with a return train ticket to Venice.

Retrieved items:
<item 1>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 1>

<item 2>
Rondanini Pietà
The Rondanini Pietà is a marble sculpture that Michelangelo worked on from 1552 until the last days of his life, in 1564. Several sources indicate that there
were actually three versions, with this one being the last. The name Rondanini refers to the fact that the sculpture stood for centuries in the courtyard at the
Palazzo Rondanini in Rome. Certain sources point out that biographer Giorgio Vasari had referred to this Pietà in 1550, suggesting that the first version may
already have been underway at that time. The work is now in the Museum of Rondanini Pietà of Sforza Castle in Milan.
</item 2>

<item 3>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 3>

<item 4>
Sacro Cuore di Cristo Re
Sacro Cuore di Cristo Re is a Roman Catholic church (minor basilica) in Rome, designed between the 1920s and 1930s by Marcello Piacentini.
</item 4>

<item 5>
Roncalli High School (Indiana)
Roncalli High School is a Catholic high school located in Indianapolis, Indiana. It is located on the south side of Indianapolis and run by the Roman Catholic
Archdiocese of Indianapolis. Roncalli is named for Pope John XXIII, Angelo Giuseppe Roncalli.
</item 5>

<item 6>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 6>

<item 7>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 7>

<item 8>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 8>

<item 9>
The Vision of Constantine (Bernini)
The Vision of Constantine is an equestrian sculpture by the Italian artist Gian Lorenzo Bernini, located in the Scala Regia by St. Peter's Basilica in Vatican
City. Originally commissioned as a free standing work of art within St. Peter's itself, the sculpture was finally unveiled in 1670 as an integral part of the
Scala Regia - Bernini's redesigned stairway between St. Peter's Basilica and the Vatican Palace. Unlike other large works by Bernini, art historians have
suggested that this work was almost entirely undertaken by him - no other sculptors have been recorded as receiving payment. Bernini's overall fee was 7,000
Roman scudi.
</item 9>

<item 10>
Luigi Romanelli
He wrote tens of librettos, most of them for operas to be performed at La Scala in Milan. In the same city he was professor of declamation at the conservatory.
</item 10>
=== END ITEM id=1c082b66b4861a03 ===

=== ITEM id=c595d322b5a56ff7 ===
Gold sentences and facts:
Sentence 0: Winyah Bay is a coastal estuary that is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River in Georgetown County, in eastern South Carolina. Its name comes from the Winyaw, who used to inhabit the region during the eighteenth century. The historic port city of Georgetown is located on the bay, and the bay generally serves as the terminating point for the Grand Strand.
  Fact 0.0: Winyah Bay is a coastal estuary.
  Fact 0.1: Winyah Bay is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River.
  Fact 0.2: Winyah Bay is in Georgetown County, in eastern South Carolina.
  Fact 0.3: The name Winyah Bay comes from the Winyaw.
  Fact 0.4: The Winyaw used to inhabit the region during the eighteenth century.
  Fact 0.5: The historic port city of Georgetown is located on Winyah Bay.
  Fact 0.6: Winyah Bay generally serves as the terminating point for the Grand Strand.
Sentence 1: El Valle is a stratovolcano in central Panama and is the easternmost volcano along the Central American Volcanic Arc which has been formed by the subduction of the Nazca Plate below Central America. Some time prior to 200,000 years ago, the volcano underwent a huge eruption event that caused the top of the volcano to collapse into the empty magma chamber below forming a large caldera. Several lava domes have developed inside the caldera since the collapse—forming Cerro Pajita, Cerro Gaital and Cerro Caracoral peaks. Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama. But radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
  Fact 1.0: El Valle is a stratovolcano in central Panama.
  Fact 1.1: El Valle is the easternmost volcano along the Central American Volcanic Arc.
  Fact 1.2: The Central American Volcanic Arc has been formed by the subduction of the Nazca Plate below Central America.
  Fact 1.3: Some time prior to 200,000 years ago, El Valle underwent a huge eruption event.
  Fact 1.4: In that eruption, the top of El Valle collapsed into the empty magma chamber below, forming a large caldera.
  Fact 1.5: Several lava domes have developed inside the El Valle caldera since the collapse.
  Fact 1.6: The lava domes inside the El Valle caldera form Cerro Pajita, Cerro Gaital and Cerro Caracoral peaks.
  Fact 1.7: Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama.
  Fact 1.8: Radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
Sentence 2: By the late nineteenth century, technological advances and commercial pressure allowed construction to begin in earnest. Noted canal engineer Ferdinand de Lesseps led an initial attempt by France to build a sea - level canal. Beset by cost overruns due to the severe underestimation of the difficulties in excavating the rugged Panama land, heavy personnel losses in Panama due to tropical diseases, and political corruption in France surrounding the financing of the massive project, the project succeeded in only partially completing the canal.
  Fact 2.0: By the late nineteenth century, technological advances and commercial pressure allowed construction to begin in earnest.
  Fact 2.1: Noted canal engineer Ferdinand de Lesseps led an initial attempt by France to build a sea-level canal.
  Fact 2.2: The France-led canal project was beset by cost overruns.
  Fact 2.3: The cost overruns were due to the severe underestimation of the difficulties in excavating the rugged Panama land.
  Fact 2.4: The France-led canal project suffered heavy personnel losses in Panama due to tropical diseases.
  Fact 2.5: The France-led canal project was affected by political corruption in France surrounding the financing of the massive project.
  Fact 2.6: The France-led canal project succeeded in only partially completing the canal.
Sentence 3: Hobcaw Barony is a tract on a peninsula called Waccamaw Neck between the Winyah Bay and the Atlantic Ocean in Georgetown County, South Carolina. Much of Hobcaw Barony is south of US Highway 17. The land was purchased by the investor, philanthropist, presidential advisor, and South Carolina native Bernard M. Baruch between 1905 and 1907 for a winter hunting retreat. Later, his eldest child, Belle W. Baruch, began purchasing the property from her father beginning in 1936. By 1956, Belle owned Hobcaw Barony entirely. Upon her death in 1964, the property was transferred to the Belle W. Baruch Foundation for a nature and research preserve. The property includes more than 37 historic buildings and structures representative of the eras of both 18th & 19th century rice cultivation and 20th century winter retreats. Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.
  Fact 3.0: Hobcaw Barony is a tract on a peninsula called Waccamaw Neck.
  Fact 3.1: Hobcaw Barony lies between the Winyah Bay and the Atlantic Ocean in Georgetown County, South Carolina.
  Fact 3.2: Much of Hobcaw Barony is south of US Highway 17.
  Fact 3.3: The land of Hobcaw Barony was purchased by Bernard M. Baruch between 1905 and 1907 for a winter hunting retreat.
  Fact 3.4: Bernard M. Baruch is an investor, philanthropist, presidential advisor, and South Carolina native.
  Fact 3.5: Belle W. Baruch is the eldest child of Bernard M. Baruch.
  Fact 3.6: Belle W. Baruch began purchasing Hobcaw Barony from her father beginning in 1936.
  Fact 3.7: By 1956, Belle W. Baruch owned Hobcaw Barony entirely.
  Fact 3.8: Upon the death of Belle W. Baruch in 1964, Hobcaw Barony was transferred to the Belle W. Baruch Foundation for a nature and research preserve.
  Fact 3.9: Hobcaw Barony includes more than 37 historic buildings and structures.
  Fact 3.10: The historic buildings and structures of Hobcaw Barony represent the eras of both 18th & 19th century rice cultivation and 20th century winter retreats.
  Fact 3.11: Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.

Retrieved items:
<item 1>
Panama Canal Zone
Roosevelt was angered by the Colombians' actions, especially when the Colombian Senate made a counteroffer that was more financially advantageous to Colombia. A
Frenchman who had worked on his nation's canal efforts, Philippe Bunau - Varilla, represented Panamanian insurgents; he met with Roosevelt and with Secretary of
State John Hay, who saw to it that his principals received covert support. When the revolution came in November 1903, the United States intervened to protect
the rebels, who succeeded in taking over the province, declaring it independent as the Republic of Panama. Bunau - Varilla was initially the Panamanian
representative in the United States, though he was about to be displaced by actual Panamanians, and hastily negotiated a treaty, giving the United States a zone
20 miles (32 km) wide and full authority to pass laws to govern that zone. The Panama Canal Zone (Canal Zone, or Zone) excluded Panama City and Colón, but
included four offshore islands, and permitted the United States to add to the zone any additional lands needed to carry on canal operations.
</item 1>

<item 2>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf's basin is roughly oval and is approximately 810 nautical
miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida Straits
between the U.S. and Cuba, and with the Caribbean (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and Cuba. With the
narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km (615,000 sq mi).
Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion Imperial gallons,
660 quadrillion US gallons, 2.5 million km or 600,000 cu mi).
</item 2>

<item 3>
Northwest Passage
For centuries, European explorers sought a navigable passage as a possible trade route to Asia. An ice - bound northern route was discovered in 1850 by the
Irish explorer Robert McClure; it was through a more southerly opening in an area explored by the Scotsman John Rae in 1854 that Norwegian Roald Amundsen made
the first complete passage in 1903 -- 1906. Until 2009, the Arctic pack ice prevented regular marine shipping throughout most of the year. Arctic sea ice
decline has rendered the waterways more navigable for ice navigation.
</item 3>

<item 4>
Winyah Bay
Winyah Bay is a coastal estuary that is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River in Georgetown County, in
eastern South Carolina. Its name comes from the Winyaw, who used to inhabit the region during the eighteenth century. The historic port city of Georgetown is
located on the bay, and the bay generally serves as the terminating point for the Grand Strand.
</item 4>

<item 5>
Dolores River
The Dolores River is a tributary of the Colorado River, approximately long, in the U.S. states of Colorado and Utah. The river drains a rugged and arid region
of the Colorado Plateau west of the San Juan Mountains. Its name derives from the Spanish "El Rio de Nuestra Señora de Dolores", River of Our Lady of Sorrows.
The river was explored and possibly named by Juan Maria Antonio Rivera during a 1765 expedition from Santa Fe.
</item 5>

<item 6>
Pedro Álvares Cabral
Although the previous expedition of Vasco da Gama to India, on its sea route, had recorded signs of land west of the southern Atlantic Ocean (in 1497), Cabral
is regarded as the first captain who ever touched four continents, leading the first expedition that united Europe, Africa, America, and Asia.
</item 6>

<item 7>
Battle of Manila Bay
The Battle of Manila Bay took place on 1 May 1898, during the Spanish -- American War. The American Asiatic Squadron under Commodore George Dewey engaged and
destroyed the Spanish Pacific Squadron under Contraalmirante (Rear admiral) Patricio Montojo. The battle took place in Manila Bay in the Philippines, and was
the first major engagement of the Spanish -- American War. The battle was one of the most decisive naval battles in history and marked the end of the Spanish
colonial period in Philippine history.
</item 7>

<item 8>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 8>

<item 9>
Francisco de Orellana
Francisco de Orellana (; 1511 – November 1546) was a Spanish explorer and conquistador. He completed the first known navigation of the entire length of the
Amazon River, which initially was named "Rio de Orellana." He also founded the city of Guayaquil in what is now Ecuador.
</item 9>

<item 10>
Imperialism
One key figure in the plans for what would come to be known as American Empire, was a geographer named Isiah Bowman. Bowman was the director of the American
Geographical Society in 1914. Three years later in 1917, he was appointed to then President Woodrow Wilson's inquiry in 1917. The inquiry was the idea of
President Wilson and the American delegation from the Paris Peace Conference. The point of this inquiry was to build a premise that would allow for U.S
authorship of a 'new world' which was to be characterized by geographical order. As a result of his role in the inquiry, Isiah Bowman would come to be known as
Wilson's geographer.
</item 10>

<item 11>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 11>

<item 12>
Mississippi River
The Mississippi River has the world's fourth - largest drainage basin (``watershed ''or`` catchment''). The basin covers more than 1,245,000 square miles
(3,220,000 km), including all or parts of 31 U.S. states and two Canadian provinces. The drainage basin empties into the Gulf of Mexico, part of the Atlantic
Ocean. The total catchment of the Mississippi River covers nearly 40% of the landmass of the continental United States. The highest point within the watershed
is also the highest point of the Rocky Mountains, Mount Elbert at 14,440 feet (4,400 m).
</item 12>

<item 13>
Moche River
The Moche River is one of the rivers of the Pacific Ocean slope, located in the northern coast of Peru, in La Libertad Region. On both sides of this river is
the milenary Moche Valley. The Moche river goes through east to west the metropolitan area of Trujillo and its mouth is located in the Pacific Ocean in the
limits of Moche and Victor Larco both towns of Trujillo city.
</item 13>

<item 14>
51st state
Other less likely contenders are Guam and the United States Virgin Islands, both of which are unincorporated organized territories of the United States. Also,
the Northern Mariana Islands and American Samoa, an unorganized, unincorporated territory, could both attempt to gain statehood. Some proposals call for the
Virgin Islands to be admitted with Puerto Rico as one state (often known as the proposed "Commonwealth of Prusvi", for Puerto Rico/U.S. Virgin Islands, or as
"Puerto Virgo"), and for the amalgamation of U.S. territories or former territories in the Pacific Ocean, in the manner of the "Greater Hawaii" concept of the
1960s. Guam and the Northern Mariana Islands would be admitted as one state, along with Palau, the Federated States of Micronesia, and the Marshall Islands
(although these latter three entities are now separate sovereign nations, which have Compact of Free Association relationships with the United States).
</item 14>

<item 15>
El Valle (volcano)
El Valle is a stratovolcano in central Panama and is the easternmost volcano along the Central American Volcanic Arc which has been formed by the subduction of
the Nazca Plate below Central America. Some time prior to 200,000 years ago, the volcano underwent a huge eruption event that caused the top of the volcano to
collapse into the empty magma chamber below forming a large caldera. Several lava domes have developed inside the caldera since the collapse—forming Cerro
Pajita, Cerro Gaital and Cerro Caracoral peaks. Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama. But
radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
</item 15>

<item 16>
Isla Palenque
Isla Palenque is located off the western Pacific shore of Panama, near the border of Costa Rica, in the Gulf of Chiriquí. Isla Boca Brava is just to the north,
connected to Isla Palenque by a tombolo. The island is approximately , with of coastline and over of beaches. Most of the island is covered with mature tropical
forest; other ecosystems on the island include mangroves, lagoons, and littoral forest.
</item 16>

<item 17>
Willem Janszoon
On 18 November 1605, the Duyfken sailed from Bantam to the coast of western New Guinea. After that, Janszoon crossed the eastern end of the Arafura Sea into the
Gulf of Carpentaria, without being aware of the existence of Torres Strait. The Duyfken was actually in Torres Strait in February 1606, a few months before
Spanish explorer Luís Vaz de Torres sailed through it. On 26 February 1606, Janzoon made landfall at the Pennefather River on the western shore of Cape York in
Queensland, near what is now the town of Weipa. This is the first recorded European landfall on the Australian continent. Janszoon proceeded to chart some 320
km (200 mi) of the coastline, which he thought was a southerly extension of New Guinea.
</item 17>

<item 18>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 18>

<item 19>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 19>

<item 20>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 20>

<item 21>
Pambula River
Pambula River rises in timbered highlands near the locality of Lochiel and flows generally east, flowing through Pambula Lake, before reaching its mouth into
the Tasman Sea of the South Pacific Ocean near the locality of Pambula Beach. The river descends over its course.
</item 21>

<item 22>
Vicente Yáñez Pinzón
Vicente Yáñez Pinzón (; Palos de la Frontera, Spain, c. 1462 – after 1514) was a Spanish navigator, explorer, and "conquistador", the younger of the Pinzón
brothers. Along with his older brother, Martín Alonso Pinzón ("c." 1441 – "c." 1493), who captained the "Pinta", he sailed with Christopher Columbus on the
first voyage to the New World, in 1492, as captain of the "Niña".
</item 22>

<item 23>
Francisco de Eliza
Francisco de Eliza y Reventa (1759 – February 19, 1825) was a Spanish naval officer, navigator, and explorer. He is remembered mainly for his work in the
Pacific Northwest. He was the commandant of the Spanish post in Nootka Sound on Vancouver Island, and led or dispatched several exploration voyages in the
region, including the Strait of Juan de Fuca and the Strait of Georgia.
</item 23>

<item 24>
David Melgueiro
David Melgueiro (Porto, ? – Porto, 1673?) is supposed to have been a Portuguese navigator and explorer. He allegedly sailed across the Northeast Passage in 1660
by travelling from Japan to Portugal through the Arctic Ocean at a time when Portuguese vessels were banned from Japan.
</item 24>

<item 25>
Poe Dam
Poe Dam is a concrete gravity hydroelectric diversion dam on the North Fork Feather River, about north of Lake Oroville in Butte County, California in the
United States. Completed in 1959, the dam is the lowermost component of the Pacific Gas and Electric Company's Feather River Canyon Power Project, a system of
10 hydroelectric stations along the North Fork. The dam is high and long, with water flows controlled by four radial gates.
</item 25>

<item 26>
Opening of the North Atlantic Ocean
Rocks from the North Atlantic Igneous Province have been found in Greenland, the Irminger Basin, Faroe Islands, Vøring Plateau (off Norway), Faroe - Shetland
Basin, Hebrides, Outer Moray Firth and Denmark. The supercontinent known as Pangea existed during the late Paleozoic and early Mesozoic eras and began to rift
around 200 million years ago. Pangea had three major phases of breakup. The first major phase began in the Early - Middle Jurassic, taking place between North
America and Africa. The second major phase of breakup began in the Early Cretaceous. The South Atlantic Ocean opened around 140 million years ago as Africa
separated from South America, and about the same time, India separated from Antarctica and Australia, forming the central Indian Ocean. The final major phase of
breakup occurred in the early Cenozoic, as Laurentia separated from Eurasia. As the two plates broke free from each other, the Atlantic Ocean continued to
expand.
</item 26>

<item 27>
Valdes Peninsula
The coastline is inhabited by marine mammals, like sea lions, elephant seals and fur seals. Southern right whales can be found in Golfo Nuevo and Golfo San
José, protected bodies of water located between the peninsula and the Patagonian mainland. These baleen whales come here between May and December, for mating
and giving birth, because the water in the gulf is quieter and warmer than in the open sea. Orcas can be found off the coast, in the open sea off the peninsula.
In this area, they are known to beach themselves on shore to capture sea lions and elephant seals.
</item 27>

<item 28>
Crescent City, California
Crescent City (Chetco-Tolowa: "Taa-’at-dvn", Yurok: "Kohpey", Wiyot: "Daluwagh" ) is the county seat of, and only incorporated city in, Del Norte County,
California. Named for the crescent-shaped stretch of sandy beach south of the city, Crescent City had a total population of 7,643 in the 2010 census, up from
4,006 in the 2000 census. The population includes inmates at Pelican Bay State Prison, also within the city limits, and the former census-designated place
Crescent City North annexed to the city. The city is also the site of the Redwood National Park headquarters, as well as the historic Battery Point Light. Due
to the richness of the local Pacific Ocean waters and the related catch, and ease of access, Crescent City Harbor serves as home port for numerous commercial
fishing vessels.
</item 28>

<item 29>
The Pacific Century
The Pacific Century was a 1992 PBS Emmy Award winning ten-part documentary series narrated by Peter Coyote about the rise of the Pacific Rim economies. Alex
Gibney was the writer for the series, and Frank Gibney, his father, wrote the companion trade book, "The Pacific Century: America and Asia in a Changing World".
The companion college textbook, "Pacific Century: The Emergence of Modern Pacific Asia," was written and edited by E. Mark Borthwick. The series was a
co-production of the Pacific Basin Institute and KCTS-TV in Seattle. Principle funding was provided by the Annenberg Foundation.
</item 29>

<item 30>
Willamette River
The Willamette River ( ) is a major tributary of the Columbia River, accounting for 12 to 15 percent of the Columbia's flow. The Willamette's main stem is long,
lying entirely in northwestern Oregon in the United States. Flowing northward between the Oregon Coast Range and the Cascade Range, the river and its
tributaries form the Willamette Valley, a basin that contains two-thirds of Oregon's population, including the state capital, Salem, and the state's largest
city, Portland, which surrounds the Willamette's mouth at the Columbia.
</item 30>

<item 31>
San Francisco
San Francisco is located on the West Coast of the United States at the north end of the San Francisco Peninsula and includes significant stretches of the
Pacific Ocean and San Francisco Bay within its boundaries. Several picturesque islands—Alcatraz, Treasure Island and the adjacent Yerba Buena Island, and small
portions of Alameda Island, Red Rock Island, and Angel Island—are part of the city. Also included are the uninhabited Farallon Islands, offshore in the Pacific
Ocean. The mainland within the city limits roughly forms a "seven-by-seven-mile square", a common local colloquialism referring to the city's shape, though its
total area, including water, is nearly .
</item 31>

<item 32>
Panama Canal Zone
The Panamanians were minded to disavow the treaty, but Bunau - Varilla told the new government that if Panama did not agree, the United States would withdraw
its protection and make the best terms it could with Colombia. The Panamanians agreed, even adding a provision to the new constitution, at US request, allowing
the larger nation to intervene to preserve public order.
</item 32>

<item 33>
History of the Panama Canal
By the late nineteenth century, technological advances and commercial pressure allowed construction to begin in earnest. Noted canal engineer Ferdinand de
Lesseps led an initial attempt by France to build a sea - level canal. Beset by cost overruns due to the severe underestimation of the difficulties in
excavating the rugged Panama land, heavy personnel losses in Panama due to tropical diseases, and political corruption in France surrounding the financing of
the massive project, the project succeeded in only partially completing the canal.
</item 33>

<item 34>
Elliott Bay
Elliott Bay is a part of the Central Basin region of Puget Sound in the U.S. state of Washington that extends southeastward between West Point in the north and
Alki Point in the south. Seattle was founded on this body of water in the 1850s and has since grown to encompass it completely. The waterway it provides to the
Pacific Ocean has served as a key element of the city's economy, enabling the Port of Seattle to become one of the busiest ports in the United States.
</item 34>

<item 35>
Patuxent River
The Patuxent River is a tributary of the Chesapeake Bay in the state of Maryland. There are three main river drainages for central Maryland: the Potomac River
to the west passing through Washington, D.C., the Patapsco River to the northeast passing through Baltimore, and the Patuxent River between the two. The
Patuxent watershed had a rapidly growing population of 590,769 in 2000. It is the largest and longest river entirely within Maryland, and its watershed is the
largest completely within the state.
</item 35>

<item 36>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 36>

<item 37>
Columbia Bar
The Columbia Bar, also frequently called the Columbia River Bar, is a system of bars and shoals at the mouth of the Columbia River spanning the U.S. states of
Oregon and Washington. The bar is about 3 miles (5 km) wide and 6 miles (10 km) long.
</item 37>

<item 38>
Northwest Passage
The first recorded attempt to discover the Northwest Passage was the east - west voyage of John Cabot in 1497, sent by Henry VII in search of a direct route to
the Orient. In 1524, Charles V sent Estêvão Gomes to find a northern Atlantic passage to the Spice Islands. An English expedition was launched in 1576 by Martin
Frobisher, who took three trips west to what is now the Canadian Arctic in order to find the passage. Frobisher Bay, which he first charted, is named after him.
</item 38>

<item 39>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is long, and its largest tributary is the Snake River. Its drainage basin is roughly the size of France and extends
into seven US states and a Canadian province. The fourth-largest river in the United States by volume, the Columbia has the greatest flow of any North American
river entering the Pacific.
</item 39>

<item 40>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is 1,243 miles (2,000 km) long, and its largest tributary is the Snake River. Its drainage basin is roughly the size
of France and extends into seven US states and a Canadian province. The fourth - largest river in the United States by volume, the Columbia has the greatest
flow of any North American river entering the Pacific.
</item 40>

<item 41>
Gulf of Mexico
The Gulf of Mexico (Spanish: Golfo de México) is an ocean basin and a marginal sea of the Atlantic Ocean,  largely surrounded by the North American continent.
It is bounded on the northeast, north and northwest by the Gulf Coast of the United States, on the southwest and south by Mexico, and on the southeast by Cuba.
The U.S. states of Texas, Louisiana, Mississippi, Alabama, and Florida border the Gulf on the north, which are often referred to as the "Third Coast", in
comparison with the U.S. Atlantic and Pacific coasts.
</item 41>

<item 42>
Puerto Rico Trench
The Puerto Rico Trench is located on the boundary between the Caribbean Sea and the Atlantic Ocean. The oceanic trench is associated with a complex transition
between the Lesser Antilles subduction zone to the south and the major transform fault zone or plate boundary, which extends west between Cuba and Hispaniola
through the Cayman Trench to the coast of Central America. The trench is 800 kilometres (497 mi) long and has a maximum depth of 8,648 metres (28,373 ft) or
5.373 miles at Milwaukee Deep, which is the deepest point in the Atlantic Ocean and the deepest point not in the Pacific Ocean.
</item 42>

<item 43>
Perdido River
Perdido River, historically Rio Perdido (1763), is a river in the U.S. states of Alabama and Florida; the Perdido, a designated Outstanding Florida Waters
river, forms part of the boundary between the two states along nearly its entire length and drains into the Gulf of Mexico. During the early 19th century it
played a central role in a series of rotating boundary changes and disputes among France, Spain, Great Britain, and the United States.
</item 43>

<item 44>
Potomac River
The Potomac River (/ pəˈtoʊmək / (listen)) is located along the mid-Atlantic Ocean coast of the United States and flows into the Chesapeake Bay. The river (main
stem and North Branch) is approximately 405 miles (652 km) long, with a drainage area of about 14,700 square miles (38,000 km). In terms of area, this makes the
Potomac River the fourth largest river along the Atlantic coast of the United States and the 21st largest in the United States. Over 5 million people live
within the Potomac watershed.
</item 44>

<item 45>
East Lake (Oregon)
East Lake is one of the twin lakes that occupy part of the Newberry Crater or caldera in Central Oregon, United States. It is located in the Deschutes National
Forest near the city of La Pine. The caldera was formed over 500,000 years ago from volcanic eruptions. East Lake's water comes from snow melt, rain fall, and
hot springs only. The average depth is , at the deepest point, and covers . East Lake is about higher in elevation and is to the east of its twin, Paulina Lake.
</item 45>

<item 46>
Pedro Álvares Cabral
His fleet of 13 ships sailed far into the western Atlantic Ocean, perhaps intentionally, where he made landfall on what he initially assumed to be a large
island. As the new land was within the Portuguese sphere according to the Treaty of Tordesillas, Cabral claimed it for the Portuguese Crown. He explored the
coast, realizing that the large land mass was probably a continent, and dispatched a ship to notify King Manuel I of the new territory. The continent was South
America, and the land he had claimed for Portugal later came to be known as Brazil. The fleet reprovisioned and then turned eastward to resume the journey to
India.
</item 46>

<item 47>
Eureka Marsh
Eureka Marsh ("previously known as Palco Marsh") is an area adjacent to Humboldt Bay on the coast of the Pacific Ocean in Humboldt County, California.
</item 47>

<item 48>
Pennell Coast
Pennell Coast is that portion of the coast of Antarctica between Cape Williams and Cape Adare. To the west of Cape Williams lies Oates Coast, and to the east
and south of Cape Adare lies Borchgrevink Coast. Named by New Zealand Antarctic Place-Names Committee (NZ-APC) in 1961 after Lieutenant Harry Pennell, Royal
Navy, commander of the Terra Nova, the expedition ship of the British Antarctic Expedition, 1910-13. Pennell engaged in oceanographic work in the Ross Sea
during this period. In February 1911 he sailed along this coast in exploration and an endeavor to land the Northern Party led by Lieutenant Victor Campbell.
</item 48>

<item 49>
Tijuana River
The Arroyo de las Palmas, the main tributary of the Tijuana River, flows out of the mountains to the east into the reservoir behind the Abelardo L. Rodríguez
Dam. Downstream from the Rodríguez Dam, water flows through Tijuana in a concrete channel to the international border; there it continues west through the
Tijuana River Valley for a distance of about nine miles to the estuary and then to the Pacific Ocean.
</item 49>

<item 50>
Bridge of the Gods (land bridge)
The Bridge of the Gods was a natural dam created by the Bonneville Slide, a major landslide that dammed the Columbia River near present-day Cascade Locks,
Oregon in the Pacific Northwest of the United States. The river eventually breached the bridge and washed much of it away, but the event is remembered in local
legends of the Native Americans as the "Bridge of the Gods".
</item 50>
=== END ITEM id=c595d322b5a56ff7 ===
