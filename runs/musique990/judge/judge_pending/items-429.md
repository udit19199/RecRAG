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

=== ITEM id=aceeb67ea9fe5981 ===
Gold sentences and facts:
Sentence 0: Hobcaw Barony is a tract on a peninsula called Waccamaw Neck between the Winyah Bay and the Atlantic Ocean in Georgetown County, South Carolina. Much of Hobcaw Barony is south of US Highway 17. The land was purchased by the investor, philanthropist, presidential advisor, and South Carolina native Bernard M. Baruch between 1905 and 1907 for a winter hunting retreat. Later, his eldest child, Belle W. Baruch, began purchasing the property from her father beginning in 1936. By 1956, Belle owned Hobcaw Barony entirely. Upon her death in 1964, the property was transferred to the Belle W. Baruch Foundation for a nature and research preserve. The property includes more than 37 historic buildings and structures representative of the eras of both 18th & 19th century rice cultivation and 20th century winter retreats. Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.
  Fact 0.0: Hobcaw Barony is a tract on a peninsula called Waccamaw Neck.
  Fact 0.1: Hobcaw Barony lies between Winyah Bay and the Atlantic Ocean.
  Fact 0.2: Hobcaw Barony is in Georgetown County, South Carolina.
  Fact 0.3: Much of Hobcaw Barony is south of US Highway 17.
  Fact 0.4: Bernard M. Baruch, an investor, philanthropist, presidential advisor, and South Carolina native, purchased the land between 1905 and 1907 for a winter hunting retreat.
  Fact 0.5: Belle W. Baruch, the eldest child of Bernard M. Baruch, began purchasing the property from her father beginning in 1936.
  Fact 0.6: By 1956, Belle W. Baruch owned Hobcaw Barony entirely.
  Fact 0.7: Upon Belle W. Baruch's death in 1964, the property was transferred to the Belle W. Baruch Foundation for a nature and research preserve.
  Fact 0.8: Hobcaw Barony includes more than 37 historic buildings and structures.
  Fact 0.9: The historic buildings and structures represent the eras of 18th and 19th century rice cultivation and 20th century winter retreats.
  Fact 0.10: Hobcaw Barony was named to the National Register of Historic Places on November 2, 1994.
Sentence 1: Winyah Bay is a coastal estuary that is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River in Georgetown County, in eastern South Carolina. Its name comes from the Winyaw, who used to inhabit the region during the eighteenth century. The historic port city of Georgetown is located on the bay, and the bay generally serves as the terminating point for the Grand Strand.
  Fact 1.0: Winyah Bay is a coastal estuary.
  Fact 1.1: Winyah Bay is the confluence of the Waccamaw River, the Pee Dee River, the Black River, and the Sampit River.
  Fact 1.2: Winyah Bay is in Georgetown County, in eastern South Carolina.
  Fact 1.3: The name Winyah comes from the Winyaw, who used to inhabit the region during the eighteenth century.
  Fact 1.4: The historic port city of Georgetown is located on Winyah Bay.
  Fact 1.5: Winyah Bay generally serves as the terminating point for the Grand Strand.
Sentence 2: El Valle is a stratovolcano in central Panama and is the easternmost volcano along the Central American Volcanic Arc which has been formed by the subduction of the Nazca Plate below Central America. Some time prior to 200,000 years ago, the volcano underwent a huge eruption event that caused the top of the volcano to collapse into the empty magma chamber below forming a large caldera. Several lava domes have developed inside the caldera since the collapse—forming Cerro Pajita, Cerro Gaital and Cerro Caracoral peaks. Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama. But radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
  Fact 2.0: El Valle is a stratovolcano in central Panama.
  Fact 2.1: El Valle is the easternmost volcano along the Central American Volcanic Arc.
  Fact 2.2: The Central American Volcanic Arc has been formed by the subduction of the Nazca Plate below Central America.
  Fact 2.3: Some time prior to 200,000 years ago, El Valle underwent a huge eruption event.
  Fact 2.4: In that eruption, the top of El Valle collapsed into the empty magma chamber below, forming a large caldera.
  Fact 2.5: Several lava domes have developed inside the El Valle caldera since the collapse.
  Fact 2.6: The lava domes form Cerro Pajita, Cerro Gaital and Cerro Caracoral peaks.
  Fact 2.7: Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama.
  Fact 2.8: Radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
Sentence 3: By the late nineteenth century, technological advances and commercial pressure allowed construction to begin in earnest. Noted canal engineer Ferdinand de Lesseps led an initial attempt by France to build a sea - level canal. Beset by cost overruns due to the severe underestimation of the difficulties in excavating the rugged Panama land, heavy personnel losses in Panama due to tropical diseases, and political corruption in France surrounding the financing of the massive project, the project succeeded in only partially completing the canal.
  Fact 3.0: By the late nineteenth century, technological advances and commercial pressure allowed construction to begin in earnest.
  Fact 3.1: Noted canal engineer Ferdinand de Lesseps led an initial attempt by France to build a sea-level canal.
  Fact 3.2: The France-led canal project was beset by cost overruns.
  Fact 3.3: The cost overruns were due to the severe underestimation of the difficulties in excavating the rugged Panama land.
  Fact 3.4: The project suffered heavy personnel losses in Panama due to tropical diseases.
  Fact 3.5: The project suffered political corruption in France surrounding the financing of the massive project.
  Fact 3.6: The project succeeded in only partially completing the canal.

Retrieved items:
<item 1>
Lumaco
Lumaco is a town and commune in Malleco Province in the Araucanía Region of Chile. Its name in Mapudungun means "water of "luma"". Lumaco is located to
northeast of Temuco and from Angol. It shares a boundary to the north with the communes of Purén and Los Sauces, to the east with Traiguén and Galvarino, to the
south with Cholchol and Carahue in Cautin Province, and the west with Tirúa and Contulmo in the Arauco Province of the Biobío Region.
</item 1>

<item 2>
Cedar Bayou
Cedar Bayou is a salt water channel on the Texas coast that separates San Jose Island from Matagorda Island. The pass serves as a water exchange between the
Gulf of Mexico and the San Antonio, Matagorda and Aransas Bay systems.
</item 2>

<item 3>
El Salvador
El Salvador lies in the isthmus of Central America between latitudes 13 ° and 15 ° N, and longitudes 87 ° and 91 ° W. It stretches 270 km (168 mi) from west -
northwest to east - southeast and 142 km (88 mi) north to south, with a total area of 21,041 km (8,124 sq mi). As the smallest country in continental America,
El Salvador is affectionately called Pulgarcito de America (the ``Tom Thumb of the Americas ''). The highest point in El Salvador is Cerro El Pital, at 2,730
metres (8,957 ft), on the border with Honduras.
</item 3>

<item 4>
Humaya River
The Humaya River is a river in the state of Sinaloa, Mexico, that connects to the Tamazula River in the city of Culiacán to form the Culiacán River. The source
of the river is the Sierra Madre Occidental mountains. The water flows from the north of the city. The water then flows to the Pacific Ocean.
</item 4>

<item 5>
Padus Vallis
Padus Vallis is a valley in the Memnonia quadrangle on Mars that empties into the Medusa Fossae Formation. It is located at 4.6° S and 150.1° W. It is 46.0 km
long and was named for the classical name for modern Po Valley in Italy. Padus Vallis is one of many valleys that empty into the Medusae Fossae Formation.
</item 5>

<item 6>
Tijuana River
The Arroyo de las Palmas, the main tributary of the Tijuana River, flows out of the mountains to the east into the reservoir behind the Abelardo L. Rodríguez
Dam. Downstream from the Rodríguez Dam, water flows through Tijuana in a concrete channel to the international border; there it continues west through the
Tijuana River Valley for a distance of about nine miles to the estuary and then to the Pacific Ocean.
</item 6>

<item 7>
Imperial Valley
The Imperial Valley extends southward for 50 miles (80 km) from the southern end of the Salton Sea into Mexico. Part of a trough stretching from the Coachella
Valley to the Gulf of California, it is almost entirely below sea level -- 235 feet (72 m) below at the edge of the Salton Sea. Its hot desert climate is
characterized by daily temperature extremes. It was once part of the Gulf of California, from which it was cut off by the dam - like deposits of the Colorado
River Delta Fan as it carved out the Grand Canyon. Bordered by sand dunes and barren mountains, it was uninhabited until 1901, when the Imperial Canal was
opened and diverted Colorado River water into the valley through Mexico. Flood - waters in 1905 -- 07 destroyed the irrigation channels and created the Salton
Sea now filled by the New River and irrigation run - off. The rivers in the southern part of the Salton Sea river basin flow south to north.
</item 7>

<item 8>
Gulf of Mexico
The Gulf of Mexico (Spanish: Golfo de México) is an ocean basin and a marginal sea of the Atlantic Ocean,  largely surrounded by the North American continent.
It is bounded on the northeast, north and northwest by the Gulf Coast of the United States, on the southwest and south by Mexico, and on the southeast by Cuba.
The U.S. states of Texas, Louisiana, Mississippi, Alabama, and Florida border the Gulf on the north, which are often referred to as the "Third Coast", in
comparison with the U.S. Atlantic and Pacific coasts.
</item 8>

<item 9>
Olive
Olives are not native to the Americas. Spanish colonists brought the olive to the New World, where its cultivation prospered in present - day Peru and Chile.
The first seedlings from Spain were planted in Lima by Antonio de Rivera in 1560. Olive tree cultivation quickly spread along the valleys of South America's dry
Pacific coast where the climate was similar to the Mediterranean. Spanish missionaries established the tree in the 18th century in California. It was first
cultivated at Mission San Diego de Alcalá in 1769 or later around 1795. Orchards were started at other missions, but in 1838, an inspection found only two olive
orchards in California. Cultivation for oil gradually became a highly successful commercial venture from the 1860s onward. In Japan, the first successful
planting of olive trees happened in 1908 on Shodo Island, which became the cradle of olive cultivation. An estimated 865 million olive trees are in the world
today (as of 2005), and the vast majority of these are found in Mediterranean countries, with traditionally marginal areas accounting for no more than 25% of
olive - planted area and 10% of oil production.
</item 9>

<item 10>
Mexico City
The city grew as the population did, coming up against the lake's waters. As the depth of the lake water fluctuated, Mexico City was subject to periodic
flooding. A major labor draft, the desagüe, compelled thousands of Indians over the colonial period to work on infrastructure to prevent flooding. Floods were
not only an inconvenience but also a health hazard, since during flood periods human waste polluted the city's streets. By draining the area, the mosquito
population dropped as did the frequency of the diseases they spread. However, draining the wetlands also changed the habitat for fish and birds and the areas
accessible for Indian cultivation close to the capital.
</item 10>

<item 11>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is 1,243 miles (2,000 km) long, and its largest tributary is the Snake River. Its drainage basin is roughly the size
of France and extends into seven US states and a Canadian province. The fourth - largest river in the United States by volume, the Columbia has the greatest
flow of any North American river entering the Pacific.
</item 11>

<item 12>
Francisco de Eliza
Francisco de Eliza y Reventa (1759 – February 19, 1825) was a Spanish naval officer, navigator, and explorer. He is remembered mainly for his work in the
Pacific Northwest. He was the commandant of the Spanish post in Nootka Sound on Vancouver Island, and led or dispatched several exploration voyages in the
region, including the Strait of Juan de Fuca and the Strait of Georgia.
</item 12>

<item 13>
South Channel
South Channel is a small channel in the United States located in Massachusetts Bay near Boston, Massachusetts. It runs alongside Devils Back and Aldridge Ledge
from northeast of Ram Head to the western coast of Commissioners Ledge.
</item 13>

<item 14>
History of the west coast of North America
Explorers flying the flag of Spain reached the New World beginning in 1492 with the discovery of America by Christopher Columbus. Spanish expeditions colonized
and explored vast areas in North and South America following the grants of the Pope (contained in the 1493 papal bull Inter caetera) and rights contained in the
1494 Treaty of Tordesillas and 1529 Treaty of Zaragoza. These formal acts gave Spain the exclusive rights to colonize the entire Western Hemisphere (excluding
eastern Brazil), including all of the west coast of North America. The first European expedition to actually reach the west coast was led by the Spaniard Vasco
Núñez de Balboa, who reached the Pacific coast of Panama in 1513. In an act of enduring historical importance, Balboa claimed the Pacific Ocean for the Spanish
Crown, as well as all adjoining land and islands. This act gave Spain exclusive sovereignty and navigation rights over the entire west coast of North America.
</item 14>

<item 15>
Fortore
The river rises from the slopes of Monte Altieri, which reaches above sea level. The Fortore, on the Adriatic side of the Apennines, collects the waters of four
small streams about from San Bartolomeo in Galdo. From there it runs in a northerly direction through a narrow and twisting valley between Daunian Mountains.
After , near Castelvetere in Val Fortore, it exits from the province of Benevento. In its lower course it forms the border between the provinces of Campobasso
and Foggia. The Fortore flows into the Adriatic Sea not far from Lake Lesina.
</item 15>

<item 16>
El Valle del Espíritu Santo
El Valle del Espíritu Santo is a village near Porlamar, in the Nueva Esparta state of Venezuela. Founded as the capital of the island in 1529, El Valle del
Espíritu Santo is just north of Porlamar. It is the birth town of Santiago Mariño and his sister, Concepción Mariño, as well as where the patron of the island,
the Virgin of El Valle appeared. In the village there is a has a pink-and-white church (see below) honoring the Virgen del Valle. Visitors go to the village all
year-round, but especially on her feast day in early September.
</item 16>

<item 17>
Karakum Desert
The desert is crossed by the second largest irrigation canal in the world, the Karakum Canal, which brings water from the Amu Darya to southern regions of the
desert. Construction on the canal was started in 1954 and completed in 1958. It is 1,375 km in length, and carries 13-20 km³ of water annually. Leakages from
the canal have created lakes and ponds along the canal and the rise in groundwater has caused widespread soil salination.
</item 17>

<item 18>
Indigenous peoples of the Americas
The territory of modern-day Mexico was home to numerous indigenous civilizations prior to the arrival of the Spanish conquistadores: The Olmecs, who flourished
from between 1200 BCE to about 400 BCE in the coastal regions of the Gulf of Mexico; the Zapotecs and the Mixtecs, who held sway in the mountains of Oaxaca and
the Isthmus of Tehuantepec; the Maya in the Yucatan (and into neighbouring areas of contemporary Central America); the Purépecha in present-day Michoacán and
surrounding areas, and the Aztecs/Mexica, who, from their central capital at Tenochtitlan, dominated much of the centre and south of the country (and the
non-Aztec inhabitants of those areas) when Hernán Cortés first landed at Veracruz.
</item 18>

<item 19>
Colorado River (Texas)
Its drainage basin and some of its usually dry tributaries extend into New Mexico. It flows generally southeast from Dawson County through Ballinger, Marble
Falls, Austin, Bastrop, Smithville, La Grange, Columbus, Wharton, and Bay City before emptying into the Gulf of Mexico at Matagorda Bay.
</item 19>

<item 20>
Panama Canal Zone
The Panamanians were minded to disavow the treaty, but Bunau - Varilla told the new government that if Panama did not agree, the United States would withdraw
its protection and make the best terms it could with Colombia. The Panamanians agreed, even adding a provision to the new constitution, at US request, allowing
the larger nation to intervene to preserve public order.
</item 20>

<item 21>
Reconquista River
The Reconquista River (Spanish, Río Reconquista) is a small river in the province of Buenos Aires, Argentina. Together with the Riachuelo, it is one of the most
contaminated watercourses in the country.
</item 21>

<item 22>
Francisco de Orellana
Francisco de Orellana (; 1511 – November 1546) was a Spanish explorer and conquistador. He completed the first known navigation of the entire length of the
Amazon River, which initially was named "Rio de Orellana." He also founded the city of Guayaquil in what is now Ecuador.
</item 22>

<item 23>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 23>

<item 24>
Columbia River
The Columbia River is the largest river in the Pacific Northwest region of North America. The river rises in the Rocky Mountains of British Columbia, Canada. It
flows northwest and then south into the US state of Washington, then turns west to form most of the border between Washington and the state of Oregon before
emptying into the Pacific Ocean. The river is long, and its largest tributary is the Snake River. Its drainage basin is roughly the size of France and extends
into seven US states and a Canadian province. The fourth-largest river in the United States by volume, the Columbia has the greatest flow of any North American
river entering the Pacific.
</item 24>

<item 25>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf's basin is roughly oval and is approximately 810 nautical
miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida Straits
between the U.S. and Cuba, and with the Caribbean (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and Cuba. With the
narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km (615,000 sq mi).
Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion Imperial gallons,
660 quadrillion US gallons, 2.5 million km or 600,000 cu mi).
</item 25>

<item 26>
El Valle (volcano)
El Valle is a stratovolcano in central Panama and is the easternmost volcano along the Central American Volcanic Arc which has been formed by the subduction of
the Nazca Plate below Central America. Some time prior to 200,000 years ago, the volcano underwent a huge eruption event that caused the top of the volcano to
collapse into the empty magma chamber below forming a large caldera. Several lava domes have developed inside the caldera since the collapse—forming Cerro
Pajita, Cerro Gaital and Cerro Caracoral peaks. Prior to research in the early 1990s, it was thought that no active volcanism existed within Panama. But
radioactive dates from El Valle show that the volcano last erupted as recently as 200,000 years ago.
</item 26>

<item 27>
Moche River
The Moche River is one of the rivers of the Pacific Ocean slope, located in the northern coast of Peru, in La Libertad Region. On both sides of this river is
the milenary Moche Valley. The Moche river goes through east to west the metropolitan area of Trujillo and its mouth is located in the Pacific Ocean in the
limits of Moche and Victor Larco both towns of Trujillo city.
</item 27>

<item 28>
Valles Marineris
Valles Marineris (Latin for "Mariner Valleys", named after the "Mariner 9" Mars orbiter of 1971–72 which discovered it) is a system of canyons that runs along
the Martian surface east of the Tharsis region. At more than long, wide and up to deep, Valles Marineris is one of the largest canyons of the Solar System,
surpassed in length only by the rift valleys of Earth.
</item 28>

<item 29>
History of the Panama Canal
By the late nineteenth century, technological advances and commercial pressure allowed construction to begin in earnest. Noted canal engineer Ferdinand de
Lesseps led an initial attempt by France to build a sea - level canal. Beset by cost overruns due to the severe underestimation of the difficulties in
excavating the rugged Panama land, heavy personnel losses in Panama due to tropical diseases, and political corruption in France surrounding the financing of
the massive project, the project succeeded in only partially completing the canal.
</item 29>

<item 30>
Pasaje
Pasaje is a small town in the lowlands of the El Oro Province, Ecuador. Pasaje is the seat of the Pasaje Canton. It is located on the border of the Jubones
River.
</item 30>

<item 31>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 31>

<item 32>
Colorado Territory
A group of Cherokee crossed the South Platte and Cache la Poudre River valleys on their way to California in 1848 during the California Gold Rush. They reported
finding trace amounts of gold in the South Platte and its tributaries as they passed along the mountains. In the south, in the San Luis Valley, early Mexican
families established themselves in large land grants (later contested by the U.S.) from the Mexican government.
</item 32>

<item 33>
History of Mexico City
At its height, just before the Spanish arrived, Tenochtitlan was the center of the vast Aztec Empire, stretching from the Atlantic to Pacific coasts and south
towards the Yucatán Peninsula and Oaxaca. With a vast income of tribute, Tenochtitlan grew to become one of the largest and richest urban areas in the world at
that time. The city had services and infrastructure that was unheard of in the rest of the world: potable water brought in by aqueducts, drainage systems and
wide, paved streets. Their markets boasted of products from nearly every part of Mesoamerica.
</item 33>

<item 34>
Salamá
Salamá is a city in Guatemala. It is the capital of the department of Baja Verapaz and it is situated at 940 m above sea level. The municipality of Salamá, for
which the city of Salamá serves as the administrative centre, covers a total surface area of 776 km² and contains 40,000 people.
</item 34>

<item 35>
San Diego
Stockton and Kearny went on to recover Los Angeles and force the capitulation of Alta California with the "Treaty of Cahuenga" on January 13, 1847. As a result
of the Mexican–American War of 1846–48, the territory of Alta California, including San Diego, was ceded to the United States by Mexico, under the terms of the
Treaty of Guadalupe Hidalgo in 1848. The Mexican negotiators of that treaty tried to retain San Diego as part of Mexico, but the Americans insisted that San
Diego was "for every commercial purpose of nearly equal importance to us with that of San Francisco," and the Mexican-American border was eventually established
to be one league south of the southernmost point of San Diego Bay, so as to include the entire bay within the United States.
</item 35>

<item 36>
Santiago Dam
Santiago Dam (also known as Santiago Creek Dam) is an earth/rockfill dam across Santiago Creek in Orange County, in the U.S. state of California, forming Irvine
Lake. The earth dam and its reservoir serve for flood control and recreational purposes. It lies upstream (southeast) from the city of Orange and north of
Irvine. Irvine Lake is the largest body of fresh water entirely in Orange County.
</item 36>

<item 37>
Puerto Rico Trench
The Puerto Rico Trench is located on the boundary between the Caribbean Sea and the Atlantic Ocean. The oceanic trench is associated with a complex transition
between the Lesser Antilles subduction zone to the south and the major transform fault zone or plate boundary, which extends west between Cuba and Hispaniola
through the Cayman Trench to the coast of Central America. The trench is 800 kilometres (497 mi) long and has a maximum depth of 8,648 metres (28,373 ft) or
5.373 miles at Milwaukee Deep, which is the deepest point in the Atlantic Ocean and the deepest point not in the Pacific Ocean.
</item 37>

<item 38>
Isla Palenque
Isla Palenque is located off the western Pacific shore of Panama, near the border of Costa Rica, in the Gulf of Chiriquí. Isla Boca Brava is just to the north,
connected to Isla Palenque by a tombolo. The island is approximately , with of coastline and over of beaches. Most of the island is covered with mature tropical
forest; other ecosystems on the island include mangroves, lagoons, and littoral forest.
</item 38>

<item 39>
Miramar, Tamaulipas
Miramar is a city near the southeastern tip of the state of Tamaulipas in Mexico. It is the largest city in the municipality of Altamira and third largest of
the Tampico Metropolitan Area. The city had a 2010 census population of 118,614, the seventh-largest community in the state, having passed Río Bravo since the
previous census.
</item 39>

<item 40>
Vicente Yáñez Pinzón
Vicente Yáñez Pinzón (; Palos de la Frontera, Spain, c. 1462 – after 1514) was a Spanish navigator, explorer, and "conquistador", the younger of the Pinzón
brothers. Along with his older brother, Martín Alonso Pinzón ("c." 1441 – "c." 1493), who captained the "Pinta", he sailed with Christopher Columbus on the
first voyage to the New World, in 1492, as captain of the "Niña".
</item 40>

<item 41>
Elliott Bay
Elliott Bay is a part of the Central Basin region of Puget Sound in the U.S. state of Washington that extends southeastward between West Point in the north and
Alki Point in the south. Seattle was founded on this body of water in the 1850s and has since grown to encompass it completely. The waterway it provides to the
Pacific Ocean has served as a key element of the city's economy, enabling the Port of Seattle to become one of the busiest ports in the United States.
</item 41>

<item 42>
Congo River
The sources of the Congo are in the highlands and mountains of the East African Rift, as well as Lake Tanganyika and Lake Mweru, which feed the Lualaba River,
which then becomes the Congo below Boyoma Falls. The Chambeshi River in Zambia is generally taken as the source of the Congo in line with the accepted practice
worldwide of using the longest tributary, as with the Nile River.
</item 42>

<item 43>
Panama Canal Zone
Roosevelt was angered by the Colombians' actions, especially when the Colombian Senate made a counteroffer that was more financially advantageous to Colombia. A
Frenchman who had worked on his nation's canal efforts, Philippe Bunau - Varilla, represented Panamanian insurgents; he met with Roosevelt and with Secretary of
State John Hay, who saw to it that his principals received covert support. When the revolution came in November 1903, the United States intervened to protect
the rebels, who succeeded in taking over the province, declaring it independent as the Republic of Panama. Bunau - Varilla was initially the Panamanian
representative in the United States, though he was about to be displaced by actual Panamanians, and hastily negotiated a treaty, giving the United States a zone
20 miles (32 km) wide and full authority to pass laws to govern that zone. The Panama Canal Zone (Canal Zone, or Zone) excluded Panama City and Colón, but
included four offshore islands, and permitted the United States to add to the zone any additional lands needed to carry on canal operations.
</item 43>

<item 44>
Valdes Peninsula
The coastline is inhabited by marine mammals, like sea lions, elephant seals and fur seals. Southern right whales can be found in Golfo Nuevo and Golfo San
José, protected bodies of water located between the peninsula and the Patagonian mainland. These baleen whales come here between May and December, for mating
and giving birth, because the water in the gulf is quieter and warmer than in the open sea. Orcas can be found off the coast, in the open sea off the peninsula.
In this area, they are known to beach themselves on shore to capture sea lions and elephant seals.
</item 44>

<item 45>
Gulf of Mexico
The Gulf of Mexico formed approximately 300 million years ago as a result of plate tectonics. The Gulf of Mexico basin is roughly oval and is approximately 810
nautical miles (1,500 km; 930 mi) wide and floored by sedimentary rocks and recent sediments. It is connected to part of the Atlantic Ocean through the Florida
Straits between the U.S. and Cuba, and with the Caribbean Sea (with which it forms the American Mediterranean Sea) via the Yucatán Channel between Mexico and
Cuba. With the narrow connection to the Atlantic, the Gulf experiences very small tidal ranges. The size of the Gulf basin is approximately 1.6 million km
(615,000 sq mi). Almost half of the basin is shallow continental shelf waters. The basin contains a volume of roughly 2,500 quadrillion liters (550 quadrillion
Imperial gallons, 660 quadrillion US gallons, 2.5 million km or 600,000 cu mi). The Gulf of Mexico is one of the most important offshore petroleum production
regions in the world, comprising one - sixth of the United States' total production.
</item 45>

<item 46>
San Juan, Puerto Rico
San Juan is located along the north - eastern coast of Puerto Rico. It lies south of the Atlantic Ocean; north of Caguas and Trujillo Alto; east of and
Guaynabo; and west of Carolina. The city occupies an area of 76.93 square miles (199.2 km), of which, 29.11 square miles (75.4 km) (37.83%) is water. San Juan's
main water bodies are San Juan Bay and two natural lagoons, the Condado and San José.
</item 46>

<item 47>
Cả River
The Cả River (Laotian: Nam Khan, Vietnamese: Sông Cả or better known as sông Lam or Lam River wikt:蓝) is a river in mainland Southeast Asia. It originates in
the Loi Mountains of Laos, crossing Laos's Xiangkhouang Province, Vietnam's Nghệ An and Hà Tĩnh provinces and empties into the Gulf of Tonkin, on the North
Central Coast of Vietnam, after a 512 km journey. The Cả River zone is classified as 300 km by the Vietnam Geographical Survey. The Bến Thủy bridge, crossing
into Bến Thủy, Vinh, crosses the Cả River on its Cửa Hội estuary.
</item 47>

<item 48>
Dolores River
The Dolores River is a tributary of the Colorado River, approximately long, in the U.S. states of Colorado and Utah. The river drains a rugged and arid region
of the Colorado Plateau west of the San Juan Mountains. Its name derives from the Spanish "El Rio de Nuestra Señora de Dolores", River of Our Lady of Sorrows.
The river was explored and possibly named by Juan Maria Antonio Rivera during a 1765 expedition from Santa Fe.
</item 48>

<item 49>
Yucatán Peninsula
The Yucatán Peninsula (Spanish: Península de Yucatán), in southeastern Mexico, separates the Caribbean Sea from the Gulf of Mexico, with the northern coastline
on the Yucatán Channel. The peninsula lies east of the Isthmus of Tehuantepec, a northwestern geographic partition separating the region of Central America from
the rest of North America.
</item 49>

<item 50>
Sarangani Bay
Sarangani Bay is a bay located on the southern tip of Mindanao in the Philippines. It opens up to the Celebes Sea on the Pacific Ocean. General Santos City, one
of the Philippines most important cities and ports, is located at the head of the bay, making the bay one of the busiest and often the sight of shipping
accidents. The province of Sarangani, created in 1992, is named after the bay.
</item 50>
=== END ITEM id=aceeb67ea9fe5981 ===

=== ITEM id=36fd2aa54be0fb92 ===
Gold sentences and facts:
Sentence 0: WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
  Fact 0.0: WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States
  Fact 0.1: WDXQ is currently owned by John Timms, through licensee Central Georgia Radio LLC
  Fact 0.2: WDXQ's programming is duplicated by FM translator W244CL
  Fact 0.3: FM translator W244CL operates at 96.7 MHz
Sentence 1: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually, with headquarters in Atlanta, Michigan. The event is currently the first Rally America National Rally Championship event of the season. Currently the event is organized into three distinct rallies: the national championship event covering both days of rallying, and two regional rally events each covering one of the two days. Competitors may be entered in any or all of these events simultaneously.
  Fact 1.0: Sno*Drift is a rally racing event held in Montmorency County, Michigan, annually
  Fact 1.1: Sno*Drift has headquarters in Atlanta, Michigan
  Fact 1.2: Sno*Drift is currently the first Rally America National Rally Championship event of the season
  Fact 1.3: Sno*Drift is currently organized into three distinct rallies
  Fact 1.4: The national championship event covers both days of rallying
  Fact 1.5: Sno*Drift includes two regional rally events, each covering one of the two days
  Fact 1.6: Competitors may be entered in any or all of these events simultaneously
Sentence 2: The largest municipality by population in Georgia is Atlanta with 420,003 residents, and the smallest municipality by population is Edge Hill with 24 residents. The largest municipality by land area is Augusta, a consolidated city - county, which spans 302.47 sq mi (783.4 km), while Edge Hill and Santa Claus are tied for the smallest at 0.18 sq mi (0.47 km) each.
  Fact 2.0: The largest municipality by population in Georgia is Atlanta with 420,003 residents
  Fact 2.1: The smallest municipality by population in Georgia is Edge Hill with 24 residents
  Fact 2.2: The largest municipality by land area in Georgia is Augusta, a consolidated city-county
  Fact 2.3: Augusta spans 302.47 sq mi (783.4 km)
  Fact 2.4: Edge Hill and Santa Claus are tied for the smallest municipality by land area
  Fact 2.5: Edge Hill and Santa Claus each span 0.18 sq mi (0.47 km)
Sentence 3: Alpena Power Company is a public utility company that provides electricity to most of Alpena County, Michigan, as well as southeastern Presque Isle County and the village of Hillman, in Montmorency County. The headquarters are located in Alpena, Michigan. The company was founded in 1881 by George N. Fletcher.
  Fact 3.0: Alpena Power Company is a public utility company
  Fact 3.1: Alpena Power Company provides electricity to most of Alpena County, Michigan
  Fact 3.2: Alpena Power Company provides electricity to southeastern Presque Isle County
  Fact 3.3: Alpena Power Company provides electricity to the village of Hillman, in Montmorency County
  Fact 3.4: The headquarters of Alpena Power Company are located in Alpena, Michigan
  Fact 3.5: Alpena Power Company was founded in 1881
  Fact 3.6: Alpena Power Company was founded by George N. Fletcher

Retrieved items:
<item 1>
WCZX
WCZX is a radio station licensed to Hyde Park, New York and serving the Mid-Hudson Valley of New York state. The station is owned by Townsquare Media and
broadcasts on 97.7 MHz at 300 watts ERP from the Illinois Mountain master tower in Marlborough, New York with studios on Pendell Road in the Town of
Poughkeepsie.
</item 1>

<item 2>
Winchester, Illinois
Winchester is a city in and the county seat of Scott County, Illinois, United States. The population was 1,650 at the 2000 census. Winchester is part of the
Jacksonville Micropolitan Statistical Area.
</item 2>

<item 3>
WUSH
WUSH is a country music formatted broadcast radio station licensed to Poquoson, Virginia, serving Hampton Roads. WUSH is owned and operated by Sinclair
Telecable, Inc.
</item 3>

<item 4>
WWNQ
WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station
broadcasts a country music format branded as 94.3 The Dude.
</item 4>

<item 5>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 5>

<item 6>
WGSX
WGSX (104.3 FM) is a radio station licensed to Lynn Haven, Florida, United States. The station serves the Panama City area. The station is owned by Horizon
Broadcasting Company, Inc.
</item 6>

<item 7>
WOKH
WOKH (102.7 FM) is a radio station licensed to serve Springfield, Kentucky, as well as Lebanon, Kentucky and Bardstown, Kentucky. The station is owned by WBRT,
through licensee Bardstown Radio Team, LLC. It airs an Adult Contemporary music format.
</item 7>

<item 8>
DXAQ-AM
DXAQ (1404 kHz Davao City) Kingdom Radio was a flagship AM station of ACQ-Kingdom Broadcasting Network in the Philippines. The station's studio is located along
Philippine-Japan Friendship Highway, Catitipan in Davao City.
</item 8>

<item 9>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 9>

<item 10>
WXBX
WXBX is an Oldies formatted broadcast radio station (95.3 FM) licensed to Rural Retreat, Virginia, serving the Wytheville and Wythe County, Virginia area. WXBX
is owned and operated by Three Rivers Media Corporation.
</item 10>
=== END ITEM id=36fd2aa54be0fb92 ===

=== ITEM id=ddaf4d35bda865d4 ===
Gold sentences and facts:
Sentence 0: Carver was born in Clatskanie, Oregon, a mill town on the Columbia River, and grew up in Yakima, Washington, the son of Ella Beatrice (née Casey) and Clevie Raymond Carver. His father, a sawmill worker from Arkansas, was a fisherman and heavy drinker. Carver's mother worked on and off as a waitress and a retail clerk. His brother, James Franklin Carver, was born in 1943.
  Fact 0.0: Carver was born in Clatskanie, Oregon.
  Fact 0.1: Clatskanie, Oregon is a mill town on the Columbia River.
  Fact 0.2: Carver grew up in Yakima, Washington.
  Fact 0.3: Carver is the son of Ella Beatrice (née Casey) and Clevie Raymond Carver.
  Fact 0.4: Carver's father was a sawmill worker from Arkansas.
  Fact 0.5: Carver's father was a fisherman.
  Fact 0.6: Carver's father was a heavy drinker.
  Fact 0.7: Carver's mother worked on and off as a waitress.
  Fact 0.8: Carver's mother worked on and off as a retail clerk.
  Fact 0.9: Carver's brother, James Franklin Carver, was born in 1943.
Sentence 1: The bibliography of Raymond Carver consists of 72 short stories, 306 poems, a novel fragment, a one-act play, a screenplay co-written with Tess Gallagher, and 32 pieces of non-fiction (essays, a meditation, introductions, and book reviews). In 2009 the 17 stories collected in "What We Talk About When We Talk About Love" were published in their manuscript form, prior to Gordon Lish's extensive editing, under the title "Beginners".
  Fact 1.0: The bibliography of Raymond Carver consists of 72 short stories.
  Fact 1.1: The bibliography of Raymond Carver consists of 306 poems.
  Fact 1.2: The bibliography of Raymond Carver consists of a novel fragment.
  Fact 1.3: The bibliography of Raymond Carver consists of a one-act play.
  Fact 1.4: The bibliography of Raymond Carver consists of a screenplay co-written with Tess Gallagher.
  Fact 1.5: The bibliography of Raymond Carver consists of 32 pieces of non-fiction (essays, a meditation, introductions, and book reviews).
  Fact 1.6: In 2009, the 17 stories collected in 'What We Talk About When We Talk About Love' were published in their manuscript form.
  Fact 1.7: The 17 stories were published prior to Gordon Lish's extensive editing.
  Fact 1.8: The 17 stories were published under the title 'Beginners'.

Retrieved items:
<item 1>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 1>

<item 2>
Tess of the D'Urbervilles (2008 TV serial)
Tess of the D'Urbervilles is a 4-hour BBC television adaptation of Thomas Hardy's book of the same name. The script is by David Nicholls. It tells the story of
Tess Durbeyfield, a low-born country girl whose family find they have noble connections.
</item 2>

<item 3>
Emilie de Ravin
Emilie de Ravin (/ ˈɛməli də ˈrævɪn /; born 27 December 1981) is an Australian actress. She starred as Tess Harding on Roswell (2000 -- 2002), Claire Littleton
on the ABC drama Lost (2004 -- 2010), and as Belle on the ABC drama Once Upon a Time (2012 -- 2017, 2018).
</item 3>

<item 4>
Places in the Heart
Places in the Heart is a 1984 American drama film written and directed by Robert Benton about a U.S. Depression-era Texas widow who tries to save the family
farm with the help of a blind white man and a poor black man. The film stars Sally Field, Lindsay Crouse, Ed Harris, Ray Baker, Amy Madigan, John Malkovich,
Danny Glover, Jerry Haynes and Terry O'Quinn. It was filmed in Waxahachie, Texas on Jack Davis' farm. Field won the Academy Award for Best Actress for her
performance.
</item 4>

<item 5>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom starting with season 3) is an American comedy - drama television series developed by
Marti Noxon for the American cable network Bravo. Based on the Girlfriends' Guides book series by Vicki Iovine, the series revolves around Abby McCarthy, a self
- help author who finds solace in new friends and adventures as she faces an impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett,
Necar Zadegan and Paul Adelstein co-star. Janeane Garofalo was part of the main cast for the first seven episodes of season 1 before departing the cast. She was
replaced in episode 8 with Alanna Ubach. Retta recurred during the show's second season before being promoted to the main cast at the start of season 3.
</item 5>

<item 6>
McMillan & Wife
"McMillan & Wife" revolved around a 40-ish San Francisco police commissioner, Stuart McMillan (Rock Hudson) and his attractive, bright, affable wife Sally
(Susan Saint James), who was in her twenties. Often, the storylines featured Mac and Sally attending fashionable parties and charity benefits before solving
robberies and murders. John Schuck appeared as McMillan's likeable, somewhat bumbling aide Sgt. Charles Enright, and Nancy Walker played Mildred, the couple's
sarcastic, hard-drinking maid, both characters serving as comic relief.
</item 6>

<item 7>
Emilie de Ravin
Emilie de Ravin (/ ˈɛməli də ˈrævɪn /; born 27 December 1981) is an Australian actress. She starred as Tess Harding on Roswell, Claire Littleton on the ABC
drama Lost, and as Belle on the ABC drama Once Upon a Time.
</item 7>

<item 8>
Gone Girl (novel)
When Nick and Amy both lose their jobs in New York, they relocate to Nick's hometown in Missouri to help take care of Nick's sick mother. This causes their
marriage to take a turn -- Amy loved their life in New York and hates living in the midwest, and she soon begins to resent Nick for making her move to his
hometown.
</item 8>

<item 9>
Isabel Gillies
Isabel Gillies (born February 9, 1970 in New York City, New York) is an American author and former actress. She played Elliot Stabler's wife, Kathy, in Law &
Order: Special Victims Unit. Her memoir, ``Happens Every Day, ''was a New York Times bestseller, and her most recent book is the young adult novel Starry Night.
</item 9>

<item 10>
Peggy Olson
At the end of Season 1, which takes place just before Thanksgiving 1960, Peggy is promoted to Junior Copywriter, heading up the new Clearasil account. Just
after receiving the promotion, Peggy begins experiencing severe abdominal pain; she attributes it to a ``bad sandwich ''from the office cart and heads to St.
Mary's Hospital in Brooklyn. She is shocked and in denial when informed she's actually in labor. As she gets up to leave, she collapses, and the hospital staff
moves her into a hospital room in labor and delivery. She gives birth to a healthy baby boy, whom she refuses to hold or look at.
</item 10>

<item 11>
Scarlett O'Hara
deceased) Eleanor Butler (mother - in - law in sequel Scarlett) Ross Butler (brother - in - law named in Scarlett) Rosemary Butler (sister - in - law) Pauline
Robillard (maternal aunt) Eulalie Robillard (maternal aunt) Philippe Robillard (cousin of her mother) James O'Hara (paternal uncle) Andrew O'Hara (paternal
uncle) Pierre Robillard (maternal grandfather) Solange Prudhomme Robillard (maternal grandmother) Katie Scarlett O'Hara (paternal grandmother) Will Benteen
(brother - in - law) Unnamed Benteen (niece or nephew, via Suellen and Will) Melanie Hamilton (sister - in - law) Beau Wilkes (nephew) Religion Roman
Catholicism Nationality Confederate, American
</item 11>

<item 12>
McLeod's Daughters (season 5)
In the fifth season finale, Tess has a recurring dream about Nick. Meanwhile, Stevie tries to put off her feelings about Alex, but ca n't do it anymore, so she
goes to lay it on the line. Alex and Sandra, however, suffer from Harry's dismissal of them and the moving on Nick, and the two end up in the shack Harry wants
renovated to lure Sally back. The shack catches on fire and Stevie is there to save them, but the timing for Alex is n't right for Stevie to tell him her
feelings. And, Jodi gets the DNA results back - she is Jack McLeod's daughter, but when she goes to tell Tess, Tess is sleeping. The two do not notice that
Nick's watch has started to tick again.
</item 12>

<item 13>
Tara Knowles
Tara Grace Knowles - Teller First appearance ``Pilot ''(2008) Last appearance`` A Mother's Work'' (2014) Created by Kurt Sutter Portrayed by Maggie Siff
Information Nickname (s) Doc Gender Female Occupation Attending Surgeon at St. Thomas Hospital Pediatric Surgery Neonatal Surgery Trauma Surgery Title M.D.
F.A.C.S. Spouse (s) Jax Teller Children Abel Teller Thomas Teller
</item 13>

<item 14>
Scarlett O'Hara
Scarlett O'Hara Scarlett O'Hara as portrayed by Vivien Leigh in the 1939 film adaptation of Gone with the Wind First appearance Gone with the Wind Created by
Margaret Mitchell Portrayed by Vivien Leigh (Gone with the Wind) Joanne Whalley (Scarlett) Information Full name Katie Scarlett O'Hara Gender Female Family
Gerald O'Hara (father, deceased) Ellen Robillard O'Hara (mother, deceased) Susan Elinor ``Suellen ''O'Hara Benteen (sister) Caroline Irene`` Carreen'' O'Hara
(sister) Gerald O'Hara Jr. (name of 3 brothers, all deceased) Spouse (s) Charles Hamilton (1st; deceased) Frank Kennedy (2nd; deceased) Rhett Butler (3rd)
Children Wade Hampton Hamilton (son with Charles) Ella Lorena Kennedy (daughter with Frank) Eugenie Victoria ``Bonnie Blue ''Butler (daughter with Rhett;
deceased) Katie Colum`` Cat'' Butler (daughter with Rhett in Scarlett) Relatives Langston Butler (father - in - law named in Scarlett;
</item 14>

<item 15>
Cristin Milioti
Cristin Milioti (born August 16, 1985) is an American actress and vocalist. She has worked in Broadway theatre productions such as That Face, Stunning, and the
Tony Award - winning musical Once. She also played the titular Mother on the sitcom How I Met Your Mother from 2013 to 2014, Teresa Petrillo Belfort in the 2013
film The Wolf of Wall Street, and Betsy Solverson in the second season of Fargo (2015). She has won a Grammy Award and has been nominated for a Tony Award.
</item 15>

<item 16>
Callie Torres
Callie and Arizona have a five - year relationship, ultimately marrying in the seventh season and divorcing in the eleventh season. Callie starts a new
relationship with Penny Blake and leaves to go to New York with her in the twelfth - season finale. Shonda Rhimes spoke on Ramirez's abrupt departure, saying,
``This one was different because it was n't a big planned thing. I had a different plan going and when Sara came in and said, 'I really need to take this
break,' I was lucky that we'd shot the end of the season with her going to New York. ''
</item 16>

<item 17>
Temperance "Bones" Brennan
Brennan is best friends with her coworker, Angela, saying in the 6th - season premiere she loves Angela ``like a sister ''and is going to be an aunt to Hodgins'
and Angela's newborn child. It is revealed at the end of the season six finale`` The Change in the Game'' that Brennan is pregnant and the father is Booth.
</item 17>

<item 18>
Liam Garrigan
Liam Thomas Garrigan (born 17 October 1981) is an English theatre and television actor. As a youth he attended classes at Kingston upon Hull's Northern Stage
Company and was a student at Wyke College, Kingston upon Hull. His first television role was as Nic Yorke in the BBC continuing drama series Holby City. He is
best known for his roles as Ian Al - Harazi on the Fox series 24: Live Another Day and King Arthur in the ABC series Once Upon a Time and Transformers: The Last
Knight.
</item 18>

<item 19>
Gone Baby Gone
Casey Affleck -- Patrick Kenzie Michelle Monaghan -- Angie Gennaro Morgan Freeman -- Captain Jack Doyle Ed Harris -- Detective Sergeant Remy Bressant John
Ashton -- Detective Nick Poole Amy Ryan -- Helene McCready Madeline O'Brien -- Amanda McCready Amy Madigan -- Beatrice ``Bea ''McCready Titus Welliver -- Lionel
McCready Slaine -- Bubba Rogowski Edi Gathegi -- Cheese Mark Margolis -- Leon Trett Michael K. Williams -- Devin Jill Quigg -- Dottie
</item 19>

<item 20>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 20>
=== END ITEM id=ddaf4d35bda865d4 ===

=== ITEM id=b7ac6b814d9f488b ===
Gold sentences and facts:
Sentence 0: For much of the region's history a patchwork of tribal rulers controlled most of the area. The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia. From the mid-18th century, imbued with the religious zeal of the Wahhabi Islamic movement, they became aggressively expansionist. Over the following 150 years, the extent of the Al Saud territory fluctuated. However, between 1902 and 1927, the Al Saud leader, Abdulaziz, carried out a series of wars of conquest which resulted in his establishing the Kingdom of Saudi Arabia in 1930.
  Fact 0.0: For much of the region's history, a patchwork of tribal rulers controlled most of the area.
  Fact 0.1: The Al Saud (the Saudi royal family) emerged as minor tribal rulers in Najd in central Arabia.
  Fact 0.2: From the mid-18th century, the Al Saud were imbued with the religious zeal of the Wahhabi Islamic movement.
  Fact 0.3: From the mid-18th century, the Al Saud became aggressively expansionist.
  Fact 0.4: Over the following 150 years, the extent of the Al Saud territory fluctuated.
  Fact 0.5: Between 1902 and 1927, the Al Saud leader Abdulaziz carried out a series of wars of conquest.
  Fact 0.6: The wars of conquest resulted in Abdulaziz establishing the Kingdom of Saudi Arabia in 1930.
Sentence 1: The association was founded in spring 1983 by Yehuda Meir Indor and Cantors. Aharon Davidi, an Israeli general, was invited to be the first director of the organisation. Most of the volunteers arrived in Israel as part of the organization from the United States and from France. Volunteers are employed in a few weeks the IDF workshops – usually related jobs in maintenance and Logistics. Most volunteers from the US come in groups organized by a US-based non-profit organization Volunteers for Israel. However, Sar-El had 881 volunteers from the United States in 2015.
  Fact 1.0: The association was founded in spring 1983.
  Fact 1.1: The association was founded by Yehuda Meir Indor and Cantors.
  Fact 1.2: Aharon Davidi, an Israeli general, was invited to be the first director of the organisation.
  Fact 1.3: Most of the volunteers arrived in Israel as part of the organization from the United States and from France.
  Fact 1.4: Volunteers are employed for a few weeks in the IDF workshops.
  Fact 1.5: The volunteer jobs in the IDF workshops are usually related to maintenance and logistics.
  Fact 1.6: Most volunteers from the US come in groups organized by a US-based non-profit organization, Volunteers for Israel.
  Fact 1.7: Sar-El had 881 volunteers from the United States in 2015.
Sentence 2: Israel (/ˈɪzreɪəl/ or /ˈɪzriːəl/; Hebrew: יִשְׂרָאֵל‎ Yisrā'el; Arabic: إِسْرَائِيل‎ Isrāʼīl), officially the State of Israel (Hebrew: מְדִינַת יִשְׂרָאֵל‎ Medīnat Yisrā'el [mediˈnat jisʁaˈʔel] ( listen); Arabic: دولة إِسْرَائِيل‎ Dawlat Isrāʼīl [dawlat ʔisraːˈʔiːl]), is a sovereign state in Western Asia. The country is situated in the Middle East at the southeastern shore of the Mediterranean Sea and the northern shore of the Gulf of Aqaba in the Red Sea. It shares land borders with Lebanon to the north, Syria in the northeast, Jordan on the east, the Palestinian territories (which are claimed by the State of Palestine and are partially controlled by Israel) comprising the West Bank and Gaza Strip to the east and west, respectively, and Egypt to the southwest. It contains geographically diverse features within its relatively small area. Israel's financial and technology center is Tel Aviv while Jerusalem is both the self-designated capital and most populous individual city under the country's governmental administration. Israeli sovereignty over Jerusalem is internationally unrecognized.[note 1]
  Fact 2.0: Israel, officially the State of Israel, is a sovereign state in Western Asia.
  Fact 2.1: Israel's name is pronounced /ˈɪzreɪəl/ or /ˈɪzriːəl/.
  Fact 2.2: Israel's Hebrew name is יִשְׂרָאֵל, transliterated Yisrā'el.
  Fact 2.3: Israel's Arabic name is إِسْرَائِيل, transliterated Isrāʼīl.
  Fact 2.4: Israel's official Hebrew name is מְדִינַת יִשְׂרָאֵל, transliterated Medīnat Yisrā'el.
  Fact 2.5: Israel's official Arabic name is دولة إِسْرَائِيل, transliterated Dawlat Isrāʼīl.
  Fact 2.6: Israel is situated in the Middle East.
  Fact 2.7: Israel is at the southeastern shore of the Mediterranean Sea.
  Fact 2.8: Israel is at the northern shore of the Gulf of Aqaba in the Red Sea.
  Fact 2.9: Israel shares land borders with Lebanon to the north.
  Fact 2.10: Israel shares a land border with Syria in the northeast.
  Fact 2.11: Israel shares a land border with Jordan on the east.
  Fact 2.12: Israel shares land borders with the Palestinian territories to the east and west, respectively.
  Fact 2.13: The Palestinian territories comprise the West Bank and Gaza Strip.
  Fact 2.14: The Palestinian territories are claimed by the State of Palestine.
  Fact 2.15: The Palestinian territories are partially controlled by Israel.
  Fact 2.16: Israel shares a land border with Egypt to the southwest.
  Fact 2.17: Israel contains geographically diverse features within its relatively small area.
  Fact 2.18: Israel's financial and technology center is Tel Aviv.
  Fact 2.19: Jerusalem is Israel's self-designated capital.
  Fact 2.20: Jerusalem is the most populous individual city under Israel's governmental administration.
  Fact 2.21: Israeli sovereignty over Jerusalem is internationally unrecognized.
Sentence 3: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 3.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 3.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 3.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 3.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 3.4: The Kingdom of Saudi Arabia has extensive coastlines on the Persian Gulf and the Red Sea.
  Fact 3.5: The Kingdom of Saudi Arabia's coastlines provide great leverage on shipping, especially crude oil, through the Persian Gulf and the Suez Canal.
  Fact 3.6: The Kingdom of Saudi Arabia occupies 80% of the Arabian Peninsula.
  Fact 3.7: Most of the Kingdom of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 3.8: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 3.9: Because the boundaries are undefined, the exact size of the Kingdom of Saudi Arabia remains unknown.
  Fact 3.10: The Saudi government estimates the country's size at 2,217,949 square kilometres.
  Fact 3.11: Other reputable estimates place the country's size between 2,149,690 and 2,240,000 square kilometres.
  Fact 3.12: Less than 1% of the total area of the Kingdom of Saudi Arabia is suitable for cultivation.
  Fact 3.13: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.

Retrieved items:
<item 1>
Arabian Peninsula
Before the modern era, it was divided into four distinct regions: Hejaz (Tihamah), Najd (Al - Yamama), Southern Arabia (Hadhramaut) and Eastern Arabia. Hejaz
and Najd make up most of Saudi Arabia. Southern Arabia consists of Yemen and some parts of Saudi Arabia (Najran, Jizan, Asir) and Oman (Dhofar). Eastern Arabia
consists of the entire coastal strip of the Persian Gulf.
</item 1>

<item 2>
Arabian Sea
The Arabian Sea is a region of the northern Indian Ocean bounded on the northeast and east by the Indian Peninsula on the west by Somalia and the Arabian
Peninsula, on the north by Pakistan and Iran and on the South by the Maldives. Historically the sea has been known by other names including the Erythraean Sea
and the Persian Sea. Its total area is 3,862,000 km (1,491,000 sq mi) and its maximum depth is 4,652 metres (15,262 ft). The Gulf of Aden is in the southwest,
connecting the Arabian Sea to the Red Sea through the strait of Bab - el - Mandeb, and the Gulf of Oman is in the northwest, connecting it to the Persian Gulf.
</item 2>

<item 3>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 3>

<item 4>
Iran
Iran has an area of 1,648,195 km2 (636,372 sq mi). Iran lies between latitudes 24° and 40° N, and longitudes 44° and 64° E. Its borders are with Azerbaijan (611
km or 380 mi, with Azerbaijan-Naxcivan exclave, 179 km or 111 mi) and Armenia (35 km or 22 mi) to the north-west; the Caspian Sea to the north; Turkmenistan
(992 km or 616 mi) to the north-east; Pakistan (909 km or 565 mi) and Afghanistan (936 km or 582 mi) to the east; Turkey (499 km or 310 mi) and Iraq (1,458 km
or 906 mi) to the west; and finally the waters of the Persian Gulf and the Gulf of Oman to the south.
</item 4>

<item 5>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 5>

<item 6>
Iran
Iran (/aɪˈræn/ or i/ɪˈrɑːn/; Persian: Irān – ایران‎‎ [ʔiːˈɾɒːn] ( listen)), also known as Persia (/ˈpɜːrʒə/ or /ˈpɜːrʃə/), officially the Islamic Republic of
Iran (جمهوری اسلامی ایران – Jomhuri ye Eslāmi ye Irān [d͡ʒomhuːˌɾije eslɒːˌmije ʔiːˈɾɒːn]), is a sovereign state in Western Asia. It is bordered to the
northwest by Armenia, the de facto Nagorno-Karabakh Republic, and Azerbaijan; to the north by Kazakhstan and Russia across the Caspian Sea; to the northeast by
Turkmenistan; to the east by Afghanistan and Pakistan; to the south by the Persian Gulf and the Gulf of Oman; and to the west by Turkey and Iraq.
</item 6>

<item 7>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 7>

<item 8>
Geography of Saudi Arabia
The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen.
Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The
kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly
two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size
of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and
2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the
towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
</item 8>

<item 9>
Geography of Iran
Geographically, Iran is located in West Asia and borders the Caspian Sea, Persian Gulf, and Gulf of Oman. Its mountains have helped to shape both the political
and the economic history of the country for several centuries. The mountains enclose several broad basins, on which major agricultural and urban settlements are
located. Until the 20th century, when major highways and railroads were constructed through the mountains to connect the population centers, these basins tended
to be relatively isolated from one another.
</item 9>

<item 10>
Kharg Island
Kharg Island () is a continental island in the Persian Gulf belonging to Iran. The island is located off the coast of Iran and northwest of the Strait of
Hormuz. Administered by the adjacent coastal Bushehr Province, Kharg Island provides a sea port for the export of oil and extends Iranian territorial sea claims
into the Persian Gulf oil fields. Located on Kharg Island is Kharg, the only city in the Kharg District.
</item 10>
=== END ITEM id=b7ac6b814d9f488b ===
