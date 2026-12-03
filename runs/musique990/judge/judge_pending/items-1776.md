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

This file has 3 items.

=== ITEM id=5c9e83a09530db8e ===
Gold sentences and facts:
Sentence 0: Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 66 inhabitants.
  Fact 0.0: Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain.
  Fact 0.1: Berdejo is a municipality in Aragon, Spain.
Sentence 1: Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and with him the rule of the House of Barcelona came to an end.
  Fact 1.0: Martin the Humane was born on 29 July 1356 and died on 31 May 1410.
  Fact 1.1: Martin the Humane was also called the Elder and the Ecclesiastic.
  Fact 1.2: Martin the Humane was King of Aragon, Valencia, Sardinia and Corsica.
  Fact 1.3: Martin the Humane was Count of Barcelona from 1396.
  Fact 1.4: Martin the Humane was King of Sicily from 1409 (as Martin II).
  Fact 1.5: Martin the Humane failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna.
  Fact 1.6: Martin the Humane's failure to secure Frederic's accession brought the rule of the House of Barcelona to an end.
Sentence 2: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous Conciergerie, former palace of the kings of France, in Paris.
  Fact 2.0: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite.
  Fact 2.1: The Palais des Papes in Avignon and the Royal palace of Olite were built during the 13th and 14th centuries for the kings of Navarre.
  Fact 2.2: The Malbork Castle was built for the master of the Teutonic order.
  Fact 2.3: The Malbork Castle is an example of Brick Gothic architecture.
  Fact 2.4: Partial survivals of former royal residences include the Doge's Palace of Venice.
  Fact 2.5: Partial survivals of former royal residences include the Palau de la Generalitat in Barcelona.
  Fact 2.6: The Palau de la Generalitat in Barcelona was built in the 15th century for the kings of Aragon.
  Fact 2.7: Partial survivals of former royal residences include the famous Conciergerie.
  Fact 2.8: The Conciergerie is a former palace of the kings of France, in Paris.

Retrieved items:
<item 1>
Aldealengua de Santa María
Aldealengua de Santa María is a municipality located in the province of Segovia, Castile and León, Spain. According to the 2004 census (INE), the municipality
has a population of 78 inhabitants.
</item 1>

<item 2>
Palau Güell
The Palau Güell (, ) is a mansion designed by the architect Antoni Gaudí for the industrial tycoon Eusebi Güell and built between 1886 and 1888. It is situated
on the Carrer Nou de la Rambla, in the El Raval neighbourhood of the city of Barcelona in Catalonia, Spain. It is part of the UNESCO World Heritage Site "Works
of Antoni Gaudí".
</item 2>

<item 3>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 3>

<item 4>
Treaty of Barcelona (1493)
The Treaty of Barcelona was signed on 19 January 1493 between France and the Crown of Aragon. Based on the terms of the agreement, France returned Roussillon
and Cerdagne to the Crown of Aragon. In return, the Crown of Aragon vowed to maintain neutrality during any French invasions of Italy.
</item 4>

<item 5>
Casa de los Pinelo
The Casa de los Pinelo is a Renaissance building located in the centre of Seville in Spain. It houses both the Real Academia Sevillana de Buenas Letras and the
Real Academia de Bellas Artes de Santa Isabel de Hungría.
</item 5>

<item 6>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 6>

<item 7>
Piedratajada
Piedratajada (Piedratallada or Pietallada), is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the
municipality has a population of 168 inhabitants.
</item 7>

<item 8>
Josep Domènech i Estapà
His works in Barcelona include the church of Sant Andreu del Palomar (1881, with Pere Falqués), Teatre Poliorama and Reial Acadèmia de les Ciències (1883),
Palau de la Justícia - Palace of Justice courthouse (1887-1908, with Enric Sagnier i Villavecchia), Palau Montaner, now the Delegación del Gobierno Español
(Delegation of the Spanish Government) in Barcelona (1889-1896, with Lluís Domènech i Montaner), the University of Barcelona's Faculty of Medicine (1904),
Modelo prison (1904, with Salvador Vinyals i Sabaté), the Amparo de Santa Lucía / Empar de Santa Llúcia home for the blind, which eventually became the Museu de
la Ciència de Barcelona, now known as CosmoCaixa Barcelona (1904-1909), the Fabra Observatory (1906), Catalana de Gas i electricitat building and water tower
(1908),
</item 8>

<item 9>
Valencia
World-renowned (and city-born) architect Santiago Calatrava produced the futuristic City of Arts and Sciences (Ciutat de les Arts i les Ciències), which
contains an opera house/performing arts centre, a science museum, an IMAX cinema/planetarium, an oceanographic park and other structures such as a long covered
walkway and restaurants. Calatrava is also responsible for the bridge named after him in the centre of the city. The Music Palace (Palau De La Música) is
another noteworthy example of modern architecture in Valencia.
</item 9>

<item 10>
Navardún
Navardún is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 54
inhabitants.
</item 10>

<item 11>
Gothic architecture
The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the
kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal
residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous
Conciergerie, former palace of the kings of France, in Paris.
</item 11>

<item 12>
Alejandro Llorente y Lannas
Alejandro Llorente y Lannas (Cádiz, Spain, 1814 – Madrid, Spain, 30 December 1901) was a Spanish politician, writer, journalist and historian who served as
Minister of State in 1864, in a cabinet headed by Ramón María Narváez, 1st Duke of Valencia. He was a Knight of the Golden Fleece and Knight Grand Cross of the
Order of Charles III.
</item 12>

<item 13>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 13>

<item 14>
Drassanes (Barcelona Metro)
Drassanes is a Barcelona Metro station located underneath "Portal de la Santa Madrona", just off "La Rambla" in the Ciutat Vella district of Barcelona. It is
named after the nearby "Drassanes Reials de Barcelona", the old shipyards that are now the home of the "Museu Marítim de Barcelona". It is the closest station
to the Port of Barcelona and one of the network's closest stations to the sea, and is served by TMB-operated Barcelona Metro line L3.
</item 14>

<item 15>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 15>

<item 16>
Josep Domènech i Estapà
Catalana de Gas i electricitat building and water tower (1908), the Church of Our Lady of Carmen (Església de la Mare de Déu del Carme) and Carmelite convent
(1910-1921, finished by his son Josep Domènech i Mansana) and Magoria station (1912). He also headed the construction of the Hospital Clínic (1895-1906), based
on a design by Ignasi C. Bartrolí (1881). In the town of Viladrau, he built the Hotel Bofill (1898).
</item 16>

<item 17>
José Enrique Varela
José Enrique Varela Iglesias, 1st Marquis of San Fernando de Varela (April 17, 1891 – March 24, 1951) was a Spanish military officer noted for his role as a
Nationalist commander in the Spanish Civil War.
</item 17>

<item 18>
Valencia
Valencia has experienced a surge in its cultural development during the last thirty years, exemplified by exhibitions and performances at such iconic
institutions as the Palau de la Música, the Palacio de Congresos, the Metro, the City of Arts and Sciences (Ciutat de les Arts i les Ciències), the Valencian
Museum of Enlightenment and Modernity (Museo Valenciano de la Ilustracion y la Modernidad), and the Institute of Modern Art (Instituto Valenciano de Arte
Moderno). The various productions of Santiago Calatrava, a renowned structural engineer, architect, and sculptor and of the architect Félix Candela have
contributed to Valencia's international reputation. These public works and the ongoing rehabilitation of the Old City (Ciutat Vella) have helped improve the
city's livability and tourism is continually increasing.
</item 18>

<item 19>
Polideportivo Huerta del Rey
Polideportivo Huerta del Rey is an arena located in Valladolid, Spain. It is primarily used for team handball and is the home arena of BM Atlético Valladolid
and BM Aula Cultural. From 1976 to 1985 it was the home of CB Valladolid in basketball, before moving to the Pabellón Polideportivo Pisuerga which is used by
the handball team for European matches. The arena holds 3,500 people.
</item 19>

<item 20>
Monastery of Aguas Vivas
The Monastery of Santa María de Aguas Vivas, located in the municipality of Carcaixent (Valencia), Spain, is a religious building dating back to the 13th
century.
</item 20>

<item 21>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 21>

<item 22>
Rebellion of the Alpujarras (1499–1501)
The Rebellion of the Alpujarras (1499–1501) was a series of uprisings by the Muslim population of the Kingdom of Granada, Crown of Castile (formerly, the
Emirate of Granada) against their Catholic rulers. They began in 1499 in the city of Granada in response to mass forced conversion of the Muslim population to
the Catholic faith, which were perceived as violations of the 1491 Treaty of Granada. The uprising in the city quickly died down, but it was followed by more
serious revolts in the nearby mountainous area of the Alpujarras. The Catholic forces, on some occasions led personally by King Ferdinand, succeeded in
suppressing the revolts and inflicted severe punishment on the Muslim population.
</item 22>

<item 23>
Bermillo de Sayago
Bermillo de Sayago () is a municipality located in the province of Zamora, Castile and León, Spain. According to the 2009 census (INE), the municipality has a
population of 1,259 inhabitants. It works as the territorial capital of Sayago, leading this comarca but with no official status. Its central position and the
fact of a clearly higher population have given the town this role. Furthermore, the municipalities association "Sayagua" has its headquarters in Bermillo. This
organization is a "mancomunidad" that supplies services like recycling or water through the "comarca" of Sayago that could not be afforded by the so-little
towns in the area.
</item 23>

<item 24>
Bordalba
Bordalba is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 92
inhabitants.
</item 24>

<item 25>
Battle of Alto de los Godos
The Battle of Alto de los Godos was a battle that took place on 25 May 1813 in Maturín, Venezuela, in the Spanish colonial Viceroyalty of New Granada. It
resulted in a patriot victory against the forces of Spanish general Domingo de Monteverde.
</item 25>

<item 26>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 26>

<item 27>
Torre Mapfre
Torre Mapfre is a skyscraper in the Port Olímpic (Olympic Port), the maritime neighborhood of the Old City of Barcelona in Spain. It is named after its owner,
Mapfre, an insurance company.
</item 27>

<item 28>
Berdejo
Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 66
inhabitants.
</item 28>

<item 29>
Potes
Potes is a municipality in the autonomous community of Cantabria in Spain. It is the capital of the Comarca of Liébana and is located in the centre of it. It is
bordered to the north by Cillorigo de Liébana, to the west by Camaleño, to the south by Vega de Liébana and to the east by Cabezón de Liébana.
</item 29>

<item 30>
Barizo
Barizo is a fishing town in the northern part of Spain, specifically along the Costa da Morte in the province of A Coruña in the autonomous region of Galicia.
</item 30>

<item 31>
Sant Martí d'Empúries
Sant Martí d'Empúries is an entity of the town of L'Escala. It is located next to the ruins of Empúries or Empòrion. Ancient Greeks established the settlement
in the 6th century BC. It was the county seat until 1079 Empúries moved to Castelló d'Empúries place less exposed to attack.
</item 31>

<item 32>
Catalan language
Catalan (/ˈkætəlæn/; autonym: català [kətəˈla] or [kataˈla]) is a Romance language named for its origins in Catalonia, in what is northeastern Spain and
adjoining parts of France. It is the national and only official language of Andorra, and a co-official language of the Spanish autonomous communities of
Catalonia, the Balearic Islands, and Valencia (where the language is known as Valencian, and there exist regional standards). It also has semi-official status
in the city of Alghero on the Italian island of Sardinia. It is also spoken with no official recognition in parts of the Spanish autonomous communities of
Aragon (La Franja) and Murcia (Carche), and in the historic French region of Roussillon/Northern Catalonia, roughly equivalent to the department of
Pyrénées-Orientales.
</item 32>

<item 33>
Cuevas de San Clemente
Cuevas de San Clemente is a municipality located in the province of Burgos, Castile and León, Spain. According to the 2004 census (INE), the municipality has a
population of 59 inhabitants.
</item 33>

<item 34>
Assut de l'Or Bridge
The Assut de l'Or Bridge (Valencian: "Pont de l'Assut de l'Or", Spanish: "Puente de la Presa del Oro") is a white single-pylon cable-stayed bridge in Valencia,
Spain designed by Valencian architect and civil engineer Santiago Calatrava and completed in December 2008. The name "l'Assut de l'Or" is Valencian for "the Dam
of the Gold" and refers to a dam that was located nearby, although locally it is referred to as "El Jamonero" (The Ham Holder) or "Pont de l'Arpa", Spanish:
"Puente del Arpa" (The Harp Bridge). Calatrava called it the Serreria Bridge.
</item 34>

<item 35>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 35>

<item 36>
Museu d'Art Jaume Morera
The Museu d'Art Jaume Morera (Jaume Morera Art Museum) is a museum in Lleida (Catalonia) created by the Diputació de Lleida and the Lleida City Council ("La
Paeria") with the collaboration of the painter Jaume Morera i Galícia. It is the museum of modern and contemporary art of the city of Lleida. Today is
municipally owned and receives financial support from the "Diputació de Lleida" and the Department of Culture of the Generalitat of Catalonia. Its entrance is
free.
</item 36>

<item 37>
Urgell (Barcelona Metro)
Urgell is a Barcelona Metro station, named after the "Carrer del Comte d'Urgell", in the Eixample district of the city of Barcelona. The station is served by
line L1.
</item 37>

<item 38>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 38>

<item 39>
Guijo de Santa Bárbara
Guijo de Santa Bárbara is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2005 census (INE), the municipality has a
population of 429 inhabitants.
</item 39>

<item 40>
Aleran
Aleran was the Count of Barcelona from 848 to 852. He was also Count of Empúries and Roussillon and Margrave of Septimania together with Isembart from 849 or
850 to 852.
</item 40>

<item 41>
Crown of Aragon
Crown of Aragon Corona d'Aragón (Aragonese) Corona d'Aragó (Catalan) Corona Aragonum (Latin) Corona de Aragón (Spanish) Aragoiko koroa (Basque) Composite
monarchy, confederation of kingdoms, or individual polities ruled by one king 1162 -- 1716 Standard Coat of arms Territories subject to the Crown of Aragon in
1441 Capital see Capital below Languages Official languages: Aragonese, Catalan, Latin Minority languages: Occitan, Sardinian, Corsican, Neapolitan, Sicilian,
Castilian, Basque, Greek, Maltese, Andalusian Arabic, Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism,
</item 41>

<item 42>
Santa Cruz de Moya
Santa Cruz de Moya is a municipality located in the province of Cuenca, Castile-La Mancha, Spain. According to the 2004 census (INE), the municipality has a
population of 423 inhabitants.
</item 42>

<item 43>
Reconquista
Ferdinand and Isabella completed the Reconquista with a war against the Emirate of Granada that started in 1482 and ended with Granada's surrender on January 2,
1492. The Moors in Castile previously numbered ``half a million within the realm. ''By 1492 some 100,000 had died or been enslaved, 200,000 had emigrated, and
200,000 remained in Castile. Many of the Muslim elite, including Granada's former Emir Muhammad XII, who had been given the area of the Alpujarras mountains as
a principality, found life under Christian rule intolerable and emigrated to Tlemcen in North Africa.
</item 43>

<item 44>
The Martyrdom of Saint Lawrence (Titian)
The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned
a second version in 1567 for the basilica at El Escorial.
</item 44>

<item 45>
Castiliscar
Castiliscar is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 395
inhabitants.
</item 45>

<item 46>
Valencia
The city remained in the hands of Christian troops until 1102, when the Almoravids retook the city and restored the Muslim religion. Although the self-styled
'Emperor of All Spain', Alfonso VI of León and Castile, drove them from the city, he was not strong enough to hold it. The Christians set it afire before
abandoning it, and the Almoravid Masdali took possession on 5 May 1109. The event was commemorated in a poem by Ibn Khafaja in which he thanked Yusuf ibn
Tashfin for the city's liberation.The declining power of the Almoravids coincided with the rise of a new dynasty in North Africa, the Almohads, who seized
control of the peninsula from the year 1145, although their entry into Valencia was deterred by Ibn Mardanis, King of Valencia and Murcia until 1171, at which
time the city finally fell to the North Africans. The two Muslim dynasties would rule Valencia for more than a century.
</item 46>

<item 47>
Alcuéscar
Alcuéscar is a municipality located in the province of Cáceres, Extremadura, Spain. The town is on the Silver Route (the Via de la Plata) branch of the Camino
de Santiago, the pilgrimage trail to the burial place of St. James the Apostle.
</item 47>

<item 48>
Santa Marta de Magasca
Santa Marta de Magasca is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2006 census (INE), the municipality has a
population of 252 inhabitants.
</item 48>

<item 49>
Universitat (Barcelona Metro)
Universitat is a Barcelona Metro station named after Plaça de la Universitat, split between Eixample and Ciutat Vella districts of Barcelona, where the station
is located in. This square holds the historical building of Universitat de Barcelona, celebrated for its neo-gothic style. The station is accessible for
disabled persons since 1995, when Barcelona Metro line 2 opened its platforms. It is served by TMB-operated Barcelona Metro lines L1 and L2.
</item 49>

<item 50>
Monastery of la Murta
The Monastery of Santa Maria de la Murta is a former monastery of the order of the Hieronymites located in the Valley of La Murta in Alzira (Valencia), Spain.
</item 50>
=== END ITEM id=5c9e83a09530db8e ===

=== ITEM id=aec19c9a6c3b5bc1 ===
Gold sentences and facts:
Sentence 0: The release of Windows 98 was preceded by a notable press demonstration at COMDEX in April 1998. Microsoft CEO Bill Gates was highlighting the operating system's ease of use and enhanced support for Plug and Play (PnP). However, when presentation assistant Chris Capossela hot plugged a USB scanner in, the operating system crashed, displaying a Blue Screen of Death. Bill Gates remarked after derisive applause and cheering from the audience, "That must be why we're not shipping Windows 98 yet." Video footage of this event became a popular Internet phenomenon.
  Fact 0.0: The release of Windows 98 was preceded by a notable press demonstration at COMDEX in April 1998.
  Fact 0.1: Microsoft CEO Bill Gates was highlighting the operating system's ease of use.
  Fact 0.2: Bill Gates was highlighting the operating system's enhanced support for Plug and Play (PnP).
  Fact 0.3: During the demonstration, presentation assistant Chris Capossela hot plugged a USB scanner in.
  Fact 0.4: The operating system crashed during the demonstration, displaying a Blue Screen of Death.
  Fact 0.5: Bill Gates remarked, after derisive applause and cheering from the audience, 'That must be why we're not shipping Windows 98 yet.'
  Fact 0.6: Video footage of this event became a popular Internet phenomenon.
Sentence 1: No. Name Net worth (USD) Age Nationality Source (s) of wealth 7000100000000000000 ♠ 1 Gates, Bill Bill Gates $86.0 billion 61 United States Microsoft 7000200000000000000 ♠ 2 Buffett, Warren Warren Buffett $75.6 billion 86 United States Berkshire Hathaway 7000300000000000000 ♠ 3 Bezos, Jeff Jeff Bezos $72.8 billion 53 United States Amazon.com 7000400000000000000 ♠ 4 Ortega, Amancio Amancio Ortega $71.3 billion 80 Spain Inditex, Zara 7000500000000000000 ♠ 5 Zuckerberg, Mark Mark Zuckerberg $56.0 billion 32 United States Facebook 7000600000000000000 ♠ 6 Slim, Carlos Carlos Slim $54.5 billion 77 Mexico América Móvil, Grupo Carso 7000700000000000000 ♠ 7 Ellison, Larry Larry Ellison $52.2 billion 72 United States Oracle Corporation 7000800000000000000 ♠ 8 Koch, Charles Charles Koch $48.3 billion 81 United States Koch Industries 7000800000000000000 ♠ 8 Koch, David David Koch $48.3 billion 76 United States Koch Industries 7001100000000000000 ♠ 10 Bloomberg, Michael Michael Bloomberg $47.5 billion 75 United States Bloomberg L.P.
  Fact 1.0: Bill Gates is ranked No. 1 with net worth $86.0 billion, age 61, nationality United States, source of wealth Microsoft.
  Fact 1.1: Warren Buffett is ranked No. 2 with net worth $75.6 billion, age 86, nationality United States, source of wealth Berkshire Hathaway.
  Fact 1.2: Jeff Bezos is ranked No. 3 with net worth $72.8 billion, age 53, nationality United States, source of wealth Amazon.com.
  Fact 1.3: Amancio Ortega is ranked No. 4 with net worth $71.3 billion, age 80, nationality Spain, source of wealth Inditex, Zara.
  Fact 1.4: Mark Zuckerberg is ranked No. 5 with net worth $56.0 billion, age 32, nationality United States, source of wealth Facebook.
  Fact 1.5: Carlos Slim is ranked No. 6 with net worth $54.5 billion, age 77, nationality Mexico, source of wealth América Móvil, Grupo Carso.
  Fact 1.6: Larry Ellison is ranked No. 7 with net worth $52.2 billion, age 72, nationality United States, source of wealth Oracle Corporation.
  Fact 1.7: Charles Koch is ranked No. 8 with net worth $48.3 billion, age 81, nationality United States, source of wealth Koch Industries.
  Fact 1.8: David Koch is ranked No. 8 with net worth $48.3 billion, age 76, nationality United States, source of wealth Koch Industries.
  Fact 1.9: Michael Bloomberg is ranked No. 10 with net worth $47.5 billion, age 75, nationality United States, source of wealth Bloomberg L.P.

Retrieved items:
<item 1>
List of U.S. states by the number of billionaires
Rank State / Region Number of billionaires California 124 New York 93 Florida 44 5 Illinois 17 Texas 48 5 Connecticut 17 7 Washington 13 11 Pennsylvania 10 15
Wisconsin 9 13 Arizona 9 25 Virginia 5 23 Minnesota 5 9 Colorado 10 10 Massachusetts 10 29 North Carolina 16 Wyoming 9 33 Hawaii 51 Washington, D.C. 8 Michigan
11 12 Tennessee 10 19 New Jersey 8 14 Georgia (U.S. state) 9 24 Oklahoma 5 45 Alaska 0 38 New Hampshire 21 Ohio 6 32 Oregon 22 Arkansas 5 17 Maryland 8 42 Utah
26 Indiana 31 Nebraska 50 Vermont 0 27 Montana 30 Kansas 39 Rhode Island 34 Iowa 40 South Carolina 35 Kentucky 20 Missouri 6 36 Louisiana 43 West Virginia 49
North Dakota 0 28 Idaho 18 Nevada 8 37 Maine 41 South Dakota 47 Mississippi 0 48 New Mexico 0 44 Alabama 0 46 Delaware 0 -- Total United States 525
</item 1>

<item 2>
Jeffrey Peterson
On June 24, 1999, Quepasa went public on the Nasdaq stock market. By the end of the day, Quepasa was worth $272 million. The young company founder was featured
in live interviews on CNN and CNBC. At age 26, Peterson had seen his net worth rise by $36 million.A year later, Quepasa was named the most popular online
destination for United States Hispanics, ahead of competitors Starmedia and Yahoo! Espanol.
</item 2>

<item 3>
Beyoncé
A self-described "modern-day feminist", Beyoncé creates songs that are often characterized by themes of love, relationships, and monogamy, as well as female
sexuality and empowerment. On stage, her dynamic, highly choreographed performances have led to critics hailing her as one of the best entertainers in
contemporary popular music. Throughout a career spanning 19 years, she has sold over 118 million records as a solo artist, and a further 60 million with
Destiny's Child, making her one of the best-selling music artists of all time. She has won 20 Grammy Awards and is the most nominated woman in the award's
history. The Recording Industry Association of America recognized her as the Top Certified Artist in America during the 2000s decade. In 2009, Billboard named
her the Top Radio Songs Artist of the Decade, the Top Female Artist of the 2000s and their Artist of the Millennium in 2011. Time listed her among the 100 most
influential people in the world in 2013 and 2014. Forbes magazine also listed her as the most powerful female musician of 2015.
</item 3>

<item 4>
The World's Billionaires
Charles Charles Koch $48.3 billion 81 United States Koch Industries 7000800000000000000 ♠ 8 Koch, David David Koch $48.3 billion 76 United States Koch
Industries 7001100000000000000 ♠ 10 Bloomberg, Michael Michael Bloomberg $47.5 billion 75 United States Bloomberg L.P.
</item 4>

<item 5>
Elon Musk
Elon Reeve Musk FRS (/ ˈiːlɒn /; born June 28, 1971) is a business magnate, investor and engineer. He is the founder, CEO, and lead designer of SpaceX;
co-founder, CEO, and product architect of Tesla, Inc.; co-founder and CEO of Neuralink; and co-founder of PayPal. In December 2016, he was ranked 21st on the
Forbes list of The World's Most Powerful People. As of August 2018, he has a net worth of $20.2 billion and is listed by Forbes as the 46th - richest person in
the world.
</item 5>

<item 6>
Susanne Klatten
Susanne Klatten (born Susanne Hanna Ursula Quandt on 28 April 1962) is a German heiress, the daughter of Herbert and Johanna Quandt. As of June 2019, her net
worth was US$18.8 billion, making her the richest woman in Germany and the 52nd richest person in the world.
</item 6>

<item 7>
Dagmar Dolby
Dagmar Dolby is the widow of the surround sound pioneer Ray Dolby, who died in 2013. According to "Forbes", she has a net worth of $4.1 billion in January 2018.
</item 7>

<item 8>
Money Monster
Flamboyant television financial expert Lee Gates is in the midst of the latest edition of his show, Money Monster. Less than 24 hours earlier, IBIS Clear
Capital's stock inexplicably cratered, apparently due to a glitch in a trading algorithm, costing investors $800 million. Lee planned to have IBIS CEO Walt
Camby appear for an interview about the crash, but Camby unexpectedly left for a business trip to Geneva.
</item 8>

<item 9>
Financial position of the United States
The financial position of the United States includes assets of at least $269.6 trillion (1576% of GDP) and debts of $145.8 trillion (852% of GDP) to produce a
net worth of at least $123.8 trillion (723% of GDP) as of Q1 2014.
</item 9>

<item 10>
Tom Postilio
Tom Postilio is an American luxury real estate broker, television personality, and former professional singer. He is a broker at Douglas Elliman, the largest
real estate brokerage in the New York Metropolitan area and the fourth largest real estate company in the United States. He is known for brokering high-end
luxury real estate to a celebrity clientele and is a star of the HGTV reality television show "Selling New York".
</item 10>

<item 11>
James Dyson
Sir James Dyson OM CBE FRS FREng (born 2 May 1947) is a British inventor, industrial designer and founder of the Dyson company. He is best known as the inventor
of the Dual Cyclone bagless vacuum cleaner, which works on the principle of cyclonic separation. According to the Sunday Times Rich List 2017, his net worth is
£7.8 billion. He served as the Provost of the Royal College of Art from August 2011 to July 2017, and opened a new University on Dyson's Wiltshire Campus in
September 2017.
</item 11>

<item 12>
LeBron James
2008, 2018) 11 × All - NBA First Team (2006, 2008 -- 2017) 2 × All - NBA Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All -
Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA All - Rookie First Team (2004) NBA scoring champion (2008) J. Walter Kennedy Citizenship Award
(2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016) USA Basketball Male Athlete of the Year (2012) 2 ×
Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP (2003) 3 × Ohio Mr.
</item 12>

<item 13>
Wences Casares
Casares was the founder and CEO of Lemon Wallet, a digital wallet platform. In 2013 the American firm LifeLock bought Lemon for about $43 million (US).
</item 13>

<item 14>
Oklahoma
According to Forbes magazine, Oklahoma City-based Devon Energy Corporation, Chesapeake Energy Corporation, and SandRidge Energy Corporation are the largest
private oil-related companies in the nation, and all of Oklahoma's Fortune 500 companies are energy-related. Tulsa's ONEOK and Williams Companies are the
state's largest and second-largest companies respectively, also ranking as the nation's second and third-largest companies in the field of energy, according to
Fortune magazine. The magazine also placed Devon Energy as the second-largest company in the mining and crude oil-producing industry in the nation, while
Chesapeake Energy ranks seventh respectively in that sector and Oklahoma Gas & Electric ranks as the 25th-largest gas and electric utility company.
</item 14>

<item 15>
Dell
Dell was listed at number 51 in the Fortune 500 list, until 2014. After going private in 2013, the newly confidential nature of its financial information
prevents the company from being ranked by Fortune. In 2014 it was the third largest PC vendor in the world after Lenovo and HP. Dell is currently the #1 shipper
of PC monitors in the world. Dell is the sixth largest company in Texas by total revenue, according to Fortune magazine. It is the second largest non-oil
company in Texas – behind AT&T – and the largest company in the Greater Austin area. It was a publicly traded company (NASDAQ: DELL), as well as a component of
the NASDAQ-100 and S&P 500, until it was taken private in a leveraged buyout which closed on October 30, 2013.
</item 15>

<item 16>
BBC Sports Personality of the Year Award
The BBC Sports Personality of the Year Award is the main award of the BBC Sports Personality of the Year ceremony, which takes place each December. The winner
is the sportsperson, judged by a public vote, to have achieved the most that year. The recipient must either be British or reside and play a significant amount
of their sport in the United Kingdom. The winner is selected by a public - vote from a pre-determined shortlist. The most recent award winner is athlete Sir Mo
Farah, who won in 2017.
</item 16>

<item 17>
Jamie Gold
Jamie M. Gold (born August 25, 1969) is an American television producer, a talent agent, and poker player, based in Malibu, California. He is known for winning
the 2006 World Series of Poker (WSOP) Main Event and currently divides his time between his activities as president of production for the entertainment company,
Buzznation and poker competition, primarily major tournaments. His 2006 WSOP victory is the fourth largest single payout in poker tournament history.
</item 17>

<item 18>
Super Bowl Most Valuable Player Award
The Super Bowl MVP has been awarded annually since the game's inception in 1967. Through 1989, the award was presented by SPORT magazine. Bart Starr was the MVP
of the first two Super Bowls. Since 1990, the award has been presented by the NFL. At Super Bowl XXV, the league first awarded the Pete Rozelle Trophy, named
after former NFL commissioner Pete Rozelle, to the Super Bowl MVP. Ottis Anderson was the first to win the trophy. Most award winners have received cars from
various sponsors. The most recent Super Bowl MVP, from Super Bowl LII held on February 4, 2018, is Philadelphia Eagles quarterback Nick Foles, who passed for
373 yards and three touchdowns and scored a fourth touchdown as a receiver, becoming the first player to both throw and catch a touchdown pass in a Super Bowl.
</item 18>

<item 19>
Beyoncé
Beyoncé has received numerous awards. As a solo artist she has sold over 15 million albums in the US, and over 118 million records worldwide (a further 60
million additionally with Destiny's Child), making her one of the best-selling music artists of all time. The Recording Industry Association of America (RIAA)
listed Beyoncé as the top certified artist of the 2000s, with a total of 64 certifications. Her songs "Crazy in Love", "Single Ladies (Put a Ring on It)",
"Halo", and "Irreplaceable" are some of the best-selling singles of all time worldwide. In 2009, The Observer named her the Artist of the Decade and Billboard
named her the Top Female Artist and Top Radio Songs Artist of the Decade. In 2010, Billboard named her in their "Top 50 R&B/Hip-Hop Artists of the Past 25
Years" list at number 15. In 2012 VH1 ranked her third on their list of the "100 Greatest Women in Music". Beyoncé was the first female artist to be honored
with the International Artist Award at the American Music Awards.
</item 19>

<item 20>
Josh Flagg
He is an original cast member on the show "Million Dollar Listing Los Angeles" on the Bravo television network. The show follows young real estate agents in Los
Angeles as they sell high-end homes. Flagg has been recognized by "The Wall Street Journal" as one of the top-ranked agents in California and nationally by
sales volume and as a top 25 real estate agent by "The Hollywood Reporter".
</item 20>

<item 21>
Khoo Teck Puat
Tan Sri Khoo Teck Puat (; 13 January 1917 – 21 February 2004) was a banker and hotel owner, who, with an estimated fortune of S$4.3 billion, was the wealthiest
man in Singapore at one point. He owned the Goodwood Group of boutique hotels in London and Singapore and was the largest single shareholder of the British bank
Standard Chartered. The bulk of his fortune came from shares in Standard Chartered, which he bought up in the 1980s to help thwart Lloyds Bank's proposed
acquisition which many financiers deemed hostile. The Goodwood Park Hotel in Singapore, built in 1900, is a restored historic landmark.
</item 21>

<item 22>
Economy of the United States
The nation's economy is fueled by abundant natural resources, a well - developed infrastructure, and high productivity. It has the second - highest total -
estimated value of natural resources, valued at $45 trillion in 2016. Americans have the highest average household and employee income among OECD nations, and
in 2010, they had the fourth - highest median household income, down from second - highest in 2007. The United States has held the world's largest national
economy (not including colonial empires) since at least the 1890s. It is the world's third - largest producer of oil and natural gas. In 2016, it was the
world's largest trading nation as well as its second - largest manufacturer, representing a fifth of the global manufacturing output. The U.S. also has both the
largest economy and the largest industrial sector, at 2005 prices according to the UNCTAD. The U.S. not only has the largest internal market for goods, but also
dominates the trade in services. U.S. total trade amounted to $4.92 trillion in 2016. Of the world's 500 largest companies, 134 are headquartered in the US.
</item 22>

<item 23>
Martha Stewart
On October 19, 1999, Martha Stewart Living Omnimedia went public on the New York Stock Exchange under the ticker symbol MSO. The initial public offering was set
at $18 per share, and rallied to $38 by the end of trading, making Stewart a billionaire on paper and the first female, self-made billionaire in the U.S. The
stock price slowly went down to $16 per share by February 2002. Stewart was then and continues to be the majority shareholder, commanding 96% control of voting
power in the company.
</item 23>

<item 24>
Miami
Miami is a major center, and a leader in finance, commerce, culture, media, entertainment, the arts, and international trade. In 2012, Miami was classified as
an Alpha−World City in the World Cities Study Group's inventory. In 2010, Miami ranked seventh in the United States in terms of finance, commerce, culture,
entertainment, fashion, education, and other sectors. It ranked 33rd among global cities. In 2008, Forbes magazine ranked Miami "America's Cleanest City", for
its year-round good air quality, vast green spaces, clean drinking water, clean streets, and city-wide recycling programs. According to a 2009 UBS study of 73
world cities, Miami was ranked as the richest city in the United States, and the world's fifth-richest city in terms of purchasing power. Miami is nicknamed the
"Capital of Latin America", is the second largest U.S. city with a Spanish-speaking majority, and the largest city with a Cuban-American plurality.
</item 24>

<item 25>
Forbes' list of the most valuable sports teams
The world's most valuable sports teams, as ranked annually by the American magazine Forbes, include teams from association football, American football,
baseball, and basketball. National Football League franchise Dallas Cowboys, valued at $4.2 billion, was named the world's most valuable sports team of 2017,
becoming the first non-association football team to top Forbes' ranking since its inception in 2010. English club Manchester United (2010 -- 12) and Spanish
club Real Madrid (2013 -- 15) have previously each been named the most valuable team three times.
</item 25>

<item 26>
Switzerland
Switzerland has a stable, prosperous and high-tech economy and enjoys great wealth, being ranked as the wealthiest country in the world per capita in multiple
rankings. In 2011 it was ranked as the wealthiest country in the world in per capita terms (with "wealth" being defined to include both financial and
non-financial assets), while the 2013 Credit Suisse Global Wealth Report showed that Switzerland was the country with the highest average wealth per adult in
2013. It has the world's nineteenth largest economy by nominal GDP and the thirty-sixth largest by purchasing power parity. It is the twentieth largest
exporter, despite its small size. Switzerland has the highest European rating in the Index of Economic Freedom 2010, while also providing large coverage through
public services. The nominal per capita GDP is higher than those of the larger Western and Central European economies and Japan. If adjusted for purchasing
power parity, Switzerland ranks 8th in the world in terms of GDP per capita, according to the World Bank and IMF (ranked 15th according to the CIA
Worldfactbook).
</item 26>

<item 27>
Cristiano Ronaldo
A Portuguese international, Ronaldo was named the best Portuguese player of all time by the Portuguese Football Federation in 2015. He made his senior debut for
Portugal in 2003 at age 18, and has since had over 150 caps, including appearing and scoring in eight major tournaments, becoming Portugal's most capped player
and his country's all - time top goalscorer. He scored his first international goal at Euro 2004 and helped Portugal reach the final. He took over full
captaincy in July 2008, leading Portugal to their first - ever triumph in a major tournament by winning Euro 2016, and received the Silver Boot as the second -
highest goalscorer of the tournament, before becoming the highest European international goalscorer of all - time. One of the most marketable athletes in the
world, he was ranked the world's highest - paid athlete by Forbes in 2016 and 2017, as well as the world's most famous athlete by ESPN in 2016, 2017 and 2018.
</item 27>

<item 28>
Switzerland
Switzerland is one of the richest and wealthiest countries in the world. Switzerland ranks top or close to the top in several metrics of national performance,
including government transparency, civil liberties, quality of life, economic competitiveness, and human development. It has the highest nominal wealth
(financial and non-financial assets) per adult in the world according to Credit Suisse and the eighth-highest per capita gross domestic product on the IMF list.
Zürich and Geneva have each been ranked among the top cities with the highest quality of life in the world, with the former ranked 2nd globally, according to
Mercer.
</item 28>

<item 29>
Who Wants to Be a Millionaire?
Who Wants to Be a Millionaire? (informally Millionaire) is an international television game show franchise of British origin, created by David Briggs, Mike
Whitehill and Steven Knight. In its format, currently owned and licensed by Sony Pictures Television, large cash prizes are offered for correctly answering a
series of multiple - choice questions of increasing (or, in some cases, random) difficulty. The maximum cash prize (in the original British version) was one
million pounds. Most international versions offer a top prize of one million units of the local currency.
</item 29>

<item 30>
Income in the United Kingdom
According to the OECD the average household net - adjusted disposable income per capita is $27,029 a year (in USD, ranked 14 / 36 OECD countries), the average
household net financial wealth per capita is estimated at $60,778 (in USD, ranked 8 / 36), and the average net - adjusted disposable income of the top 20% of
the population is an estimated $57,010 a year, whereas the bottom 20% live on an estimated $10,195 a year giving a ratio of 5.6 (in USD, ranked 25 / 36).
</item 30>

<item 31>
The World's Billionaires
In 2017, there was a record of 2,043 people on the list, which is the first time over 2,000 people were listed, that included 195 newcomers that included 76
from China and 25 from the U.S.; there were 56 people under 40 and it had a record of 227 women. The average net worth of the list came in at US $3.75 billion,
down US $110 million from 2015. Added together, the total net worth for 2017's billionaires was US $7.67 trillion, up from US $7.1 trillion in 2015. As of 2017,
Microsoft founder Bill Gates has topped the list 18 of the past 23 years.
</item 31>

<item 32>
John W. Henry
John William Henry II (born September 13, 1949) is an American businessman and investor and the founder of John W. Henry & Company, an investment management
firm. He is the principal owner of The Boston Globe, the Boston Red Sox and Liverpool Football Club and co-owner of Roush Fenway Racing. In March 2006, Boston
Magazine estimated Henry's net worth at $1.1 billion but noted that his company had recently experienced difficulties. In November 2012, the company announced
that it would stop managing clients' money by the end of the year, and Henry confirmed that total assets under the firm's management had fallen from $2.5
billion in 2006 to less than $100 million as of late 2012. As of July 2017, Forbes estimated his net worth to be $2.6 billion.
</item 32>

<item 33>
Millionaire
At the end of 2017, there were estimated to be just over 15 million US $millionaires or high - net - worth individual (HNWIs) in the world. The United States
had the highest number of HNWIs (5,047,000) of any country, while New York City had the most HNWIs (393,500) among cities.
</item 33>

<item 34>
Seattle
In 2005, Forbes ranked Seattle as the most expensive American city for buying a house based on the local income levels. In 2013, however, the magazine ranked
Seattle No. 9 on its list of the Best Places for Business and Careers.
</item 34>

<item 35>
Red Bull
In 1992, the product expanded to international markets: Hungary and Slovenia. It entered the United States via California in 1997 and the Middle East in 2000.
In 2008, Forbes magazine listed both Chaleo and Mateschitz as the 250th richest people in the world with an estimated net worth of US $4 billion.
</item 35>

<item 36>
Gina Rinehart
Rinehart was Australia's wealthiest person from 2011 to 2015, according to both Forbes and the Financial Review Rich List. Her wealth peaked at around A$29
billion (US$18 billion) in 2012, at which point she overtook Christy Walton as the world's richest woman and was included on the Forbes list of The World's 100
Most Powerful Women. Rinehart's net worth dropped significantly over the following few years, due to a slowdown in the Australian mining sector, but her fortune
remains immense.
</item 36>

<item 37>
Julia Roberts
Her films have collectively brought box office receipts of over US $2.8 billion, making her one of the most successful actresses in terms of box office
receipts. Her most successful films include Mystic Pizza (1988), Steel Magnolias (1989), Pretty Woman (1990), Sleeping with the Enemy (1991), The Pelican Brief
(1993), My Best Friend's Wedding (1997), Notting Hill (1999), Runaway Bride (1999), Ocean's Eleven (2001), Ocean's Twelve (2004), Charlie Wilson's War (2007),
Valentine's Day (2010), Eat Pray Love (2010), Money Monster (2016), and Wonder (2017). Roberts was nominated for the Primetime Emmy Award for Outstanding
Supporting Actress in a Limited Series or Movie for her performance in the HBO television film The Normal Heart (2014).
</item 37>

<item 38>
The World's Billionaires
In 2018, there was a record of 2,208 people on the list, that included 259 newcomers mostly from China and the U.S.; there were 63 people under 40 and it had a
record number of 256 women. The average net worth of the list came in at US $4.1 billion, up US $350 million from 2017. Added together, the total net worth for
2018's billionaires was US $9.1 trillion, up from US $7.67 trillion in 2017. As of 2018, Microsoft founder Bill Gates has topped the list 18 of the past 24
years, while Amazon founder Jeff Bezos is ranked at the top for the first time and he became the first to reach the $100 billion mark.
</item 38>

<item 39>
Roger Federer
Federer has won a record eight Wimbledon titles, a joint - record six Australian Open titles, a record five consecutive US Open titles, and one French Open
title. He is one of eight men to have captured a career Grand Slam. Federer has reached a record 30 men's singles Grand Slam finals, including 10 in a row from
the 2005 Wimbledon Championships to the 2007 US Open. He reached the semifinals at 23 consecutive Grand Slam tournaments, from the 2004 Wimbledon Championships
through to the 2010 Australian Open. Federer has also won a record six ATP Finals, 27 ATP World Tour Masters 1000 titles, and a record 20 ATP World Tour 500
titles. Given these achievements, many players and analysts consider Federer the greatest tennis player of all time.
</item 39>

<item 40>
Henry Ford
Although Ford did not invent the automobile or the assembly line, he developed and manufactured the first automobile that many middle-class Americans could
afford. In doing so, Ford converted the automobile from an expensive curiosity into a practical conveyance that would profoundly impact the landscape of the
20th century. His introduction of the Model T automobile revolutionized transportation and American industry. As the owner of the Ford Motor Company, he became
one of the richest and best-known people in the world. He is credited with "Fordism": mass production of inexpensive goods coupled with high wages for workers.
Ford had a global vision, with consumerism as the key to peace. His intense commitment to systematically lowering costs resulted in many technical and business
innovations, including a franchise system that put dealerships throughout most of North America and in major cities on six continents. Ford left most of his
vast wealth to the Ford Foundation and arranged for his family to control the company permanently.
</item 40>

<item 41>
Red Bull
In 1992 the product expanded to international markets: Hungary and Slovenia. It entered the United States via California in 1997 and the Middle East in 2000. In
2008, Forbes magazine listed both Chaleo and Mateschitz as the 250th richest people in the world with an estimated net worth of US $4 billion.
</item 41>

<item 42>
The World's Billionaires
No. Name Net worth (USD) Age Nationality Source (s) of wealth 7000100000000000000 ♠ 1 Gates, Bill Bill Gates $86.0 billion 61 United States Microsoft
7000200000000000000 ♠ 2 Buffett, Warren Warren Buffett $75.6 billion 86 United States Berkshire Hathaway 7000300000000000000 ♠ 3 Bezos, Jeff Jeff Bezos $72.8
billion 53 United States Amazon.com 7000400000000000000 ♠ 4 Ortega, Amancio Amancio Ortega $71.3 billion 80 Spain Inditex, Zara 7000500000000000000 ♠ 5
Zuckerberg, Mark Mark Zuckerberg $56.0 billion 32 United States Facebook 7000600000000000000 ♠ 6 Slim, Carlos Carlos Slim $54.5 billion 77 Mexico América Móvil,
Grupo Carso 7000700000000000000 ♠ 7 Ellison, Larry Larry Ellison $52.2 billion 72 United States Oracle Corporation 7000800000000000000 ♠ 8 Koch,
</item 42>

<item 43>
Household income in the United States
One key measure is the real median level, meaning half of households have income above that level and half below, adjusted for inflation. According to the
Census, this measure was $59,039 in 2016, a record high. This was the largest two year percentage increase on record.
</item 43>

<item 44>
James J. Schiro
James Joseph Schiro (January 2, 1946 – August 13, 2014) was an American businessman who became CEO of PriceWaterhouseCoopers and Zurich Financial Services and
was a director of number of multinational companies including of Pepsico, Philips and Goldman Sachs.
</item 44>

<item 45>
FC Barcelona
In 2010, Forbes evaluated Barcelona's worth to be around €752 million (USD $1 billion), ranking them fourth after Manchester United, Real Madrid, and Arsenal,
based on figures from the 2008–09 season. According to Deloitte, Barcelona had a recorded revenue of €366 million in the same period, ranking second to Real
Madrid, who generated €401 million in revenue. In 2013, Forbes magazine ranked Barcelona the third most valuable sports team in the world, behind Real Madrid
and Manchester United, with a value of $2.6 billion. In 2014, Forbes ranked them the second most valuable sports team in the world, worth $3.2 billion, and
Deloitte ranked them the world's fourth richest football club in terms of revenue, with an annual turnover of €484.6 million.
</item 45>

<item 46>
LeBron James
2010, 2012, 2013) 14 × NBA All - Star (2005 -- 2018) 3 × NBA All - Star Game MVP (2006, 2008, 2018) 12 × All - NBA First Team (2006, 2008 -- 2018) 2 × All - NBA
Second Team (2005, 2007) 5 × NBA All - Defensive First Team (2009 -- 2013) NBA All - Defensive Second Team (2014) NBA Rookie of the Year (2004) NBA scoring
champion (2008) J. Walter Kennedy Citizenship Award (2017) 2 × AP Athlete of the Year (2013, 2016) 2 × Sports Illustrated Sportsperson of the Year (2012, 2016)
USA Basketball Male Athlete of the Year (2012) 2 × Mr. Basketball USA (2002, 2003) Naismith Prep Player of the Year (2003) McDonald's All - American Game MVP
(2003) 3 × Ohio Mr.
</item 46>

<item 47>
World Series Most Valuable Player Award
Willie Mays World Series MVP Award George Springer, 2017 World Series MVP Given for Annual Most Valuable Player of the World Series Country United States
Presented by Major League Baseball History First award 1955 Most recent George Springer, 2017 Houston Astros
</item 47>

<item 48>
Houston
In 2008, Houston received top ranking on Kiplinger's Personal Finance Best Cities of 2008 list, which ranks cities on their local economy, employment
opportunities, reasonable living costs, and quality of life. The city ranked fourth for highest increase in the local technological innovation over the
preceding 15 years, according to Forbes magazine. In the same year, the city ranked second on the annual Fortune 500 list of company headquarters, first for
Forbes magazine's Best Cities for College Graduates, and first on their list of Best Cities to Buy a Home. In 2010, the city was rated the best city for
shopping, according to Forbes.
</item 48>

<item 49>
UEFA Men's Player of the Year Award
Year Player Club UEFA Best Player in Europe Award 2010 -- 11 Lionel Messi Barcelona 2011 -- 12 Andrés Iniesta Barcelona 2012 -- 13 Franck Ribéry Bayern Munich
2013 -- 14 Cristiano Ronaldo Real Madrid 2014 -- 15 Lionel Messi Barcelona 2015 -- 16 Cristiano Ronaldo Real Madrid UEFA Men's Player of the Year Award 2016 --
17 Cristiano Ronaldo Real Madrid
</item 49>

<item 50>
Tilman Fertitta
Tilman Joseph Fertitta (born June 25, 1957) is an American businessman and television personality. He is the chairman, CEO, and sole owner of Landry's, Inc.,
one of the largest restaurant corporations in the United States. In 2013, his net worth was estimated at $2.4 billion, placing him at No. 235 on the Forbes 400
list of the wealthiest Americans; Forbes calls him the ``World's Richest Restaurateur ''.
</item 50>
=== END ITEM id=aec19c9a6c3b5bc1 ===

=== ITEM id=5d08f3e7e3d25b95 ===
Gold sentences and facts:
Sentence 0: Riverside Plaza is a modernist and brutalist apartment complex designed by Ralph Rapson that opened in Minneapolis, Minnesota in 1973. Situated on the edge of downtown Minneapolis in the Cedar-Riverside neighborhood, and next to both the University of Minnesota's West Bank and Augsburg University, the site contains the 39-story McKnight Building, the tallest structure outside of the city's central business district. Initially known as Cedar Square West, exterior shots of the complex were featured on television as the residence of Mary Richards in sixth and seventh seasons of "The Mary Tyler Moore Show".
  Fact 0.0: Riverside Plaza is a modernist and brutalist apartment complex designed by Ralph Rapson.
  Fact 0.1: Riverside Plaza opened in Minneapolis, Minnesota in 1973.
  Fact 0.2: Riverside Plaza is situated on the edge of downtown Minneapolis in the Cedar-Riverside neighborhood.
  Fact 0.3: Riverside Plaza is next to both the University of Minnesota's West Bank and Augsburg University.
  Fact 0.4: The Riverside Plaza site contains the 39-story McKnight Building.
  Fact 0.5: The McKnight Building is the tallest structure outside of the city's central business district.
  Fact 0.6: Riverside Plaza was initially known as Cedar Square West.
  Fact 0.7: Exterior shots of Riverside Plaza were featured on television as the residence of Mary Richards in the sixth and seventh seasons of 'The Mary Tyler Moore Show'.
Sentence 1: Southeast Library's building was designed by master architect Ralph Rapson and originally functioned as a credit union for university and state employees. It opened as a library in 1967. The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased to be converted into a library on December 29, 1966. It opened as the new Southeast Library on December 26, 1967.
  Fact 1.0: Southeast Library's building was designed by master architect Ralph Rapson.
  Fact 1.1: The Southeast Library building originally functioned as a credit union for university and state employees.
  Fact 1.2: The Southeast Library opened as a library in 1967.
  Fact 1.3: The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased to be converted into a library on December 29, 1966.
  Fact 1.4: The State Capitol Credit Union building at 1222 Fourth Street Southeast opened as the new Southeast Library on December 26, 1967.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the river's confluence with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 2.3: The city is abundantly rich in water, with 13 lakes.
  Fact 2.4: The city has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.5: The city's water features are many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 2.6: Minneapolis was once the world's flour milling capital.
  Fact 2.7: Minneapolis was a hub for timber.
  Fact 2.8: The city and surrounding region is the primary business center between Chicago and Seattle.
  Fact 2.9: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.10: As of the same period, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.11: Minneapolis is an integral link to the global economy.
  Fact 2.12: Minneapolis is categorized as a global city.
Sentence 3: In the Treaty of Paris after the Revolution, the British had ceded the lands between the Appalachian Mountains and the Mississippi River to the United States, without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there. Because many of the tribes had fought as allies of the British, the United States compelled tribal leaders to sign away lands in postwar treaties, and began dividing these lands for settlement. This provoked a war in the Northwest Territory in which the U.S. forces performed poorly; the Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at the hands of American Indians. President Washington dispatched a newly trained army to the region, which decisively defeated the Indian confederacy at the Battle of Fallen Timbers in 1794.
  Fact 3.0: The British had ceded the lands between the Appalachian Mountains and the Mississippi River to the United States in the Treaty of Paris after the Revolution.
  Fact 3.1: The British ceded these lands without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there.
  Fact 3.2: Many of the tribes had fought as allies of the British.
  Fact 3.3: The United States compelled tribal leaders to sign away lands in postwar treaties.
  Fact 3.4: The United States began dividing these lands for settlement.
  Fact 3.5: This provoked a war in the Northwest Territory in which the U.S. forces performed poorly.
  Fact 3.6: The Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at the hands of American Indians.
  Fact 3.7: President Washington dispatched a newly trained army to the region.
  Fact 3.8: The newly trained army decisively defeated the Indian confederacy at the Battle of Fallen Timbers in 1794.

Retrieved items:
<item 1>
American Indian Wars
When the British made peace with the Americans in the Treaty of Paris (1783), they ceded a vast amount of Native American territory (without the consent of the
indigenous peoples) to the United States. The United States treated the Native Americans who had fought with the British as enemy allies, a conquered people who
had lost their land. The federal government of the United States was eager to expand, and the national government did so by purchasing Native American land in
treaties and through warfare.
</item 1>

<item 2>
Louisiana Purchase
In 1798, Spain revoked the treaty allowing American use of New Orleans, greatly upsetting Americans. In 1801, Spanish Governor Don Juan Manuel de Salcedo took
over from the Marquess of Casa Calvo, and restored the American right to deposit goods. However, in 1800 Spain had ceded the Louisiana territory back to France
as part of Napoleon's secret Third Treaty of San Ildefonso. The territory nominally remained under Spanish control, until a transfer of power to France on 30
November 1803, just three weeks before the formal cession of the territory to the United States on 20 December 1803. A further ceremony was held in St. Louis a
few months later partially due to winter conditions impeding the arrival of news, Upper Louisiana, regarding the New Orleans formalities. The 9 -- 10 March 1804
event is remembered as Three Flags Day.
</item 2>

<item 3>
Military history of the United States
In the Treaty of Paris after the Revolution, the British had ceded the lands between the Appalachian Mountains and the Mississippi River to the United States,
without consulting the Shawnee, Cherokee, Choctaw and other smaller tribes who lived there. Because many of the tribes had fought as allies of the British, the
United States compelled tribal leaders to sign away lands in postwar treaties, and began dividing these lands for settlement. This provoked a war in the
Northwest Territory in which the U.S. forces performed poorly; the Battle of the Wabash in 1791 was the most severe defeat ever suffered by the United States at
the hands of American Indians. President Washington dispatched a newly trained army to the region, which decisively defeated the Indian confederacy at the
Battle of Fallen Timbers in 1794.
</item 3>

<item 4>
Southeast Library
Southeast Library's building was designed by master architect Ralph Rapson and originally functioned as a credit union for university and state employees. It
opened as a library in 1967. The State Capitol Credit Union building at 1222 Fourth Street Southeast was purchased to be converted into a library on December
29, 1966. It opened as the new Southeast Library on December 26, 1967.
</item 4>

<item 5>
Two Mile Square Reservation
The Two Mile Square Reservation or Two Mile Square Reserve was a tract of land in Ohio ceded by Native Americans to the United States of America in the Treaty
of Greenville in 1795. It was subsequently surveyed in a manner different from surrounding land, and lots sold to settlers.
</item 5>

<item 6>
Mexican Cession
The Mexican Cession of 1848 is a historical name in the United States for the region of the modern day southwestern United States that Mexico ceded to the U.S.
in the Treaty of Guadalupe Hidalgo in 1848. It had not been part of the areas east of the Rio Grande which had been claimed by the Republic of Texas, though the
Texas annexation resolution two years earlier had not specified the southern and western boundary of Texas. The Mexican Cession (529,000 sq. miles) was the
third largest acquisition of territory in US history. The largest was the Louisiana Purchase, with some 827,000 sq. miles, followed by the acquisition of Alaska
(about 586,000 sq. miles).
</item 6>

<item 7>
Ohio River
The 1768 Treaty of Fort Stanwix opened Kentucky to colonial settlement and established the Ohio River as a southern boundary for American Indian territory. In
1774, the Quebec Act restored the land east of the Mississippi River and north of the Ohio River to Quebec, in effect making the Ohio the southern boundary of
Canada. This appeased the Canadien British subjects but angered the Thirteen Colonies. Lord Dunmore's War south of the Ohio river also contributed to giving the
land north to Quebec to stop further encroachment of the British colonials on native land. During the American Revolution, in 1776 the British military engineer
John Montrésor created a map of the river showing the strategic location of Fort Pitt, including specific navigational information about the Ohio River's rapids
and tributaries in that area. However, the Treaty of Paris (1783) gave the entire Ohio Valley to the United States.
</item 7>

<item 8>
Louisiana Purchase
A dispute soon arose between Spain and the United States regarding the extent of Louisiana. The territory's boundaries had not been defined in the 1762 Treaty
of Fontainebleau that ceded it from France to Spain, nor in the 1801 Third Treaty of San Ildefonso ceding it back to France, nor the 1803 Louisiana Purchase
agreement ceding it to the United States.
</item 8>

<item 9>
Wichita City Carnegie Library Building
The Wichita City Carnegie Library Building located at 220 S. Main Street in Wichita, Kansas, Sedgwick County, Kansas, United States, is a Carnegie library built
in 1915. It was listed on the National Register of Historic Places in 1987. The two-story, limestone Beaux Arts building stands in the southwestern part of
Wichita's central business district, directly south of the old City Hall. Its façade orientation is west. The building measures approximately one hundred and
twenty-eight feet from north to south and eighty-three feet from east to west. After the completion of Wichita's present library in 1966, the Wichita City
Carnegie Library Building served as city offices and the municipal court until the Wichita Omnisphere and Science Center established its tenancy in 1976,
followed by changing tenants.
</item 9>

<item 10>
Kent Free Library
The Kent Free Library is a public Carnegie library located in Kent, Ohio, United States. It is part of the Portage Library Consortium, which includes the
Portage County Library District and Reed Memorial Library in nearby Ravenna and is a school district library associated with the Kent City School District. The
library was established in 1892 as the first use of an 1892 Ohio law that allowed municipalities under 5,000 residents to tax residents for library support.
Initially, the library was housed in a downtown Kent business block. Pittsburgh steel industrialist and philanthropist Andrew Carnegie offered the then-village
of Kent $11,500 for construction of a permanent home for the library in 1901, contingent on a suitable location and voter approval of a tax levy for
maintenance. Kent voters approved the measure and town namesake Marvin Kent donated the land. The library opened at its new location on September 26, 1903. The
library has undergone several expansions since 1903, with the latest expansion occurring in 2004–06.
</item 10>
=== END ITEM id=5d08f3e7e3d25b95 ===
