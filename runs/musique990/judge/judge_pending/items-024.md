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

=== ITEM id=b0f6058c93023180 ===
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
Reconquista
Ferdinand and Isabella completed the Reconquista with a war against the Emirate of Granada that started in 1482 and ended with Granada's surrender on January 2,
1492. The Moors in Castile previously numbered ``half a million within the realm. ''By 1492 some 100,000 had died or been enslaved, 200,000 had emigrated, and
200,000 remained in Castile. Many of the Muslim elite, including Granada's former Emir Muhammad XII, who had been given the area of the Alpujarras mountains as
a principality, found life under Christian rule intolerable and emigrated to Tlemcen in North Africa.
</item 1>

<item 2>
Sobrado, A Pobra de Trives
Sobrado (San Salvador) is a parish in A Pobra de Trives municipality, Ourense province, Galicia region of north-west Spain. It lies towards the north-east of
the province.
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
Art Annex
The Art Annex is a historic building on the campus of the University of New Mexico in Albuquerque, New Mexico. Built in 1926, it originally served as the
university's library. The building was designed by Trost & Trost and Elson H. Norris and features a Mayan-influenced hybrid form of Pueblo Revival architecture.
It was listed in the New Mexico State Register of Cultural Properties in 1975 and the National Register of Historic Places in 1988.
</item 4>

<item 5>
Catalan language
Catalan (/ˈkætəlæn/; autonym: català [kətəˈla] or [kataˈla]) is a Romance language named for its origins in Catalonia, in what is northeastern Spain and
adjoining parts of France. It is the national and only official language of Andorra, and a co-official language of the Spanish autonomous communities of
Catalonia, the Balearic Islands, and Valencia (where the language is known as Valencian, and there exist regional standards). It also has semi-official status
in the city of Alghero on the Italian island of Sardinia. It is also spoken with no official recognition in parts of the Spanish autonomous communities of
Aragon (La Franja) and Murcia (Carche), and in the historic French region of Roussillon/Northern Catalonia, roughly equivalent to the department of
Pyrénées-Orientales.
</item 5>

<item 6>
Alcuéscar
Alcuéscar is a municipality located in the province of Cáceres, Extremadura, Spain. The town is on the Silver Route (the Via de la Plata) branch of the Camino
de Santiago, the pilgrimage trail to the burial place of St. James the Apostle.
</item 6>

<item 7>
Isuerre
Isuerre is a municipality located in the province of Zaragoza, in Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 53
inhabitants.
</item 7>

<item 8>
Potes
Potes is a municipality in the autonomous community of Cantabria in Spain. It is the capital of the Comarca of Liébana and is located in the centre of it. It is
bordered to the north by Cillorigo de Liébana, to the west by Camaleño, to the south by Vega de Liébana and to the east by Cabezón de Liébana.
</item 8>

<item 9>
Casa de los Pinelo
The Casa de los Pinelo is a Renaissance building located in the centre of Seville in Spain. It houses both the Real Academia Sevillana de Buenas Letras and the
Real Academia de Bellas Artes de Santa Isabel de Hungría.
</item 9>

<item 10>
Mission San Luis Obispo de Tolosa
Father Serra sent an expedition down south to San Luis Obispo to start building the mission. On September 1, 1772, a cross was erected near San Luis Obispo
Creek and Father Junípero Serra celebrated the first mass, marking the site as the destination for yet another mission. However, briefly following the first
mass, Father Junípero Serra returned to San Diego and left the responsibility of the mission's construction to Father Jose Cavaller. Father Cavaller, five
soldiers, and two neophytes began building what is now Mission San Luis Obispo de Tolosa. Father Cavaller received help in the building of the Mission from the
local friendly tribe, the Chumash Indians. The Chumash helped construct palisades, which would serve as temporary buildings for the Mission. However, due to
several Indian tribes which were determined to get rid of European settlers, they set these buildings ablaze. Because of this, Father Cavaller was forced to
rebuild the buildings using adobe and tile structures.
</item 10>

<item 11>
Josep Domènech i Estapà
His works in Barcelona include the church of Sant Andreu del Palomar (1881, with Pere Falqués), Teatre Poliorama and Reial Acadèmia de les Ciències (1883),
Palau de la Justícia - Palace of Justice courthouse (1887-1908, with Enric Sagnier i Villavecchia), Palau Montaner, now the Delegación del Gobierno Español
(Delegation of the Spanish Government) in Barcelona (1889-1896, with Lluís Domènech i Montaner), the University of Barcelona's Faculty of Medicine (1904),
Modelo prison (1904, with Salvador Vinyals i Sabaté), the Amparo de Santa Lucía / Empar de Santa Llúcia home for the blind, which eventually became the Museu de
la Ciència de Barcelona, now known as CosmoCaixa Barcelona (1904-1909), the Fabra Observatory (1906), Catalana de Gas i electricitat building and water tower
(1908),
</item 11>

<item 12>
Gothic architecture
The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the
kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal
residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous
Conciergerie, former palace of the kings of France, in Paris.
</item 12>

<item 13>
Julio Terrazas Sandoval
Julio Terrazas Sandoval (March 7, 1936 – December 9, 2015) was a Cardinal Priest and Archbishop Emeritus of the Roman Catholic Archdiocese of Santa Cruz de la
Sierra in the Roman Catholic Church.
</item 13>

<item 14>
Saint Barthélemy
Saint Barthélemy was for many years a French commune forming part of Guadeloupe, which is an overseas region and department of France. Through a referendum in
2003, island residents sought separation from the administrative jurisdiction of Guadeloupe, and it was finally accomplished in 2007. The island of Saint
Barthélemy became an Overseas Collectivity (COM). A governing territorial council was elected for its administration, which has provided the island with a
certain degree of autonomy. The Hotel de Ville, which was the town hall, is now the Hotel de la Collectivité. A senator represents the island in Paris. St.
Barthélemy has retained its free port status.
</item 14>

<item 15>
Drassanes (Barcelona Metro)
Drassanes is a Barcelona Metro station located underneath "Portal de la Santa Madrona", just off "La Rambla" in the Ciutat Vella district of Barcelona. It is
named after the nearby "Drassanes Reials de Barcelona", the old shipyards that are now the home of the "Museu Marítim de Barcelona". It is the closest station
to the Port of Barcelona and one of the network's closest stations to the sea, and is served by TMB-operated Barcelona Metro line L3.
</item 15>

<item 16>
Urriés
Urriés is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 59
inhabitants.
</item 16>

<item 17>
Place du Colonel Fabien
The headquarters of the French Communist Party, designed by the Brazilian communist and utilitarian architect Oscar Niemeyer is located here, as is a station of
the Paris Métro. Nearby is the former location of the medieval Gibbet of Montfaucon, a multi-tiered gibbet that was for most of its history outside Paris' city
walls.
</item 17>

<item 18>
Catalan language
The ascription of Catalan to the Occitano-Romance branch of Gallo-Romance languages is not shared by all linguists and philologists, particularly among Spanish
ones, such as Ramón Menéndez Pidal.
</item 18>

<item 19>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 19>

<item 20>
Asturias Forum
On February 12, 2015, Francisco Álvarez-Cascos surprisingly announced he would not stand again as Asturias Forum's candidate and resigned to the presidency of
the party. Álvarez-Cascos was succeeded by Cristina Coto, while he went on to become the party's secretary-general.
</item 20>

<item 21>
Antonio García Torres
Antonio García Torres (born 11 October 1943) is a Mexican politician affiliated with the Institutional Revolutionary Party. As of 2014 he served as Senator of
the LVIII and LIX Legislatures of the Mexican Congress representing Michoacán.
</item 21>

<item 22>
Battle of María
The Battle of María (15 June 1809) saw a small Spanish army led by Joaquín Blake y Joyes face an Imperial French corps under Louis Gabriel Suchet. After an
inconclusive contest earlier in the day, Suchet's cavalry made a decisive charge that resulted in a French victory. Though the Spanish right wing was crushed,
the rest of Blake's army got away in fairly good order after abandoning most of its artillery. María de Huerva is located southwest of Zaragoza, Spain. The
action occurred during the Peninsular War which was part of the larger struggle known as the Napoleonic Wars.
</item 22>

<item 23>
Valencia
Valencia has experienced a surge in its cultural development during the last thirty years, exemplified by exhibitions and performances at such iconic
institutions as the Palau de la Música, the Palacio de Congresos, the Metro, the City of Arts and Sciences (Ciutat de les Arts i les Ciències), the Valencian
Museum of Enlightenment and Modernity (Museo Valenciano de la Ilustracion y la Modernidad), and the Institute of Modern Art (Instituto Valenciano de Arte
Moderno). The various productions of Santiago Calatrava, a renowned structural engineer, architect, and sculptor and of the architect Félix Candela have
contributed to Valencia's international reputation. These public works and the ongoing rehabilitation of the Old City (Ciutat Vella) have helped improve the
city's livability and tourism is continually increasing.
</item 23>

<item 24>
Valencia
The third largest city in Spain and the 24th most populous municipality in the European Union, Valencia has a population of 809,267 within its administrative
limits on a land area of 134.6 km2 (52 sq mi). The urban area of Valencia extending beyond the administrative city limits has a population of between 1,561,000
and 1,564,145. 1,705,742 or 2,300,000 or 2,516,818 people live in the Valencia metropolitan area. Between 2007 and 2008 there was a 14% increase in the foreign
born population with the largest numeric increases by country being from Bolivia, Romania and Italy.
</item 24>

<item 25>
San Miguel de Allende
San Miguel de Allende (Spanish pronunciation: (san mi'ɣel de a'ʎende)) is a city and municipality located in the far eastern part of the state of Guanajuato in
central Mexico. It is part of the macroregion of Bajío. It is 274 km (170 mi) from Mexico City, 86 km (53 mi) from Queretaro, and 97 km (60 mi) from the state
capital of Guanajuato. Historically, the town is important as being the birthplace of Mexican General Ignacio Allende, whose surname was added to the town's
name in 1826, as well as the first municipality declared independent of Spanish rule by the nascent insurgent army during the Mexican War of Independence. San
Miguel de Allende was also a critical epicenter during the historic Chichimeca War (1540 - 1590) where the Chichimeca Confederation defeated the Spanish Empire
in the initial colonization war. Today, the town is a proclaimed World Heritage Site, attracting thousands of tourists and new residents from abroad every year.
</item 25>

<item 26>
José Enrique Varela
José Enrique Varela Iglesias, 1st Marquis of San Fernando de Varela (April 17, 1891 – March 24, 1951) was a Spanish military officer noted for his role as a
Nationalist commander in the Spanish Civil War.
</item 26>

<item 27>
Aleran
Aleran was the Count of Barcelona from 848 to 852. He was also Count of Empúries and Roussillon and Margrave of Septimania together with Isembart from 849 or
850 to 852.
</item 27>

<item 28>
Aldealengua de Santa María
Aldealengua de Santa María is a municipality located in the province of Segovia, Castile and León, Spain. According to the 2004 census (INE), the municipality
has a population of 78 inhabitants.
</item 28>

<item 29>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 29>

<item 30>
Spain in the Eurovision Song Contest 1969
Spain hosted the Eurovision Song Contest 1969 at the Teatro Real in Madrid, after Massiel won the 1968 contest with "La, la, la". TVE internally selected Salomé
to represent the country at the contest. The song, "Vivo cantando", was selected through a national final.
</item 30>

<item 31>
Bordalba
Bordalba is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 92
inhabitants.
</item 31>

<item 32>
Berdejo
Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 66
inhabitants.
</item 32>

<item 33>
Jesus Varela
Jesus Y. Varela (December 18, 1927 – February 23, 2018) is a Filipino prelate of the Catholic Church. He became the Bishop Emeritus of the Roman Catholic
Diocese of Sorsogon on his retirement on April 16, 2003. He was appointed bishop of Sorsogon on November 27, 1980 Prior to that he served as the first ever
sitting Bishop of then Diocese of Ozamiz. He also served as the Auxiliary Bishop of the Roman Catholic Archdiocese of Zamboanga and titular Bishop of Tatilti.
</item 33>

<item 34>
Valencian Marxist Front
Valencian Marxist Front (in Valencian: "Front Marxista Valencià"), an underground communist group in the Valencian Community, Spain, founded in 1954 by youth
active in Lo Rat Penat. It disappeared in 1962, when its members joined either the Valencian Socialist Party or the Communist Party of Spain (later forming the
Communist Party of the Valencian Country).
</item 34>

<item 35>
Simon Sabiani
Simon Sabiani (1888 in Casamaccioli, Corsica, France – 1956 in Barcelona, Spain) was a French businessman and politician. He served as a member of the Chamber
of Deputies from 1928 to 1936.
</item 35>

<item 36>
Vicente Yáñez Pinzón
Vicente Yáñez Pinzón (; Palos de la Frontera, Spain, c. 1462 – after 1514) was a Spanish navigator, explorer, and "conquistador", the younger of the Pinzón
brothers. Along with his older brother, Martín Alonso Pinzón ("c." 1441 – "c." 1493), who captained the "Pinta", he sailed with Christopher Columbus on the
first voyage to the New World, in 1492, as captain of the "Niña".
</item 36>

<item 37>
Alejandro Llorente y Lannas
Alejandro Llorente y Lannas (Cádiz, Spain, 1814 – Madrid, Spain, 30 December 1901) was a Spanish politician, writer, journalist and historian who served as
Minister of State in 1864, in a cabinet headed by Ramón María Narváez, 1st Duke of Valencia. He was a Knight of the Golden Fleece and Knight Grand Cross of the
Order of Charles III.
</item 37>

<item 38>
Guijo de Santa Bárbara
Guijo de Santa Bárbara is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2005 census (INE), the municipality has a
population of 429 inhabitants.
</item 38>

<item 39>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 39>

<item 40>
Allegory of Industry
Allegory of Industry is a tondo painted by Francisco de Goya (c. 1805) which was one of the four paintings from a series of allegories about scientific and
economic progress (including the Allegory of Agriculture, Commerce, and Science, the latter of which has been lost), which decorated a waiting room of the
residence of Manuel Godoy, Prime Minister of Spain during the reign of Charles IV. Since 1932, the picture has been in the Museo del Prado.
</item 40>

<item 41>
Battle of Ponta Delgada
The naval Battle of Ponta Delgada, "Battle of São Miguel" or specifically the "Battle of Vila Franca do Campo" took place on 26 July 1582, off the coast of the
island of São Miguel in the Portuguese archipelago of the Azores, during the War of the Portuguese Succession. A combined corsair expedition, mainly French (an
Anglo-French fleet with Portuguese forces included), sailed against a Spanish naval force made up of Portuguese and Castilian ships, to preserve control of the
Azores under pretender António, Prior of Crato and to defend the islands from incorporation into the Iberian Union—the largest French force sent overseas before
the age of Louis XIV.
</item 41>

<item 42>
Santa Marta de Magasca
Santa Marta de Magasca is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2006 census (INE), the municipality has a
population of 252 inhabitants.
</item 42>

<item 43>
Congress of Deputies
The deputies' term of office finishes four years after their election or when the Cortes are dissolved, which can take place jointly or separately with the
dissolution of the Senate. The dissolution's right belongs to the Monarch who exercises it by request of the President of the Government after the deliberation
of the Council of Ministers and under its sole responsibility. The dissolution of the Cortes also takes place if there is a failed legislature or two months
after a failed investiture session, in this case the Sovereign dissolves the house with the countersign of the President of the Congress of Deputies. During
their mandate, the deputies have some guarantees and privileges in order to carry their responsibilities out according to Section 97 of the Spanish
Constitution.
</item 43>

<item 44>
Cuacos de Yuste
Cuacos de Yuste is a municipality in the province of Cáceres and autonomous community of Extremadura, Spain. The municipality covers an area of and as of 2011
had a population of 902 people. It is best known for the Monastery of Yuste, whence Charles V, Holy Roman Emperor, retired and died.
</item 44>

<item 45>
Polideportivo Huerta del Rey
Polideportivo Huerta del Rey is an arena located in Valladolid, Spain. It is primarily used for team handball and is the home arena of BM Atlético Valladolid
and BM Aula Cultural. From 1976 to 1985 it was the home of CB Valladolid in basketball, before moving to the Pabellón Polideportivo Pisuerga which is used by
the handball team for European matches. The arena holds 3,500 people.
</item 45>

<item 46>
São Pedro de Alva e São Paio do Mondego
São Pedro de Alva e São Paio do Mondego is a civil parish in the municipality of Penacova, Portugal. It was formed in 2013 by the merger of the former parishes
São Pedro de Alva and São Paio do Mondego. The population in 2011 was 1,818, in an area of 37.94 km².
</item 46>

<item 47>
FC Barcelona
Barcelona is one of three founding members of the Primera División that have never been relegated from the top division, along with Athletic Bilbao and Real
Madrid. In 2009, Barcelona became the first Spanish club to win the continental treble consisting of La Liga, Copa del Rey, and the UEFA Champions League, and
also became the first football club to win six out of six competitions in a single year, completing the sextuple in also winning the Spanish Super Cup, UEFA
Super Cup and FIFA Club World Cup. In 2011, the club became European champions again and won five trophies. This Barcelona team, which reached a record six
consecutive Champions League semi-finals and won 14 trophies in just four years under Pep Guardiola, is considered by some in the sport to be the greatest team
of all time. In June 2015, Barcelona became the first European club in history to achieve the continental treble twice.
</item 47>

<item 48>
Palau Güell
The Palau Güell (, ) is a mansion designed by the architect Antoni Gaudí for the industrial tycoon Eusebi Güell and built between 1886 and 1888. It is situated
on the Carrer Nou de la Rambla, in the El Raval neighbourhood of the city of Barcelona in Catalonia, Spain. It is part of the UNESCO World Heritage Site "Works
of Antoni Gaudí".
</item 48>

<item 49>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 49>

<item 50>
Galicia (Spain)
The Roman legions first entered the area under Decimus Junius Brutus in 137–136 BC, but the country was only incorporated into the Roman Empire by the time of
Augustus (29 BC – 19 BC). The Romans were interested in Galicia mainly for its mineral resources, most notably gold. Under Roman rule, most Galician hillforts
began to be – sometimes forcibly – abandoned, and Gallaeci served frequently in the Roman army as auxiliary troops. Romans brought new technologies, new travel
routes, new forms of organizing property, and a new language; latin. The Roman Empire established its control over Galicia through camps (castra) as Aquis
Querquennis, Ciadella camp or Lucus Augusti (Lugo), roads (viae) and monuments as the lighthouse known as Tower of Hercules, in Corunna, but the remoteness and
lesser interest of the country since the 2nd century of our era, when the gold mines stopped being productive, led to a lesser degree of Romanization.
</item 50>

<item 51>
Castiliscar
Castiliscar is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 395
inhabitants.
</item 51>

<item 52>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 52>

<item 53>
Pola de Siero
Pola de Siero (in Asturian and as official name La Pola Siero, and also known as La Pola colloquially) is a town in the autonomous community of Asturias on the
north coast of the Kingdom of Spain. It is the administrative capital of the municipality (concejo) of Siero. Pola de Siero is located in the centre of
Asturias, approximately 16 km east of the regional Capital Oviedo and 16 km south of Gijón.
</item 53>

<item 54>
Province of Toledo
Toledo is a province of central Spain, in the western part of the autonomous community of Castile–La Mancha. It is bordered by the provinces of Madrid, Cuenca,
Ciudad Real, Badajoz, Cáceres, and Ávila. Its capital is the city of Toledo.
</item 54>

<item 55>
Guam
Guam (i/ˈɡwɑːm/ or /ˈɡwɒm/; Chamorro: Guåhån;[needs IPA] formally the Territory of Guam) is an unincorporated and organized territory of the United States.
Located in the northwestern Pacific Ocean, Guam is one of five American territories with an established civilian government. The capital city is Hagåtña, and
the most populous city is Dededo. In 2015, 161,785 people resided on Guam. Guamanians are American citizens by birth. Guam has an area of 544 km2 (210 sq mi)
and a density of 297/km² (770/sq mi). It is the largest and southernmost of the Mariana Islands, and the largest island in Micronesia. Among its municipalities,
Mongmong-Toto-Maite has the highest density at 1,425/km² (3,691/sq mi), whereas Inarajan and Umatac have the lowest density at 47/km² (119/sq mi). The highest
point is Mount Lamlam at 406 meters (1,332 ft) above sea level.
</item 55>

<item 56>
Assut de l'Or Bridge
The Assut de l'Or Bridge (Valencian: "Pont de l'Assut de l'Or", Spanish: "Puente de la Presa del Oro") is a white single-pylon cable-stayed bridge in Valencia,
Spain designed by Valencian architect and civil engineer Santiago Calatrava and completed in December 2008. The name "l'Assut de l'Or" is Valencian for "the Dam
of the Gold" and refers to a dam that was located nearby, although locally it is referred to as "El Jamonero" (The Ham Holder) or "Pont de l'Arpa", Spanish:
"Puente del Arpa" (The Harp Bridge). Calatrava called it the Serreria Bridge.
</item 56>

<item 57>
A Coruña Airport
A Coruña Airport , formerly known as Alvedro Airport, is the airport serving the Galician city of A Coruña in northwestern Spain. The airport is located in the
municipality of Culleredo, approximately from the city center. It is a part of the network of airports managed by Aena, a Spanish state-owned company
responsible for airport management. Air traffic control is provided by Ferronats. In 2014, 988,834 passengers used the airport.
</item 57>

<item 58>
Barizo
Barizo is a fishing town in the northern part of Spain, specifically along the Costa da Morte in the province of A Coruña in the autonomous region of Galicia.
</item 58>

<item 59>
Cuevas del Drach
The Caves of Drach (modern Catalan spelling: Coves del Drac [ˈkɔβəz ðəl ˈdɾak]; Spanish: Cuevas del Drach; lit. "Dragon caves") are four great caves that are
located in the island of Majorca, Balearic Islands, Spain, extending to a depth of 25 m and reaching approximately 4 km in length. They are in the municipality
of Manacor, near the locality of Porto Cristo. They were first mentioned in a letter dated 1338. The four caves, called Black Cave, White Cave, Cave of Luis
Salvador, and Cave of the French, are connected to each other.
</item 59>

<item 60>
Paco Godia
Francisco Godia Sales, better known as Paco Godia (21 March 1921 – 28 November 1990) was a racing driver from Barcelona, Spain. He drove intermittently in
Formula One between and , participating in 14 World Championship Grands Prix and numerous non-Championship races.
</item 60>

<item 61>
Valencia
World-renowned (and city-born) architect Santiago Calatrava produced the futuristic City of Arts and Sciences (Ciutat de les Arts i les Ciències), which
contains an opera house/performing arts centre, a science museum, an IMAX cinema/planetarium, an oceanographic park and other structures such as a long covered
walkway and restaurants. Calatrava is also responsible for the bridge named after him in the centre of the city. The Music Palace (Palau De La Música) is
another noteworthy example of modern architecture in Valencia.
</item 61>

<item 62>
Napoleon
Unhappy with this change of policy by the Portuguese government, Napoleon sent an army to invade Portugal. On 17 October 1807, 24,000 French troops under
General Junot crossed the Pyrenees with Spanish cooperation and headed towards Portugal to enforce Napoleon's orders. This attack was the first step in what
would eventually become the Peninsular War, a six-year struggle that significantly sapped French strength. Throughout the winter of 1808, French agents became
increasingly involved in Spanish internal affairs, attempting to incite discord between members of the Spanish royal family. On 16 February 1808, secret French
machinations finally materialized when Napoleon announced that he would intervene to mediate between the rival political factions in the country. Marshal Murat
led 120,000 troops into Spain and the French arrived in Madrid on 24 March, where wild riots against the occupation erupted just a few weeks later. Napoleon
appointed his brother, Joseph Bonaparte, as the new King of Spain in the summer of 1808. The appointment enraged a heavily religious and conservative Spanish
population. Resistance to French aggression soon spread throughout the country.
</item 62>

<item 63>
Valencia
The city remained in the hands of Christian troops until 1102, when the Almoravids retook the city and restored the Muslim religion. Although the self-styled
'Emperor of All Spain', Alfonso VI of León and Castile, drove them from the city, he was not strong enough to hold it. The Christians set it afire before
abandoning it, and the Almoravid Masdali took possession on 5 May 1109. The event was commemorated in a poem by Ibn Khafaja in which he thanked Yusuf ibn
Tashfin for the city's liberation.The declining power of the Almoravids coincided with the rise of a new dynasty in North Africa, the Almohads, who seized
control of the peninsula from the year 1145, although their entry into Valencia was deterred by Ibn Mardanis, King of Valencia and Murcia until 1171, at which
time the city finally fell to the North Africans. The two Muslim dynasties would rule Valencia for more than a century.
</item 63>

<item 64>
Universitat (Barcelona Metro)
Universitat is a Barcelona Metro station named after Plaça de la Universitat, split between Eixample and Ciutat Vella districts of Barcelona, where the station
is located in. This square holds the historical building of Universitat de Barcelona, celebrated for its neo-gothic style. The station is accessible for
disabled persons since 1995, when Barcelona Metro line 2 opened its platforms. It is served by TMB-operated Barcelona Metro lines L1 and L2.
</item 64>

<item 65>
Santa Cruz de Moya
Santa Cruz de Moya is a municipality located in the province of Cuenca, Castile-La Mancha, Spain. According to the 2004 census (INE), the municipality has a
population of 423 inhabitants.
</item 65>

<item 66>
Sant Martí d'Empúries
Sant Martí d'Empúries is an entity of the town of L'Escala. It is located next to the ruins of Empúries or Empòrion. Ancient Greeks established the settlement
in the 6th century BC. It was the county seat until 1079 Empúries moved to Castelló d'Empúries place less exposed to attack.
</item 66>

<item 67>
Humanes de Madrid
Humanes de Madrid is a town in Spain. It is located in the Madrid Metropolitan Area, in the Community of Madrid. It had a population of 17,379 in 2008.
</item 67>

<item 68>
Carreño
Carreño is a municipality in the autonomous community of the Principality of Asturias, Spain. It is bordered by Corvera de Asturias on the west, Gozón on the
north, the Cantabrian Sea on the north and east, and Gijón on the east and south. Its capital is Candás.
</item 68>

<item 69>
Battle of Alto de los Godos
The Battle of Alto de los Godos was a battle that took place on 25 May 1813 in Maturín, Venezuela, in the Spanish colonial Viceroyalty of New Granada. It
resulted in a patriot victory against the forces of Spanish general Domingo de Monteverde.
</item 69>

<item 70>
Bustamante-class destroyer
The "Bustamante" class was a class of three destroyers of the Spanish Navy. They were built in Spain to a British design completing between 1914 and 1916. They
served until 1930–1932. The "Bustamante" class saw little service, spent mostly in a training squadron and patrolling the coasts of Spain. Compared to
contemporary foreign designs, the "Bustamante" class was considered outclassed, with poor armament and a lack of speed.
</item 70>

<item 71>
Urgell (Barcelona Metro)
Urgell is a Barcelona Metro station, named after the "Carrer del Comte d'Urgell", in the Eixample district of the city of Barcelona. The station is served by
line L1.
</item 71>

<item 72>
Louisiana Purchase
In 1798, Spain revoked the treaty allowing American use of New Orleans, greatly upsetting Americans. In 1801, Spanish Governor Don Juan Manuel de Salcedo took
over from the Marquess of Casa Calvo, and restored the American right to deposit goods. However, in 1800 Spain had ceded the Louisiana territory back to France
as part of Napoleon's secret Third Treaty of San Ildefonso. The territory nominally remained under Spanish control, until a transfer of power to France on 30
November 1803, just three weeks before the formal cession of the territory to the United States on 20 December 1803. A further ceremony was held in St. Louis a
few months later partially due to winter conditions impeding the arrival of news, Upper Louisiana, regarding the New Orleans formalities. The 9 -- 10 March 1804
event is remembered as Three Flags Day.
</item 72>

<item 73>
Galicia (Spain)
In the 3rd century it was made a province, under the name Gallaecia, which included also northern Portugal, Asturias, and a large section of what today is known
as Castile and León.
</item 73>

<item 74>
Cuevas de San Clemente
Cuevas de San Clemente is a municipality located in the province of Burgos, Castile and León, Spain. According to the 2004 census (INE), the municipality has a
population of 59 inhabitants.
</item 74>

<item 75>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 75>

<item 76>
Santiago de Cassurrães e Póvoa de Cervães
Santiago de Cassurrães e Póvoa de Cervães is a civil parish in the municipality of Mangualde, Portugal. It was formed in 2013 by the merger of the former
parishes Santiago de Cassurrães and Póvoa de Cervães. The population in 2011 was 1,414, in an area of 30.03 km².
</item 76>

<item 77>
Saint Barthélemy
Among the notable structures in the town are the three forts built by the Swedes for defense purposes. One of these forts, known as Fort Oscar (formerly Gustav
Adolph), which overlooks the sea is located on the far side of La Pointe. However, the ruins have been replaced by a modern military building which now houses
the local gendarmerie. The other fort known as Fort Karl now presents a very few ruins. The third fort built by the Swedes is the Fort Gustav, which is also
seen in ruins strewn around the weather station and the Light House. The fort built in 1787 over a hill slope has ruins of ramparts, guardhouse, munitions
depot, wood-burning oven and so forth.
</item 77>

<item 78>
Otzoloapan
Otzoloapan Municipality is a municipality located at the southeast of the State of Mexico. The name is from the Náhuatl 'Oceloapan' which means "river of
lynxes". It is located in the southwest part of the state bordering the state of Michoacán.
</item 78>

<item 79>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 79>

<item 80>
San Diego
In May 1769, Gaspar de Portolà established the Fort Presidio of San Diego on a hill near the San Diego River. It was the first settlement by Europeans in what
is now the state of California. In July of the same year, Mission San Diego de Alcalá was founded by Franciscan friars under Junípero Serra. By 1797, the
mission boasted the largest native population in Alta California, with over 1,400 neophytes living in and around the mission proper. Mission San Diego was the
southern anchor in California of the historic mission trail El Camino Real. Both the Presidio and the Mission are National Historic Landmarks.
</item 80>

<item 81>
Crown of Aragon
Crown of Aragon Corona d'Aragón (Aragonese) Corona d'Aragó (Catalan) Corona Aragonum (Latin) Corona de Aragón (Spanish) Aragoiko koroa (Basque) Composite
monarchy, confederation of kingdoms, or individual polities ruled by one king 1162 -- 1716 Standard Coat of arms Territories subject to the Crown of Aragon in
1441 Capital see Capital below Languages Official languages: Aragonese, Catalan, Latin Minority languages: Occitan, Sardinian, Corsican, Neapolitan, Sicilian,
Castilian, Basque, Greek, Maltese, Andalusian Arabic, Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism,
</item 81>

<item 82>
Layana
Layana is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 120
inhabitants.
</item 82>

<item 83>
Museu d'Art Jaume Morera
The Museu d'Art Jaume Morera (Jaume Morera Art Museum) is a museum in Lleida (Catalonia) created by the Diputació de Lleida and the Lleida City Council ("La
Paeria") with the collaboration of the painter Jaume Morera i Galícia. It is the museum of modern and contemporary art of the city of Lleida. Today is
municipally owned and receives financial support from the "Diputació de Lleida" and the Department of Culture of the Generalitat of Catalonia. Its entrance is
free.
</item 83>

<item 84>
Jaulín
Jaulín is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 307
inhabitants.
</item 84>

<item 85>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 85>

<item 86>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 86>

<item 87>
Navardún
Navardún is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 54
inhabitants.
</item 87>

<item 88>
Capitan, New Mexico
Capitan is a village in Lincoln County, New Mexico, United States, located north of the Lincoln National Forest between the Capitan and Sacramento Mountains at
an elevation of 6,530 feet (1,990 m). The population was 1,443 at the 2000 census. Capitan was founded in the 1890s and incorporated in 1941.
</item 88>

<item 89>
Treaty of Barcelona (1493)
The Treaty of Barcelona was signed on 19 January 1493 between France and the Crown of Aragon. Based on the terms of the agreement, France returned Roussillon
and Cerdagne to the Crown of Aragon. In return, the Crown of Aragon vowed to maintain neutrality during any French invasions of Italy.
</item 89>

<item 90>
Torre Mapfre
Torre Mapfre is a skyscraper in the Port Olímpic (Olympic Port), the maritime neighborhood of the Old City of Barcelona in Spain. It is named after its owner,
Mapfre, an insurance company.
</item 90>

<item 91>
Rebellion of the Alpujarras (1499–1501)
The Rebellion of the Alpujarras (1499–1501) was a series of uprisings by the Muslim population of the Kingdom of Granada, Crown of Castile (formerly, the
Emirate of Granada) against their Catholic rulers. They began in 1499 in the city of Granada in response to mass forced conversion of the Muslim population to
the Catholic faith, which were perceived as violations of the 1491 Treaty of Granada. The uprising in the city quickly died down, but it was followed by more
serious revolts in the nearby mountainous area of the Alpujarras. The Catholic forces, on some occasions led personally by King Ferdinand, succeeded in
suppressing the revolts and inflicted severe punishment on the Muslim population.
</item 91>

<item 92>
Josep Domènech i Estapà
Catalana de Gas i electricitat building and water tower (1908), the Church of Our Lady of Carmen (Església de la Mare de Déu del Carme) and Carmelite convent
(1910-1921, finished by his son Josep Domènech i Mansana) and Magoria station (1912). He also headed the construction of the Hospital Clínic (1895-1906), based
on a design by Ignasi C. Bartrolí (1881). In the town of Viladrau, he built the Hotel Bofill (1898).
</item 92>

<item 93>
Piedratajada
Piedratajada (Piedratallada or Pietallada), is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the
municipality has a population of 168 inhabitants.
</item 93>

<item 94>
Bermillo de Sayago
Bermillo de Sayago () is a municipality located in the province of Zamora, Castile and León, Spain. According to the 2009 census (INE), the municipality has a
population of 1,259 inhabitants. It works as the territorial capital of Sayago, leading this comarca but with no official status. Its central position and the
fact of a clearly higher population have given the town this role. Furthermore, the municipalities association "Sayagua" has its headquarters in Bermillo. This
organization is a "mancomunidad" that supplies services like recycling or water through the "comarca" of Sayago that could not be afforded by the so-little
towns in the area.
</item 94>

<item 95>
Genoveva Torres Morales
Saint Genoveva Torres Morales (3 January 1870 – 5 January 1956) was a Spanish Roman Catholic nun who established her own congregation known as the Daughters of
the Sacred Heart of Jesus and of the Holy Angels. She wanted her new congregation to focus on the care of all women. During her life and after her death, she
was referred to as an "Angel of Solitude".
</item 95>

<item 96>
El Granada, California
El Granada is a census-designated place (CDP) in the coastal area of northern San Mateo County, California, United States. The population was 5,467 at the 2010
census.
</item 96>

<item 97>
Navacerrada Dam
Navacerrada Dam is a reservoir at Navacerrada in the Community of Madrid, Spain. At an elevation of 1200 m, its maximum surface area is .
</item 97>

<item 98>
Rabat
The French invaded Morocco in 1912 and established a protectorate. The French administrator of Morocco, General Hubert Lyautey, decided to relocate the
country's capital from Fez to Rabat. Among other factors, rebellious citizens had made Fez an unstable place. Sultan Moulay Youssef followed the decision of the
French and moved his residence to Rabat. In 1913, Gen. Lyautey hired Henri Prost who designed the Ville Nouvelle (Rabat's modern quarter) as an administrative
sector. When Morocco achieved independence in 1955, Mohammed V, the then King of Morocco, chose to have the capital remain at Rabat.
</item 98>

<item 99>
Monastery of la Murta
The Monastery of Santa Maria de la Murta is a former monastery of the order of the Hieronymites located in the Valley of La Murta in Alzira (Valencia), Spain.
</item 99>

<item 100>
Monastery of Aguas Vivas
The Monastery of Santa María de Aguas Vivas, located in the municipality of Carcaixent (Valencia), Spain, is a religious building dating back to the 13th
century.
</item 100>
=== END ITEM id=b0f6058c93023180 ===

=== ITEM id=1f999eab2014fa50 ===
Gold sentences and facts:
Sentence 0: President McKinley signed a joint Congressional resolution demanding Spanish withdrawal and authorizing the President to use military force to help Cuba gain independence on April 20, 1898.. In response, Spain severed diplomatic relations with the United States on April 21. On the same day, the U.S. Navy began a blockade of Cuba. On April 23, Spain stated that it would declare war if the US forces invaded its territory. On April 25, the U.S. Congress declared that a state of war between the U.S. and Spain had de facto existed since April 21, the day the blockade of Cuba had begun. The United States sent an ultimatum to Spain demanding that it surrender control of Cuba, but due to Spain not replying soon enough, the United States had assumed Spain had ignored the ultimatum and continued to occupy Cuba.
  Fact 0.0: President McKinley signed a joint Congressional resolution on April 20, 1898.
  Fact 0.1: The joint Congressional resolution demanded Spanish withdrawal.
  Fact 0.2: The joint Congressional resolution authorized the President to use military force to help Cuba gain independence.
  Fact 0.3: Spain severed diplomatic relations with the United States on April 21.
  Fact 0.4: On April 21, the U.S. Navy began a blockade of Cuba.
  Fact 0.5: On April 23, Spain stated that it would declare war if the US forces invaded its territory.
  Fact 0.6: On April 25, the U.S. Congress declared that a state of war between the U.S. and Spain had de facto existed since April 21.
  Fact 0.7: The de facto state of war dated from the day the blockade of Cuba had begun.
  Fact 0.8: The United States sent an ultimatum to Spain demanding that it surrender control of Cuba.
  Fact 0.9: Because Spain did not reply soon enough, the United States assumed Spain had ignored the ultimatum.
  Fact 0.10: The United States continued to occupy Cuba.
Sentence 1: Glumpers is a CG animated television series by Motion Pictures, S.A.(Spain) co-produced with Televisió de Catalunya. The series currently consists of one season, which has 104 episodes of 2 minutes each.
  Fact 1.0: Glumpers is a CG animated television series by Motion Pictures, S.A. (Spain).
  Fact 1.1: Glumpers was co-produced with Televisió de Catalunya.
  Fact 1.2: The Glumpers series currently consists of one season.
  Fact 1.3: The season of Glumpers has 104 episodes.
  Fact 1.4: Each Glumpers episode is 2 minutes long.

Retrieved items:
<item 1>
Declaration of war by the United States
The last time the United States declared war on any nation was in 1942, when war was declared against Axis - allied Hungary, Bulgaria, and Romania, because
President Franklin Roosevelt thought it was improper to engage in hostilities against a country without a declaration of war. Since then, every American
president has used military force without a declaration of war.
</item 1>

<item 2>
Declaration of war by the United States
For the United States, Article One, Section Eight of the Constitution says ``Congress shall have power to... declare War ''. However, that passage provides no
specific format for what form legislation must have in order to be considered a`` declaration of war'' nor does the Constitution itself use this term. In the
courts, the United States Court of Appeals for the First Circuit, in Doe v. Bush, said: ``(T) he text of the October Resolution itself spells out justifications
for a war and frames itself as an 'authorization' of such a war. ''in effect saying an authorization suffices for declaration and what some may view as a formal
Congressional`` Declaration of War'' was not required by the Constitution.
</item 2>

<item 3>
Glumpers
Glumpers is a CG animated television series by Motion Pictures, S.A.(Spain) co-produced with Televisió de Catalunya. The series currently consists of one
season, which has 104 episodes of 2 minutes each.
</item 3>

<item 4>
Declaration of war by the United States
The United States has formally declared war against foreign nations five separate times, each upon prior request by the President of the United States. Four of
those five declarations came after hostilities had begun. James Madison reported that in the Federal Convention of 1787, the phrase ``make war ''was changed
to`` declare war'' in order to leave to the Executive the power to repel sudden attacks but not to commence war without the explicit approval of Congress.
Debate continues as to the legal extent of the President's authority in this regard. Public opposition to American involvement in foreign wars, particularly
during the 1930s, was expressed as support for a Constitutional Amendment that would require a national referendum on a declaration of war. Several
Constitutional Amendments, such as the Ludlow Amendment, have been proposed that would require a national referendum on a declaration of war.
</item 4>

<item 5>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message to the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high - security level
assigned to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the
U.S. Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United
States, bringing the United States fully into World War II.
</item 5>

<item 6>
United States declaration of war upon Germany (1941)
December 11, 1941, the United States Congress declared war upon Germany (Pub. L. 77 -- 331, Sess. 1, ch. 564, 55 Stat. 796), hours after Germany declared war on
the United States after the Japanese attack on Pearl Harbor. The vote was 88 -- 0 in the Senate and 393 -- 0 in the House.
</item 6>

<item 7>
United States declaration of war on Germany (1917)
On April 2, 1917, President Woodrow Wilson asked a special joint session of the United States Congress for a declaration of war against the German Empire.
Congress responded with the declaration on April 6.
</item 7>

<item 8>
Gleiwitz incident
The Gleiwitz incident was a part of a larger operation carried out by Abwehr and SS forces. Other orchestrated incidents were conducted along the Polish-German
border at the same time as the Gleiwitz attack, such as a house burning in the Polish Corridor and spurious propaganda. The project was called Operation Himmler
and comprised incidents giving the appearance of Polish aggression against Germany. German newspapers and politicians, including Adolf Hitler, had made
accusations against Polish authorities for months before the 1939 invasion of organising or tolerating violent ethnic cleansing of ethnic Germans living in
Poland. On 1 September 1939, the day following the Gleiwitz attack, Germany launched Fall Weiss (Case White) the invasion of Poland, which precipitated World
War II in Europe. Hitler cited the border incidents in a speech in the Reichstag on the same day, with three of them called very serious, as justification for
his invasion of Poland. Hitler had told his generals on 22 August, "I will provide a propagandistic casus belli. Its credibility doesn't matter. The victor will
not be asked whether he told the truth".
</item 8>

<item 9>
United States declaration of war on Japan
On December 8, 1941, the United States Congress declared war (Public Law 77 - 328, 55 STAT 795) on the Empire of Japan in response to that country's surprise
attack on Pearl Harbor the prior day. It was formulated an hour after the Infamy Speech of US President Franklin D. Roosevelt. Japan had sent a message for the
United States to its embassy in Washington earlier, but because of problems at the embassy in decoding the very long message -- the high security level assigned
to the declaration meant that only personnel with very high clearances could decode it, which slowed down the process -- it was not delivered to the U.S.
Secretary of State until after the Pearl Harbor attack. Following the U.S. declaration, Japan's allies, Germany and Italy, declared war on the United States,
bringing the United States fully into World War II.
</item 9>

<item 10>
Military history of the United States during World War II
Following the attack on Pearl Harbor, President Roosevelt officially pronounced 7 December 1941, as ``a date which will live in infamy ''and asked for a
declaration of war on Japan before a joint session of Congress on 8 December 1941. The motion passed with only one vote against it, in both chambers. Just three
days later, on 11 December 1941 Adolf Hitler declared war on the United States, and had already remarked on the evening of the date of the Japanese attack
that`` We ca n't lose the war at all. We now have an ally which has never been conquered in 3,000 years''.
</item 10>
=== END ITEM id=1f999eab2014fa50 ===
