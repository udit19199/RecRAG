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

=== ITEM id=756561507641a930 ===
Gold sentences and facts:
Sentence 0: Piedratajada (Piedratallada or Pietallada), is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 168 inhabitants.
  Fact 0.0: Piedratajada is also called Piedratallada or Pietallada.
  Fact 0.1: Piedratajada is a municipality located in the province of Zaragoza, Aragon, Spain.
  Fact 0.2: According to the 2004 census (INE), Piedratajada has a population of 168 inhabitants.
Sentence 1: Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and with him the rule of the House of Barcelona came to an end.
  Fact 1.0: Martin the Humane was born 29 July 1356.
  Fact 1.1: Martin the Humane died 31 May 1410.
  Fact 1.2: Martin the Humane was also called the Elder and the Ecclesiastic.
  Fact 1.3: Martin the Humane was King of Aragon, Valencia, Sardinia and Corsica.
  Fact 1.4: Martin the Humane was Count of Barcelona from 1396.
  Fact 1.5: Martin the Humane was King of Sicily from 1409 (as Martin II).
  Fact 1.6: Martin the Humane failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna.
  Fact 1.7: With the failure to secure Frederic's accession, the rule of the House of Barcelona came to an end.
Sentence 2: The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous Conciergerie, former palace of the kings of France, in Paris.
  Fact 2.0: The Palais des Papes in Avignon is the best complete large royal palace.
  Fact 2.1: The Royal palace of Olite is also among the best complete large royal palaces.
  Fact 2.2: The Palais des Papes and the Royal palace of Olite were built during the 13th and 14th centuries.
  Fact 2.3: The Palais des Papes and the Royal palace of Olite were built for the kings of Navarre.
  Fact 2.4: The Malbork Castle was built for the master of the Teutonic order.
  Fact 2.5: The Malbork Castle is an example of Brick Gothic architecture.
  Fact 2.6: The Doge's Palace of Venice is a partial survival of a former royal residence.
  Fact 2.7: The Palau de la Generalitat in Barcelona is a partial survival of a former royal residence.
  Fact 2.8: The Palau de la Generalitat in Barcelona was built in the 15th century for the kings of Aragon.
  Fact 2.9: The Conciergerie is a partial survival of a former royal residence.
  Fact 2.10: The Conciergerie is a famous former palace of the kings of France, in Paris.

Retrieved items:
<item 1>
Drassanes (Barcelona Metro)
Drassanes is a Barcelona Metro station located underneath "Portal de la Santa Madrona", just off "La Rambla" in the Ciutat Vella district of Barcelona. It is
named after the nearby "Drassanes Reials de Barcelona", the old shipyards that are now the home of the "Museu Marítim de Barcelona". It is the closest station
to the Port of Barcelona and one of the network's closest stations to the sea, and is served by TMB-operated Barcelona Metro line L3.
</item 1>

<item 2>
Mortara, Lombardy
Mortara is a town and "comune" in the region of Lombardy, Italy. It lies between the Agogna and Terdoppio rivers, in the historical district known as Lomellina,
a rice-growing agricultural center. It received the honorary title of city with a royal decree in 1706.
</item 2>

<item 3>
Catalan language
Catalan (/ˈkætəlæn/; autonym: català [kətəˈla] or [kataˈla]) is a Romance language named for its origins in Catalonia, in what is northeastern Spain and
adjoining parts of France. It is the national and only official language of Andorra, and a co-official language of the Spanish autonomous communities of
Catalonia, the Balearic Islands, and Valencia (where the language is known as Valencian, and there exist regional standards). It also has semi-official status
in the city of Alghero on the Italian island of Sardinia. It is also spoken with no official recognition in parts of the Spanish autonomous communities of
Aragon (La Franja) and Murcia (Carche), and in the historic French region of Roussillon/Northern Catalonia, roughly equivalent to the department of
Pyrénées-Orientales.
</item 3>

<item 4>
Sobrado, A Pobra de Trives
Sobrado (San Salvador) is a parish in A Pobra de Trives municipality, Ourense province, Galicia region of north-west Spain. It lies towards the north-east of
the province.
</item 4>

<item 5>
Mälartorget
Mälartorget () is a public square in Gamla stan, the old town in central Stockholm, Sweden, named after its location on the western waterfront of the old town
facing Lake Mälaren. Connected to the square are the streets and alleys Munkbrogatan, Schönfeldts Gränd, Tyska Brinken, and Lejonstedts Gränd, while the traffic
route Munkbroleden separates its from the quay. The main exit of the Gamla stan metro station is located on Mälartorget.
</item 5>

<item 6>
Bordalba
Bordalba is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 92
inhabitants.
</item 6>

<item 7>
Valencian Marxist Front
Valencian Marxist Front (in Valencian: "Front Marxista Valencià"), an underground communist group in the Valencian Community, Spain, founded in 1954 by youth
active in Lo Rat Penat. It disappeared in 1962, when its members joined either the Valencian Socialist Party or the Communist Party of Spain (later forming the
Communist Party of the Valencian Country).
</item 7>

<item 8>
The Entombment (Titian, 1559)
The Entombment is a 1559 painting by Titian, commissioned by Philip II of Spain. In this painting, Tizian uses the mature style characterized by the use of
broad brushwork and brilliant colours. The figure holding Christ body is Nicodemus, the Jewish elder that secretly visited Jesus at night to learn about his
teachings. The figure of Nicodemus bears the traits of the artist himself. This could have been inspired by Michelangelo's idea in his unfinished Pietà from
1550, depicting himself as Nicodemus, supporting the body of Christ displayed in the Cathedral in Florence. The stone sarcophagus where Christ body is placed is
decorated with depictions of Cain and Abel and the Sacrifice of Isaac - themes that according to the Christian faith predicted the sacrifice of Jesus.
</item 8>

<item 9>
Crown of Aragon
Crown of Aragon Corona d'Aragón (Aragonese) Corona d'Aragó (Catalan) Corona Aragonum (Latin) Corona de Aragón (Spanish) Aragoiko koroa (Basque) Composite
monarchy, confederation of kingdoms, or individual polities ruled by one king 1162 -- 1716 Standard Coat of arms Territories subject to the Crown of Aragon in
1441 Capital see Capital below Languages Official languages: Aragonese, Catalan, Latin Minority languages: Occitan, Sardinian, Corsican, Neapolitan, Sicilian,
Castilian, Basque, Greek, Maltese, Andalusian Arabic, Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism,
</item 9>

<item 10>
Paris
Montmartre gained its name from the martyrdom of Saint Denis, first bishop of Paris, atop the Mons Martyrum, "Martyr's mound", in 250.
</item 10>

<item 11>
Battle of Ponta Delgada
The naval Battle of Ponta Delgada, "Battle of São Miguel" or specifically the "Battle of Vila Franca do Campo" took place on 26 July 1582, off the coast of the
island of São Miguel in the Portuguese archipelago of the Azores, during the War of the Portuguese Succession. A combined corsair expedition, mainly French (an
Anglo-French fleet with Portuguese forces included), sailed against a Spanish naval force made up of Portuguese and Castilian ships, to preserve control of the
Azores under pretender António, Prior of Crato and to defend the islands from incorporation into the Iberian Union—the largest French force sent overseas before
the age of Louis XIV.
</item 11>

<item 12>
Valencia
On 9 July 2006, during Mass at Valencia's Cathedral, Our Lady of the Forsaken Basilica, Pope Benedict XVI used, at the World Day of Families, the Santo Caliz, a
1st-century Middle-Eastern artifact that some Catholics believe is the Holy Grail. It was supposedly brought to that church by Emperor Valerian in the 3rd
century, after having been brought by St. Peter to Rome from Jerusalem. The Santo Caliz (Holy Chalice) is a simple, small stone cup. Its base was added in
Medieval Times and consists of fine gold, alabaster and gem stones.
</item 12>

<item 13>
FC Barcelona
Barcelona is one of three founding members of the Primera División that have never been relegated from the top division, along with Athletic Bilbao and Real
Madrid. In 2009, Barcelona became the first Spanish club to win the continental treble consisting of La Liga, Copa del Rey, and the UEFA Champions League, and
also became the first football club to win six out of six competitions in a single year, completing the sextuple in also winning the Spanish Super Cup, UEFA
Super Cup and FIFA Club World Cup. In 2011, the club became European champions again and won five trophies. This Barcelona team, which reached a record six
consecutive Champions League semi-finals and won 14 trophies in just four years under Pep Guardiola, is considered by some in the sport to be the greatest team
of all time. In June 2015, Barcelona became the first European club in history to achieve the continental treble twice.
</item 13>

<item 14>
Martin of Aragon
Martin the Humane (29 July 1356 – 31 May 1410), also called the Elder and the Ecclesiastic, was King of Aragon, Valencia, Sardinia and Corsica and Count of
Barcelona from 1396 and King of Sicily from 1409 (as Martin II). He failed to secure the accession of his illegitimate grandson, Frederic, Count of Luna, and
with him the rule of the House of Barcelona came to an end.
</item 14>

<item 15>
Valencia
The city went through serious troubles in the mid-fourteenth century. On the one hand were the decimation of the population by the Black Death of 1348 and
subsequent years of epidemics — and on the other, the series of wars and riots that followed. Among these were the War of the Union, a citizen revolt against
the excesses of the monarchy, led by Valencia as the capital of the kingdom — and the war with Castile, which forced the hurried raising of a new wall to resist
Castilian attacks in 1363 and 1364. In these years the coexistence of the three communities that occupied the city—Christian, Jewish and Muslim — was quite
contentious. The Jews who occupied the area around the waterfront had progressed economically and socially, and their quarter gradually expanded its boundaries
at the expense of neighbouring parishes. Meanwhile, Muslims who remained in the city after the conquest were entrenched in a Moorish neighbourhood next to the
present-day market Mosen Sorel. In 1391 an uncontrolled mob attacked the Jewish quarter, causing its virtual disappearance and leading to the forced conversion
of its surviving members to Christianity. The Muslim quarter was attacked during a similar tumult among the populace in 1456, but the consequences were minor.
</item 15>

<item 16>
Alcuéscar
Alcuéscar is a municipality located in the province of Cáceres, Extremadura, Spain. The town is on the Silver Route (the Via de la Plata) branch of the Camino
de Santiago, the pilgrimage trail to the burial place of St. James the Apostle.
</item 16>

<item 17>
Château de Chalmazel
The Château de Chalmazel, or Château des Talaru is a castle situated in the "commune" of Chalmazel, in the Loire "département" of France. It is located in the
Haut-Forez, between the towns of Saint-Étienne and Thiers. Its name in medieval times was "Saint-Jehan-des-Neiges". The castle dominates the valley of the
Lignon and it was built to be an impregnable fortress on the instructions of the Count of Forez.
</item 17>

<item 18>
Napoleon
Unhappy with this change of policy by the Portuguese government, Napoleon sent an army to invade Portugal. On 17 October 1807, 24,000 French troops under
General Junot crossed the Pyrenees with Spanish cooperation and headed towards Portugal to enforce Napoleon's orders. This attack was the first step in what
would eventually become the Peninsular War, a six-year struggle that significantly sapped French strength. Throughout the winter of 1808, French agents became
increasingly involved in Spanish internal affairs, attempting to incite discord between members of the Spanish royal family. On 16 February 1808, secret French
machinations finally materialized when Napoleon announced that he would intervene to mediate between the rival political factions in the country. Marshal Murat
led 120,000 troops into Spain and the French arrived in Madrid on 24 March, where wild riots against the occupation erupted just a few weeks later. Napoleon
appointed his brother, Joseph Bonaparte, as the new King of Spain in the summer of 1808. The appointment enraged a heavily religious and conservative Spanish
population. Resistance to French aggression soon spread throughout the country.
</item 18>

<item 19>
Urgell (Barcelona Metro)
Urgell is a Barcelona Metro station, named after the "Carrer del Comte d'Urgell", in the Eixample district of the city of Barcelona. The station is served by
line L1.
</item 19>

<item 20>
Inter Club d'Escaldes
Inter Club d'Escaldes was founded in Escaldes-Engordany in 1991 and being founder member of Primera Divisió in 1995, the Premier League of Andorra. The club was
playing since then in the top flight until April 2015 when the team was relegated after finishing 8th in the regular league. The club returned in Primera
Divisió after two seasons, in May 2017.
</item 20>

<item 21>
Universitat (Barcelona Metro)
Universitat is a Barcelona Metro station named after Plaça de la Universitat, split between Eixample and Ciutat Vella districts of Barcelona, where the station
is located in. This square holds the historical building of Universitat de Barcelona, celebrated for its neo-gothic style. The station is accessible for
disabled persons since 1995, when Barcelona Metro line 2 opened its platforms. It is served by TMB-operated Barcelona Metro lines L1 and L2.
</item 21>

<item 22>
Jardin botanique de Bordeaux
The Jardin botanique de Bordeaux (0.5 hectares) is a municipal botanical garden located at Place Bardineau, Bordeaux, Gironde, Aquitaine, France; it is open
daily without charge. This historic garden has been recently supplemented by the Jardin botanique de la Bastide, located across the river.
</item 22>

<item 23>
Valencia
The third largest city in Spain and the 24th most populous municipality in the European Union, Valencia has a population of 809,267 within its administrative
limits on a land area of 134.6 km2 (52 sq mi). The urban area of Valencia extending beyond the administrative city limits has a population of between 1,561,000
and 1,564,145. 1,705,742 or 2,300,000 or 2,516,818 people live in the Valencia metropolitan area. Between 2007 and 2008 there was a 14% increase in the foreign
born population with the largest numeric increases by country being from Bolivia, Romania and Italy.
</item 23>

<item 24>
Aldealengua de Santa María
Aldealengua de Santa María is a municipality located in the province of Segovia, Castile and León, Spain. According to the 2004 census (INE), the municipality
has a population of 78 inhabitants.
</item 24>

<item 25>
Alejandro Llorente y Lannas
Alejandro Llorente y Lannas (Cádiz, Spain, 1814 – Madrid, Spain, 30 December 1901) was a Spanish politician, writer, journalist and historian who served as
Minister of State in 1864, in a cabinet headed by Ramón María Narváez, 1st Duke of Valencia. He was a Knight of the Golden Fleece and Knight Grand Cross of the
Order of Charles III.
</item 25>

<item 26>
Province of Toledo
Toledo is a province of central Spain, in the western part of the autonomous community of Castile–La Mancha. It is bordered by the provinces of Madrid, Cuenca,
Ciudad Real, Badajoz, Cáceres, and Ávila. Its capital is the city of Toledo.
</item 26>

<item 27>
Barizo
Barizo is a fishing town in the northern part of Spain, specifically along the Costa da Morte in the province of A Coruña in the autonomous region of Galicia.
</item 27>

<item 28>
Josep Domènech i Estapà
His works in Barcelona include the church of Sant Andreu del Palomar (1881, with Pere Falqués), Teatre Poliorama and Reial Acadèmia de les Ciències (1883),
Palau de la Justícia - Palace of Justice courthouse (1887-1908, with Enric Sagnier i Villavecchia), Palau Montaner, now the Delegación del Gobierno Español
(Delegation of the Spanish Government) in Barcelona (1889-1896, with Lluís Domènech i Montaner), the University of Barcelona's Faculty of Medicine (1904),
Modelo prison (1904, with Salvador Vinyals i Sabaté), the Amparo de Santa Lucía / Empar de Santa Llúcia home for the blind, which eventually became the Museu de
la Ciència de Barcelona, now known as CosmoCaixa Barcelona (1904-1909), the Fabra Observatory (1906), Catalana de Gas i electricitat building and water tower
(1908),
</item 28>

<item 29>
Julio Terrazas Sandoval
Julio Terrazas Sandoval (March 7, 1936 – December 9, 2015) was a Cardinal Priest and Archbishop Emeritus of the Roman Catholic Archdiocese of Santa Cruz de la
Sierra in the Roman Catholic Church.
</item 29>

<item 30>
Pantheon, Rome
The Pantheon (/ ˈpænθiən / or US: / ˈpænθiɒn /; Latin: Pantheum, from Greek Πάνθειον Pantheion, ``(temple) of all the gods '') is a former Roman temple, now a
church, in Rome, Italy, on the site of an earlier temple commissioned by Marcus Agrippa during the reign of Augustus (27 BC -- 14 AD). The present building was
completed by the emperor Hadrian and probably dedicated about 126 AD. He retained Agrippa's original inscription, which has caused confusion over its date of
construction as the original Pantheon burned down, so it is not certain when the present one was built.
</item 30>

<item 31>
Guijo de Santa Bárbara
Guijo de Santa Bárbara is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2005 census (INE), the municipality has a
population of 429 inhabitants.
</item 31>

<item 32>
Mission San Juan Capistrano
Founding priest (s) Fermín Lasuén (1st) Father Presidente Junípero Serra and Gregório Amúrrio (2nd) Founding Order Seventh Military district First Native tribe
(s) Spanish name (s) Acjachemen Juaneño Native place name (s) Quanís Savit, Sajavit Baptisms 4,340 Confirmations 1,182 Marriages 1,153 Burials 3,126 Neophyte
population 900 Secularized 1833 Returned to the Church 1865 Governing body Roman Catholic Diocese of Orange Current use Chapel / Museum U.S. National Register
of Historic Places Designated September 3, 1971 Reference no. 71000170 California Historical Landmark Reference no. # 200 Website http://www.missionsjc.com
</item 32>

<item 33>
Potes
Potes is a municipality in the autonomous community of Cantabria in Spain. It is the capital of the Comarca of Liébana and is located in the centre of it. It is
bordered to the north by Cillorigo de Liébana, to the west by Camaleño, to the south by Vega de Liébana and to the east by Cabezón de Liébana.
</item 33>

<item 34>
San Diego
In May 1769, Gaspar de Portolà established the Fort Presidio of San Diego on a hill near the San Diego River. It was the first settlement by Europeans in what
is now the state of California. In July of the same year, Mission San Diego de Alcalá was founded by Franciscan friars under Junípero Serra. By 1797, the
mission boasted the largest native population in Alta California, with over 1,400 neophytes living in and around the mission proper. Mission San Diego was the
southern anchor in California of the historic mission trail El Camino Real. Both the Presidio and the Mission are National Historic Landmarks.
</item 34>

<item 35>
Monastery of la Murta
The Monastery of Santa Maria de la Murta is a former monastery of the order of the Hieronymites located in the Valley of La Murta in Alzira (Valencia), Spain.
</item 35>

<item 36>
Governor-General of the Philippines
Governor - General of the Philippines Residence Fort San Pedro (1565 -- 1572) Palacio del Gobernador (1572 -- 1863) Malacañang Palace (1863 -- 1945) Mansion
House (1942 -- 1945) Appointer Viceroy of New Spain Monarch of Spain Monarch of Great Britain President of the United States Emperor of Japan Precursor Various,
the barangay system Formation 27 April 1565 First holder Miguel López de Legazpi (under Spain) Dawsonne Drake (under Great Britain) Wesley Merritt (under the
United States) Masaharu Homma (under Japan) Final holder Diego de los Ríos (under Spain) Dawsonne Drake (under Great Britain) Frank Murphy (under the United
States) Tomoyuki Yamashita (under Japan) Abolished 6 October 1945 Succession President of the Philippines
</item 36>

<item 37>
Gallaratese
Gallaratese is a district ("quartiere") of Milan, Italy, part of the Zone 8 administrative division of the city. It is located about 7 km north-west of the city
centre. It borders on the "comune" of Pero to the north and on the districts of Trenno to the west and Lampugnano to the south; to the east, its ideal border is
the eponymous street, which in turn is named after Gallarate, the town it leads to.
</item 37>

<item 38>
Paco Godia
Francisco Godia Sales, better known as Paco Godia (21 March 1921 – 28 November 1990) was a racing driver from Barcelona, Spain. He drove intermittently in
Formula One between and , participating in 14 World Championship Grands Prix and numerous non-Championship races.
</item 38>

<item 39>
Torre Mapfre
Torre Mapfre is a skyscraper in the Port Olímpic (Olympic Port), the maritime neighborhood of the Old City of Barcelona in Spain. It is named after its owner,
Mapfre, an insurance company.
</item 39>

<item 40>
Josip Broz Tito
Tito was interred in a mausoleum in Belgrade, which forms part of a memorial complex in the grounds of the Museum of Yugoslav History (formerly called "Museum
25 May" and "Museum of the Revolution"). The actual mausoleum is called House of Flowers (Kuća Cveća) and numerous people visit the place as a shrine to "better
times". The museum keeps the gifts Tito received during his presidency. The collection also includes original prints of Los Caprichos by Francisco Goya, and
many others. The Government of Serbia has planned to merge it into the Museum of the History of Serbia. At the time of his death, speculation began about
whether his successors could continue to hold Yugoslavia together. Ethnic divisions and conflict grew and eventually erupted in a series of Yugoslav wars a
decade after his death.
</item 40>

<item 41>
Sant Martí d'Empúries
Sant Martí d'Empúries is an entity of the town of L'Escala. It is located next to the ruins of Empúries or Empòrion. Ancient Greeks established the settlement
in the 6th century BC. It was the county seat until 1079 Empúries moved to Castelló d'Empúries place less exposed to attack.
</item 41>

<item 42>
Mosaic
Some of the best examples of later Islamic mosaics were produced in Moorish Spain. The golden mosaics in the mihrab and the central dome of the Great Mosque in
Corduba have a decidedly Byzantine character. They were made between 965 and 970 by local craftsmen, supervised by a master mosaicist from Constantinople, who
was sent by the Byzantine Emperor to the Umayyad Caliph of Spain. The decoration is composed of colorful floral arabesques and wide bands of Arab calligraphy.
The mosaics were purported to evoke the glamour of the Great Mosque in Damascus, which was lost for the Umayyad family.
</item 42>

<item 43>
Catalan language
The ascription of Catalan to the Occitano-Romance branch of Gallo-Romance languages is not shared by all linguists and philologists, particularly among Spanish
ones, such as Ramón Menéndez Pidal.
</item 43>

<item 44>
Battle of María
The Battle of María (15 June 1809) saw a small Spanish army led by Joaquín Blake y Joyes face an Imperial French corps under Louis Gabriel Suchet. After an
inconclusive contest earlier in the day, Suchet's cavalry made a decisive charge that resulted in a French victory. Though the Spanish right wing was crushed,
the rest of Blake's army got away in fairly good order after abandoning most of its artillery. María de Huerva is located southwest of Zaragoza, Spain. The
action occurred during the Peninsular War which was part of the larger struggle known as the Napoleonic Wars.
</item 44>

<item 45>
Piz d'Arbeola
Piz d'Arbeola (2,600 m) is a mountain of the Lepontine Alps, south of San Bernardino in the canton of Graubünden. It lies between the Val Calanca and the Val
Mesolcina, north of Piz Pian Grand.
</item 45>

<item 46>
Layana
Layana is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 120
inhabitants.
</item 46>

<item 47>
San Pietro in Montorio
The Church of San Pietro in Montorio was built on the site of an earlier 9th-century church dedicated to Saint Peter on Rome's Janiculum hill. It serves as a
shrine, marking the supposed site of St. Peter's crucifixion.
</item 47>

<item 48>
Mission San Carlos Borromeo de Carmelo
1770 Founding priest (s) Father Presidente Junípero Serra Founding Order Second Headquarters of the Alta California Mission System 1771 -- 1815; 1819 -- 1824;
1827 -- 1830 Military district Third Native tribe (s) Spanish name (s) Esselen, Ohlone Costeño Native place name (s) Ekheya Baptisms 3,827 Marriages 1,032
Burials 2,837 Secularized 1834 Returned to the Church 1859 Governing body Roman Catholic Diocese of Monterey Current use Parish Church / Minor Basilica U.S.
National Register of Historic Places Official name: Carmel Mission Designated October 15, 1966 Reference no. 66000214 U.S. National Historic Landmark Designated
October 9, 1960 California Historical Landmark Reference no. 135 Website http://carmelmission.org
</item 48>

<item 49>
Alatri Cathedral
Alatri Cathedral, otherwise the Basilica of Saint Paul (; "Basilica concattedrale di San Paolo apostolo"), is a Roman Catholic cathedral in Alatri, Lazio,
Italy, dedicated to Saint Paul. It was formerly the cathedral of the Diocese of Alatri. Since 30 September 1986 it has been a co-cathedral of the Diocese of
Anagni-Alatri. Pope Pius XII declared it a basilica minor on 10 September 1950.
</item 49>

<item 50>
Joan Llimona
Joan Llimona i Bruguera (1860-1926) was a Spanish artist who rose to popularity at end of the Romantic movement in Europe, Llimona was a key contributor to the
modernist movement Llimona was born in Barcelona in 1860 and died in 1926 in his hometown of Barcelona. Despite his brief life, Llimona made a lasting impact on
the modernist movement in European art during the early 20th century. Deeply influenced by religion, many of Llimona's works deal with religious scenes and
beliefs and subsequently communicate often controversial religious messages.
</item 50>

<item 51>
Cuevas del Drach
The Caves of Drach (modern Catalan spelling: Coves del Drac [ˈkɔβəz ðəl ˈdɾak]; Spanish: Cuevas del Drach; lit. "Dragon caves") are four great caves that are
located in the island of Majorca, Balearic Islands, Spain, extending to a depth of 25 m and reaching approximately 4 km in length. They are in the municipality
of Manacor, near the locality of Porto Cristo. They were first mentioned in a letter dated 1338. The four caves, called Black Cave, White Cave, Cave of Luis
Salvador, and Cave of the French, are connected to each other.
</item 51>

<item 52>
Polideportivo Huerta del Rey
Polideportivo Huerta del Rey is an arena located in Valladolid, Spain. It is primarily used for team handball and is the home arena of BM Atlético Valladolid
and BM Aula Cultural. From 1976 to 1985 it was the home of CB Valladolid in basketball, before moving to the Pabellón Polideportivo Pisuerga which is used by
the handball team for European matches. The arena holds 3,500 people.
</item 52>

<item 53>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 53>

<item 54>
Valencia
Valencia has experienced a surge in its cultural development during the last thirty years, exemplified by exhibitions and performances at such iconic
institutions as the Palau de la Música, the Palacio de Congresos, the Metro, the City of Arts and Sciences (Ciutat de les Arts i les Ciències), the Valencian
Museum of Enlightenment and Modernity (Museo Valenciano de la Ilustracion y la Modernidad), and the Institute of Modern Art (Instituto Valenciano de Arte
Moderno). The various productions of Santiago Calatrava, a renowned structural engineer, architect, and sculptor and of the architect Félix Candela have
contributed to Valencia's international reputation. These public works and the ongoing rehabilitation of the Old City (Ciutat Vella) have helped improve the
city's livability and tourism is continually increasing.
</item 54>

<item 55>
Escó
Escó, or in local Aragonese Esco, is an almost deserted village in the region of Jacetania, province of Zaragoza, Aragon, Spain, located next to the Yesa
Reservoir.
</item 55>

<item 56>
Piedratajada
Piedratajada (Piedratallada or Pietallada), is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the
municipality has a population of 168 inhabitants.
</item 56>

<item 57>
Saint Barthélemy
Among the notable structures in the town are the three forts built by the Swedes for defense purposes. One of these forts, known as Fort Oscar (formerly Gustav
Adolph), which overlooks the sea is located on the far side of La Pointe. However, the ruins have been replaced by a modern military building which now houses
the local gendarmerie. The other fort known as Fort Karl now presents a very few ruins. The third fort built by the Swedes is the Fort Gustav, which is also
seen in ruins strewn around the weather station and the Light House. The fort built in 1787 over a hill slope has ruins of ramparts, guardhouse, munitions
depot, wood-burning oven and so forth.
</item 57>

<item 58>
Crown of Aragon
Mozarabic Religion Majority religion: Roman Catholic Minority religions: Sunni Islam, Sephardic Judaism, Greek Orthodoxy Government Feudal monarchy subject to
pacts Monarch 1162 -- 1164 Petronilla (first) 1479 - 1504 1479 -- 1516 Isabella I and Ferdinand II 1700 -- 1716 Charles III (last) Legislature Cortz d'Aragón
Corts Catalanes Corts Valencianes Historical era Middle Ages / Early modern period Union of the Kingdom of Aragon and the County of Barcelona 1162 Conquest of
the Kingdom of Majorca 1231 Conquest of the Kingdom of Valencia 1238 -- 1245 Conquest of the Kingdom of Sardinia 1324 -- 1420 Union of Ferdinand II and Isabella
I 19 October 1469 Conquest of the Kingdom of Naples 1501 -- 1504 Nueva Planta decrees 1716 Area 1443 250,000 km (97,000 sq mi) Preceded by Succeeded by Kingdom
of Aragon County of Barcelona Habsburg Spain Today part of Andorra France Greece Italy Malta Spain Tunisia
</item 58>

<item 59>
Assut de l'Or Bridge
The Assut de l'Or Bridge (Valencian: "Pont de l'Assut de l'Or", Spanish: "Puente de la Presa del Oro") is a white single-pylon cable-stayed bridge in Valencia,
Spain designed by Valencian architect and civil engineer Santiago Calatrava and completed in December 2008. The name "l'Assut de l'Or" is Valencian for "the Dam
of the Gold" and refers to a dam that was located nearby, although locally it is referred to as "El Jamonero" (The Ham Holder) or "Pont de l'Arpa", Spanish:
"Puente del Arpa" (The Harp Bridge). Calatrava called it the Serreria Bridge.
</item 59>

<item 60>
Santa Cruz de Moya
Santa Cruz de Moya is a municipality located in the province of Cuenca, Castile-La Mancha, Spain. According to the 2004 census (INE), the municipality has a
population of 423 inhabitants.
</item 60>

<item 61>
Battle of Alto de los Godos
The Battle of Alto de los Godos was a battle that took place on 25 May 1813 in Maturín, Venezuela, in the Spanish colonial Viceroyalty of New Granada. It
resulted in a patriot victory against the forces of Spanish general Domingo de Monteverde.
</item 61>

<item 62>
Taddeo d'Este
Taddeo d'Este died suddenly while attempting to take Mozzanica on 21 June 1448. His state funeral was held in Brescia.
</item 62>

<item 63>
Paris
By the end of the Western Roman Empire, the town was known simply as Parisius in Latin and Paris in French. Christianity was introduced in the middle of the 3rd
century AD. According to tradition, it was brought by Saint Denis, the first Bishop of Paris. When he refused to renounce his faith, he was beheaded on the hill
which became known as the "Mountain of Martyrs" (Mons Martyrum), eventually "Montmartre". His burial place became an important religious shrine; the Basilica of
Saint-Denis was built there and became the burial place of the French Kings.
</item 63>

<item 64>
El Valle del Espíritu Santo
El Valle del Espíritu Santo is a village near Porlamar, in the Nueva Esparta state of Venezuela. Founded as the capital of the island in 1529, El Valle del
Espíritu Santo is just north of Porlamar. It is the birth town of Santiago Mariño and his sister, Concepción Mariño, as well as where the patron of the island,
the Virgin of El Valle appeared. In the village there is a has a pink-and-white church (see below) honoring the Virgen del Valle. Visitors go to the village all
year-round, but especially on her feast day in early September.
</item 64>

<item 65>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 65>

<item 66>
Jaulín
Jaulín is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 307
inhabitants.
</item 66>

<item 67>
Gothic architecture
The Palais des Papes in Avignon is the best complete large royal palace, alongside the Royal palace of Olite, built during the 13th and 14th centuries for the
kings of Navarre. The Malbork Castle built for the master of the Teutonic order is an example of Brick Gothic architecture. Partial survivals of former royal
residences include the Doge's Palace of Venice, the Palau de la Generalitat in Barcelona, built in the 15th century for the kings of Aragon, or the famous
Conciergerie, former palace of the kings of France, in Paris.
</item 67>

<item 68>
Mission San Carlos Borromeo de Carmelo
Mission San Carlos Borromeo de Carmelo The façade of the capilla (chapel) at Mission San Carlos Borromeo de Carmelo. Location in the Monterey Peninsula Location
3080 Rio Rd. Carmel - by - the - Sea, California, 93923 Coordinates 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861
Coordinates: 36 ° 32 ′ 34 ''N 121 ° 55 ′ 7'' W ﻿ / ﻿ 36.54278 ° N 121.91861 ° W ﻿ / 36.54278; - 121.91861 Name as founded La Misión San Carlos Borromeo del Río
Carmelo English translation The Mission of Saint Charles Borromeo of the Carmel River Patron Saint Charles Borromeo Nickname (s) ``Father of the Alta California
Missions ''Founding date June 3,
</item 68>

<item 69>
The Martyrdom of Saint Lawrence (Titian)
The Martyrdom of Saint Lawrence is a 1558 painting by Titian, now in the church of I Gesuiti in Venice. It so impressed Philip II of Spain that he commissioned
a second version in 1567 for the basilica at El Escorial.
</item 69>

<item 70>
El Granada, California
El Granada is a census-designated place (CDP) in the coastal area of northern San Mateo County, California, United States. The population was 5,467 at the 2010
census.
</item 70>

<item 71>
Navardún
Navardún is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 54
inhabitants.
</item 71>

<item 72>
Josep Domènech i Estapà
Catalana de Gas i electricitat building and water tower (1908), the Church of Our Lady of Carmen (Església de la Mare de Déu del Carme) and Carmelite convent
(1910-1921, finished by his son Josep Domènech i Mansana) and Magoria station (1912). He also headed the construction of the Hospital Clínic (1895-1906), based
on a design by Ignasi C. Bartrolí (1881). In the town of Viladrau, he built the Hotel Bofill (1898).
</item 72>

<item 73>
Castiliscar
Castiliscar is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality has a population of 395
inhabitants.
</item 73>

<item 74>
Mission San Luis Obispo de Tolosa
Father Serra sent an expedition down south to San Luis Obispo to start building the mission. On September 1, 1772, a cross was erected near San Luis Obispo
Creek and Father Junípero Serra celebrated the first mass, marking the site as the destination for yet another mission. However, briefly following the first
mass, Father Junípero Serra returned to San Diego and left the responsibility of the mission's construction to Father Jose Cavaller. Father Cavaller, five
soldiers, and two neophytes began building what is now Mission San Luis Obispo de Tolosa. Father Cavaller received help in the building of the Mission from the
local friendly tribe, the Chumash Indians. The Chumash helped construct palisades, which would serve as temporary buildings for the Mission. However, due to
several Indian tribes which were determined to get rid of European settlers, they set these buildings ablaze. Because of this, Father Cavaller was forced to
rebuild the buildings using adobe and tile structures.
</item 74>

<item 75>
José Enrique Varela
José Enrique Varela Iglesias, 1st Marquis of San Fernando de Varela (April 17, 1891 – March 24, 1951) was a Spanish military officer noted for his role as a
Nationalist commander in the Spanish Civil War.
</item 75>

<item 76>
Berdejo
Berdejo is a municipality located in the province of Zaragoza, Aragon, Spain. According to the 2004 census (INE), the municipality had a population of 66
inhabitants.
</item 76>

<item 77>
Casa de los Pinelo
The Casa de los Pinelo is a Renaissance building located in the centre of Seville in Spain. It houses both the Real Academia Sevillana de Buenas Letras and the
Real Academia de Bellas Artes de Santa Isabel de Hungría.
</item 77>

<item 78>
Navacerrada Dam
Navacerrada Dam is a reservoir at Navacerrada in the Community of Madrid, Spain. At an elevation of 1200 m, its maximum surface area is .
</item 78>

<item 79>
FC Barcelona
After the construction was complete there was no further room for expansion at Les Corts. Back-to-back La Liga titles in 1948 and 1949 and the signing of László
Kubala in June 1950, who would later go on to score 196 goals in 256 matches, drew larger crowds to the games. The club began to make plans for a new stadium.
The building of Camp Nou commenced on 28 March 1954, before a crowd of 60,000 Barça fans. The first stone of the future stadium was laid in place under the
auspices of Governor Felipe Acedo Colunga and with the blessing of Archbishop of Barcelona Gregorio Modrego. Construction took three years and ended on 24
September 1957 with a final cost of 288 million pesetas, 336% over budget.
</item 79>

<item 80>
Josep Vicenç Foix
Josep Vicenç Foix i Mas (; 28 January 1893 in Barcelona – 29 January 1987) was a Catalan poet, writer, and essayist in Catalan. He usually signed his work by
using the abbreviation J.V. Foix.
</item 80>

<item 81>
Place du Colonel Fabien
The headquarters of the French Communist Party, designed by the Brazilian communist and utilitarian architect Oscar Niemeyer is located here, as is a station of
the Paris Métro. Nearby is the former location of the medieval Gibbet of Montfaucon, a multi-tiered gibbet that was for most of its history outside Paris' city
walls.
</item 81>

<item 82>
São Pedro de Alva e São Paio do Mondego
São Pedro de Alva e São Paio do Mondego is a civil parish in the municipality of Penacova, Portugal. It was formed in 2013 by the merger of the former parishes
São Pedro de Alva and São Paio do Mondego. The population in 2011 was 1,818, in an area of 37.94 km².
</item 82>

<item 83>
Carreño
Carreño is a municipality in the autonomous community of the Principality of Asturias, Spain. It is bordered by Corvera de Asturias on the west, Gozón on the
north, the Cantabrian Sea on the north and east, and Gijón on the east and south. Its capital is Candás.
</item 83>

<item 84>
Cuacos de Yuste
Cuacos de Yuste is a municipality in the province of Cáceres and autonomous community of Extremadura, Spain. The municipality covers an area of and as of 2011
had a population of 902 people. It is best known for the Monastery of Yuste, whence Charles V, Holy Roman Emperor, retired and died.
</item 84>

<item 85>
Rondanini Pietà
The Rondanini Pietà is a marble sculpture that Michelangelo worked on from 1552 until the last days of his life, in 1564. Several sources indicate that there
were actually three versions, with this one being the last. The name Rondanini refers to the fact that the sculpture stood for centuries in the courtyard at the
Palazzo Rondanini in Rome. Certain sources point out that biographer Giorgio Vasari had referred to this Pietà in 1550, suggesting that the first version may
already have been underway at that time. The work is now in the Museum of Rondanini Pietà of Sforza Castle in Milan.
</item 85>

<item 86>
Hostafrancs
The Hostafrancs metro station, on Barcelona Metro line L1, is located in the middle of the neighbourhood. The "Plaça d'Espanya", along with the Espanya metro
and railway station, lies on the eastern edge of the neighbourhood. Barcelona's main Sants railway station is just outside the neighbourhood, to the north.
</item 86>

<item 87>
Monastery of Aguas Vivas
The Monastery of Santa María de Aguas Vivas, located in the municipality of Carcaixent (Valencia), Spain, is a religious building dating back to the 13th
century.
</item 87>

<item 88>
Santa Marta de Magasca
Santa Marta de Magasca is a municipality located in the province of Cáceres, Extremadura, Spain. According to the 2006 census (INE), the municipality has a
population of 252 inhabitants.
</item 88>

<item 89>
Valencia
World-renowned (and city-born) architect Santiago Calatrava produced the futuristic City of Arts and Sciences (Ciutat de les Arts i les Ciències), which
contains an opera house/performing arts centre, a science museum, an IMAX cinema/planetarium, an oceanographic park and other structures such as a long covered
walkway and restaurants. Calatrava is also responsible for the bridge named after him in the centre of the city. The Music Palace (Palau De La Música) is
another noteworthy example of modern architecture in Valencia.
</item 89>

<item 90>
Valencia
The city remained in the hands of Christian troops until 1102, when the Almoravids retook the city and restored the Muslim religion. Although the self-styled
'Emperor of All Spain', Alfonso VI of León and Castile, drove them from the city, he was not strong enough to hold it. The Christians set it afire before
abandoning it, and the Almoravid Masdali took possession on 5 May 1109. The event was commemorated in a poem by Ibn Khafaja in which he thanked Yusuf ibn
Tashfin for the city's liberation.The declining power of the Almoravids coincided with the rise of a new dynasty in North Africa, the Almohads, who seized
control of the peninsula from the year 1145, although their entry into Valencia was deterred by Ibn Mardanis, King of Valencia and Murcia until 1171, at which
time the city finally fell to the North Africans. The two Muslim dynasties would rule Valencia for more than a century.
</item 90>

<item 91>
Palau Güell
The Palau Güell (, ) is a mansion designed by the architect Antoni Gaudí for the industrial tycoon Eusebi Güell and built between 1886 and 1888. It is situated
on the Carrer Nou de la Rambla, in the El Raval neighbourhood of the city of Barcelona in Catalonia, Spain. It is part of the UNESCO World Heritage Site "Works
of Antoni Gaudí".
</item 91>

<item 92>
Reconquista
Ferdinand and Isabella completed the Reconquista with a war against the Emirate of Granada that started in 1482 and ended with Granada's surrender on January 2,
1492. The Moors in Castile previously numbered ``half a million within the realm. ''By 1492 some 100,000 had died or been enslaved, 200,000 had emigrated, and
200,000 remained in Castile. Many of the Muslim elite, including Granada's former Emir Muhammad XII, who had been given the area of the Alpujarras mountains as
a principality, found life under Christian rule intolerable and emigrated to Tlemcen in North Africa.
</item 92>

<item 93>
Museu d'Art Jaume Morera
The Museu d'Art Jaume Morera (Jaume Morera Art Museum) is a museum in Lleida (Catalonia) created by the Diputació de Lleida and the Lleida City Council ("La
Paeria") with the collaboration of the painter Jaume Morera i Galícia. It is the museum of modern and contemporary art of the city of Lleida. Today is
municipally owned and receives financial support from the "Diputació de Lleida" and the Department of Culture of the Generalitat of Catalonia. Its entrance is
free.
</item 93>

<item 94>
Aleran
Aleran was the Count of Barcelona from 848 to 852. He was also Count of Empúries and Roussillon and Margrave of Septimania together with Isembart from 849 or
850 to 852.
</item 94>

<item 95>
Rebellion of the Alpujarras (1499–1501)
The Rebellion of the Alpujarras (1499–1501) was a series of uprisings by the Muslim population of the Kingdom of Granada, Crown of Castile (formerly, the
Emirate of Granada) against their Catholic rulers. They began in 1499 in the city of Granada in response to mass forced conversion of the Muslim population to
the Catholic faith, which were perceived as violations of the 1491 Treaty of Granada. The uprising in the city quickly died down, but it was followed by more
serious revolts in the nearby mountainous area of the Alpujarras. The Catholic forces, on some occasions led personally by King Ferdinand, succeeded in
suppressing the revolts and inflicted severe punishment on the Muslim population.
</item 95>

<item 96>
San Diego
The first European to visit the region was Portuguese-born explorer Juan Rodríguez Cabrillo sailing under the flag of Castile. Sailing his flagship San Salvador
from Navidad, New Spain, Cabrillo claimed the bay for the Spanish Empire in 1542, and named the site 'San Miguel'. In November 1602, Sebastián Vizcaíno was sent
to map the California coast. Arriving on his flagship San Diego, Vizcaíno surveyed the harbor and what are now Mission Bay and Point Loma and named the area for
the Catholic Saint Didacus, a Spaniard more commonly known as San Diego de Alcalá. On November 12, 1602, the first Christian religious service of record in Alta
California was conducted by Friar Antonio de la Ascensión, a member of Vizcaíno's expedition, to celebrate the feast day of San Diego.
</item 96>

<item 97>
Treaty of Barcelona (1493)
The Treaty of Barcelona was signed on 19 January 1493 between France and the Crown of Aragon. Based on the terms of the agreement, France returned Roussillon
and Cerdagne to the Crown of Aragon. In return, the Crown of Aragon vowed to maintain neutrality during any French invasions of Italy.
</item 97>

<item 98>
Church of St. Leodegar (Lucerne)
The Church of St. Leodegar (German: St. Leodegar im Hof or Hofkirche St. Leodegar) is a Roman Catholic church in the city of Lucerne, Switzerland. It was built
in parts from 1633 to 1639 on the foundation of the Roman basilica which had burnt in 1633. This church was one of the few built north of the Alps during the
Thirty Years War and one of the largest art history rich churches of the German late renaissance period.
</item 98>

<item 99>
Cuevas de San Clemente
Cuevas de San Clemente is a municipality located in the province of Burgos, Castile and León, Spain. According to the 2004 census (INE), the municipality has a
population of 59 inhabitants.
</item 99>

<item 100>
Guillotine
Laquiante, an officer of the Strasbourg criminal court, designed a beheading machine and employed Tobias Schmidt, a German engineer and harpsichord maker, to
construct a prototype. Antoine Louis is also credited with the design of the prototype. The memoirs of the official executioner claim that King Louis XVI (an
amateur locksmith) recommended that an oblique blade be used instead of a crescent blade, lest the blade not fit all necks (ironically, the king's own was
offered up discreetly as an example). The first execution by guillotine was performed on highwayman Nicolas Jacques Pelletier on 25 April 1792. He was executed
in front of what is now the city hall of Paris (Place de l'hôtel de ville). All citizens deemed guilty of a crime punishable by death were from then on executed
there, until the scaffold was moved on 21 August to the Place du Carrousel.
</item 100>
=== END ITEM id=756561507641a930 ===

=== ITEM id=e36d8c4a79b32538 ===
Gold sentences and facts:
Sentence 0: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 0.0: Casa Loma means 'Hill House' in Spanish.
  Fact 0.1: Casa Loma is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 0.2: Casa Loma is now a historic house museum.
  Fact 0.3: Casa Loma is now a landmark.
  Fact 0.4: Casa Loma was constructed from 1911 to 1914.
  Fact 0.5: Casa Loma was built as a residence for financier Sir Henry Pellatt.
  Fact 0.6: The architect of Casa Loma was E. J. Lennox.
  Fact 0.7: E. J. Lennox designed several other city landmarks.
  Fact 0.8: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
Sentence 1: Harmony is the sixth studio album by Canadian singer-songwriter Serena Ryder. The album was released on November 27, 2012 in Canada, and on August 27, 2013 in the USA. A French edition featuring bilingual versions of two songs was released for the Quebec market on September 24, 2013. It received three Juno Award Nominations in 2013, winning Adult Alternative Album with five more (pending) nominations the following year including Album of the Year.
  Fact 1.0: Harmony is the sixth studio album by Serena Ryder.
  Fact 1.1: Serena Ryder is a Canadian singer-songwriter.
  Fact 1.2: Harmony was released on November 27, 2012 in Canada.
  Fact 1.3: Harmony was released on August 27, 2013 in the USA.
  Fact 1.4: A French edition of Harmony featuring bilingual versions of two songs was released for the Quebec market on September 24, 2013.
  Fact 1.5: Harmony received three Juno Award nominations in 2013.
  Fact 1.6: Harmony won the Adult Alternative Album Juno Award in 2013.
  Fact 1.7: Harmony received five more (pending) nominations the following year, in 2014.
  Fact 1.8: The five pending nominations for Harmony the following year included Album of the Year.
Sentence 2: Sekou Lumumba is a Canadian musician, based in Toronto, who has been drummer for such artists and groups as The Illegal Jazz Poets, Thornley, Edwin & the Pressure, Goodbye Glory, Ivana Santilli, Kardinal Offishall, Serena Ryder, 24-7 Spyz and Bedouin Soundclash.
  Fact 2.0: Sekou Lumumba is a Canadian musician.
  Fact 2.1: Sekou Lumumba is based in Toronto.
  Fact 2.2: Sekou Lumumba has been a drummer for The Illegal Jazz Poets.
  Fact 2.3: Sekou Lumumba has been a drummer for Thornley.
  Fact 2.4: Sekou Lumumba has been a drummer for Edwin & the Pressure.
  Fact 2.5: Sekou Lumumba has been a drummer for Goodbye Glory.
  Fact 2.6: Sekou Lumumba has been a drummer for Ivana Santilli.
  Fact 2.7: Sekou Lumumba has been a drummer for Kardinal Offishall.
  Fact 2.8: Sekou Lumumba has been a drummer for Serena Ryder.
  Fact 2.9: Sekou Lumumba has been a drummer for 24-7 Spyz.
  Fact 2.10: Sekou Lumumba has been a drummer for Bedouin Soundclash.

Retrieved items:
<item 1>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 1>

<item 2>
Van Cleve Opera House
The Van Cleve Opera House was an opera house located in Hartford City, Indiana in the United States. It opened in 1882. As of 1884 it was claimed to be able to
seat 700 people, but in 1902 it was seating 450 patrons. The opera house featured minstrel works, including around 1902, when "Mr. Mikado" by Frank Dumont was
performed. The opera house also hosted academic lectures.
</item 2>

<item 3>
Dark Castle Entertainment
Dark Castle Entertainment is an American film production label and a division of Silver Pictures, a production house formerly affiliated with Warner Bros. It
was formed in 1999 by Joel Silver, Robert Zemeckis, and Gilbert Adler. Susan Downey was the Vice President of Development until February 2009, a term running
congruent to her tenure as a VP of Production at parent company Silver Pictures.
</item 3>

<item 4>
Pythian Castle Lodge
The Pythian Castle Lodge, also known as Crystal Palace, in Milwaukee, Wisconsin, United States, was built in 1927. It was listed on the National Register of
Historic Places in 1988.
</item 4>

<item 5>
Baynard's Castle
Baynard's Castle refers to buildings on two neighbouring sites in the City of London, between where Blackfriars station and St Paul's Cathedral now stand. The
first was a Norman fortification constructed by Ralph Baynard and demolished by King John in 1213. The second was a medieval palace built a short distance to
the southeast and destroyed in the Great Fire of London in 1666. According to Sir Walter Besant, "There was no house in [London] more interesting than this".
The original castle was built at the point where the old Roman walls and River Fleet met the River Thames, just east of what is now Blackfriars station. The
Norman castle stood for over a century before being demolished by King John in 1213. It appears to have been rebuilt after the barons' revolt, but the site was
sold in 1276 to form the precinct of the great priory of Blackfriars.
</item 5>

<item 6>
Fonthill (house)
Fonthill, also known as Fonthill Castle, was the home of the American archeologist and tile maker Henry Chapman Mercer, in Doylestown, Pennsylvania.
</item 6>

<item 7>
Snow White and the Huntsman
Principal photography took place in the United Kingdom. The beach scenes were predominantly filmed in Pembrokeshire, on the Marloes Sands beach near the village
of Marloes between September 26 and 29, 2011. Though the beach was not closed to the public during filming, as filming progressed, certain parts were advised to
be off limits. A computer - generated castle was set on nearby Gateholm island. A field above the beach was used for production purposes, and a special wooden
ramp was built for vehicles and horses to access the beach. The film used academic consultants from the University of Chichester and the University of Oxford
for back - up research on fairy tales and medieval battles. The English band Florence and the Machine recorded ``Breath of Life ''exclusively for the film,
which was reportedly inspired by Theron's character Queen Ravenna.
</item 7>

<item 8>
Bluebeard's Castle
Bluebeard's Castle (; literally: "The Blue-Bearded Duke's Castle") is a one-act expressionist opera by Hungarian composer Béla Bartók. The libretto was written
by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by Charles Perrault. The
opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard (), and his new wife Judith (); the two have just eloped and
Judith is coming home to Bluebeard's castle for the first time.
</item 8>

<item 9>
Celesta
The celesta has been common in cinema for decades. In addition to supplementing numerous soundtrack orchestrations for films of the 1930s, 1940s and 1950s, the
celesta has occasionally been spotlighted to invoke a whimsical air. For example, in Pinocchio (1940), a small motif on the celesta is used whenever the Blue
Fairy appears out of thin air or performs magic. Celesta also provides the signature opening of Pure Imagination, a song (sung by Gene Wilder) from the 1971
film Willy Wonka & the Chocolate Factory. Composer John Williams's scores for the first three Harry Potter films feature the instrument, particularly in the
first two films' frequent statements of ``Hedwig's Theme ''.
</item 9>

<item 10>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 10>

<item 11>
Nicholas Carriger Estate
The Nicholas Carriger Estate (16-acre) is a collection of buildings located in Sonoma, California, United States. The estate consists of three buildings: the
main house built in 1847, a small house, which is a replica of the main house, built in 1860, and a winery, built in 1875. The main house and the Little
Carriger house fall in the architectural Greek revival style. There also is a locally quarried "candy rock" stone small building next to the main house that may
have been used as an ice house. The everflowing Yulupa Spring, which supplied water to the houses and is still flowing, is a short walk along a hillside pathway
from the main house. In 1979 the estate was designated a California Historical Landmark, and in 2001, it was added to the National Register of Historic Places.
</item 11>

<item 12>
Katzenstein Castle
Katzenstein Castle is one of the oldest remaining Hohenstaufen castles in Germany. It is located in a borough that shares its name with the castle in the
Dischingen municipality of the Heidenheim district of Baden-Württemberg. The castle is open to visitors and contains several dining rooms as well as hotel
rooms.
</item 12>

<item 13>
Harmony Point
Harmony Point is a point which lies close west of Harmony Cove and forms the western extremity of Nelson Island, in the South Shetland Islands of Antarctica. It
was charted in 1935 by Discovery Investigations personnel on the "Discovery II", and named from association with Harmony Cove.
</item 13>

<item 14>
Bellver Castle
In 1931, the Spanish Second Republic gave the castle to the city of Palma, along with the forest surrounding it. It became a museum in 1932, being restored in
1976 to become the city's History museum. Thanks to the parking lot and road built next to the castle, it currently welcomes a great number of visitors. The
main yard is the seat to many different public ceremonies, such as protocollary and cultural acts, and concerts. Due to its location and visibility from the sea
or any other point of the city, it has become one the city's symbols.
</item 14>

<item 15>
Michelle Magorian
Michelle Magorian was born in Portsmouth, Hampshire, and is of Armenian origin. She lived in Singapore and Australia from age seven to nine. As a child she
spent as much time as possible in the King's Theatre in Portsmouth and her ambition was to become an actress. After three years of study at the Rose Bruford
College of Speech and Drama, she spent two years at Marcel Marceau's L'école Internationale de Mime in Paris. From there she launched into a professional acting
career and spent a few years touring all over the country - from Scotland to Devon and then Yorkshire - working in repertory companies, taking any part she
could. Michelle's worst stage part was playing Orinoco in "The Wombles" musical. All this time she had been secretly writing stories. When she was 24 she became
interested in children's books, and decided to write one herself.
</item 15>

<item 16>
Harmony (Serena Ryder album)
Harmony is the sixth studio album by Canadian singer-songwriter Serena Ryder. The album was released on November 27, 2012 in Canada, and on August 27, 2013 in
the USA. A French edition featuring bilingual versions of two songs was released for the Quebec market on September 24, 2013. It received three Juno Award
Nominations in 2013, winning Adult Alternative Album with five more (pending) nominations the following year including Album of the Year.
</item 16>

<item 17>
Howl's Moving Castle (film)
Character Japanese English (Disney Release) Sophie (Sofî) (young) Chieko Baisho Emily Mortimer Sophie (old) Jean Simmons Howl (Hauru) Takuya Kimura Christian
Bale Witch of the Waste (Arechi No Majo) Akihiro Miwa Lauren Bacall Calcifer (Karushifā) Tatsuya Gashūin Billy Crystal Markl (Marukuru) Ryūnosuke Kamiki Josh
Hutcherson Madame Suliman (Sariman) Haruko Kato Blythe Danner Lettie Yayoi Kazuki Jena Malone Honey Mayuno Yasokawa Mari Devon Prince Justin / Turnip Head
(Kakashi No Kabu) Yō Ōizumi Crispin Freeman Madge Rio Kanno Liliana Mumy King of Ingary (Kokuō) Akio Ōtsuka Mark Silverman Hin Daijirō Harada Frank Welker
</item 17>

<item 18>
List of Disney's Beauty and the Beast characters
The Featherduster is a maid of the castle, who is also Lumière's girlfriend. She is transformed into a feather duster as a cause of the Enchantress' spell. She
appears in Beauty and the Beast and Belle's Magical World. She also makes a cameo in Beauty and the Beast: The Enchanted Christmas. There have been some changes
to her name throughout the different shows produced; in the musical, she is called Babette; and in Belle's Magical World, she is called Fifi. In the 2017 live -
action film, she is portrayed by Gugu Mbatha - Raw and is called Plumette and was transformed into a swan - shaped feather duster.
</item 18>

<item 19>
Beauty and the Beast (2017 film)
In Rococo - era France, an enchantress disguised as an old beggar woman arrives at a castle during a ball and offers the host, a coldhearted prince, a rose for
shelter. When he refuses, she transforms him into a beast and his servants into household objects, and erases the castle from the memories of their loved ones.
She casts a spell on the rose and warns the prince that the curse will never lift unless he learns to love another, and earn their love in return, before the
last petal falls.
</item 19>

<item 20>
Château de Chalmazel
The Château de Chalmazel, or Château des Talaru is a castle situated in the "commune" of Chalmazel, in the Loire "département" of France. It is located in the
Haut-Forez, between the towns of Saint-Étienne and Thiers. Its name in medieval times was "Saint-Jehan-des-Neiges". The castle dominates the valley of the
Lignon and it was built to be an impregnable fortress on the instructions of the Count of Forez.
</item 20>
=== END ITEM id=e36d8c4a79b32538 ===
